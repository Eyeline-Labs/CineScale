# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import torch
import torch.cuda.amp as amp
import math

from ..modules.model import (sinusoidal_embedding_1d,
                             _scaled_rope_axis_freqs,
                             _ntk_scaled_rope_axis_freqs)
from .ulysses import (distributed_attention,
                      distributed_attention_with_prepared_kv,
                      prepare_kv_for_distributed_attention)
from .util import gather_forward, get_rank, get_world_size


def pad_freqs(original_tensor, target_len):
    seq_len, s1, s2 = original_tensor.shape
    pad_size = target_len - seq_len
    padding_tensor = torch.ones(
        pad_size,
        s1,
        s2,
        dtype=original_tensor.dtype,
        device=original_tensor.device)
    padded_tensor = torch.cat([original_tensor, padding_tensor], dim=0)
    return padded_tensor


@torch.amp.autocast('cuda', enabled=False)
def rope_apply(x, grid_sizes, freqs, chunk_size=4096,
               global_max_relative_y=None, global_max_relative_x=None,
               global_freq_cache=None, ntk_max_relative_y=None,
               ntk_max_relative_x=None, ntk_freq_cache=None):
    """
    x:          [B, L, N, C].
    grid_sizes: [B, 3].
    freqs:      [M, C // 2].
    """
    s, n, c = x.size(1), x.size(2), x.size(3) // 2
    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        freq_y, freq_x = freqs[1][:h], freqs[2][:w]
        if global_max_relative_y is not None:
            scale_y = min(1.0, float(global_max_relative_y) / max(h - 1, 1))
            scale_x = min(1.0, float(global_max_relative_x) / max(w - 1, 1))
            cache_key = (h, w, str(freqs[0].device), scale_y, scale_x)
            scaled_axes = global_freq_cache.get(cache_key)
            if scaled_axes is None:
                scaled_axes = (
                    _scaled_rope_axis_freqs(freqs[1], h, scale_y),
                    _scaled_rope_axis_freqs(freqs[2], w, scale_x))
                global_freq_cache[cache_key] = scaled_axes
            freq_y, freq_x = scaled_axes
        elif ntk_max_relative_y is not None:
            factor_y = max(1.0, float(h - 1) / max(ntk_max_relative_y, 1))
            factor_x = max(1.0, float(w - 1) / max(ntk_max_relative_x, 1))
            cache_key = (h, w, str(freqs[0].device), factor_y, factor_x)
            scaled_axes = ntk_freq_cache.get(cache_key)
            if scaled_axes is None:
                scaled_axes = (
                    _ntk_scaled_rope_axis_freqs(
                        freqs[1], h, factor_y),
                    _ntk_scaled_rope_axis_freqs(
                        freqs[2], w, factor_x))
                ntk_freq_cache[cache_key] = scaled_axes
            freq_y, freq_x = scaled_axes

        # Precompute multipliers. Keep the original complex128 frequencies for
        # numerical equivalence, but rotate the query/key in bounded chunks so
        # high-resolution sequences do not create a full-size float64 copy.
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freq_y.view(1, h, 1, -1).expand(f, h, w, -1),
            freq_x.view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        sp_size = get_world_size()
        sp_rank = get_rank()
        freqs_i = pad_freqs(freqs_i, s * sp_size)
        s_per_rank = s
        freqs_i_rank = freqs_i[(sp_rank * s_per_rank):((sp_rank + 1) *
                                                       s_per_rank), :, :]
        x_i = torch.empty_like(x[i, :s], dtype=torch.float32)
        for start in range(0, s, chunk_size):
            end = min(start + chunk_size, s)
            x_chunk = torch.view_as_complex(
                x[i, start:end].to(torch.float64).reshape(
                    end - start, n, -1, 2))
            rotated = torch.view_as_real(
                x_chunk * freqs_i_rank[start:end]).flatten(2)
            x_i[start:end].copy_(rotated)

        # append to collection
        output.append(x_i)
    return torch.stack(output)


def _sp_dit_forward_upstream(
    self,
    x,
    t,
    context,
    seq_len,
    y=None,
):
    """
    x:              A list of videos each with shape [C, T, H, W].
    t:              [B].
    context:        A list of text embeddings each with shape [L, C].
    """
    if self.model_type == 'i2v':
        assert y is not None
    # params
    device = self.patch_embedding.weight.device
    if self.freqs.device != device:
        self.freqs = self.freqs.to(device)

    if y is not None:
        x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

    # embeddings
    x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
    grid_sizes = torch.stack(
        [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
    x = [u.flatten(2).transpose(1, 2) for u in x]
    seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
    assert seq_lens.max() <= seq_len
    x = torch.cat([
        torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1)
        for u in x
    ])

    # time embeddings
    if t.dim() == 1:
        t = t.expand(t.size(0), seq_len)
    with torch.amp.autocast('cuda', dtype=torch.float32):
        bt = t.size(0)
        t = t.flatten()
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim,
                                    t).unflatten(0, (bt, seq_len)).float())
        e0 = self.time_projection(e).unflatten(2, (6, self.dim))
        assert e.dtype == torch.float32 and e0.dtype == torch.float32

    # context
    context_lens = None
    context = self.text_embedding(
        torch.stack([
            torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
            for u in context
        ]))

    # Context Parallel
    x = torch.chunk(x, get_world_size(), dim=1)[get_rank()]
    e = torch.chunk(e, get_world_size(), dim=1)[get_rank()]
    e0 = torch.chunk(e0, get_world_size(), dim=1)[get_rank()]

    # arguments
    kwargs = dict(
        e=e0,
        seq_lens=seq_lens,
        grid_sizes=grid_sizes,
        freqs=self.freqs,
        context=context,
        context_lens=context_lens)

    for block in self.blocks:
        x = block(x, **kwargs)

    # head
    x = self.head(x, e)

    # Context Parallel
    x = gather_forward(x, dim=1)

    # unpatchify
    x = self.unpatchify(x, grid_sizes)
    return [u.float() for u in x]


def sp_dit_forward(
    self,
    x,
    t,
    context,
    seq_len,
    y=None,
):
    """
    x:              A list of videos each with shape [C, T, H, W].
    t:              [B].
    context:        A list of text embeddings each with shape [L, C].
    """
    if self.model_type == 'i2v':
        assert y is not None
    if not any(
            getattr(block.self_attn, "block_tiled_attn_enabled", False)
            or getattr(block.self_attn,
                       "block_tiled_attn_global_rope_scaling", False)
            or getattr(block.self_attn,
                       "block_tiled_attn_ntk_rope_scaling", False)
            for block in self.blocks):
        return _sp_dit_forward_upstream(self, x, t, context, seq_len, y)

    # params
    device = self.patch_embedding.weight.device
    if self.freqs.device != device:
        self.freqs = self.freqs.to(device)

    if y is not None:
        x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

    # embeddings
    x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
    grid_sizes = torch.stack(
        [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
    x = [u.flatten(2).transpose(1, 2) for u in x]
    seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
    assert seq_lens.max() <= seq_len
    x = torch.cat([
        torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1)
        for u in x
    ])

    # Context Parallel: shard the sequence before building timestep embeddings.
    # The original implementation constructed full-sequence e/e0 on every rank
    # and only then chunked them, which is prohibitively expensive at SR sizes.
    world_size = get_world_size()
    rank = get_rank()
    if world_size > 1:
        if t.dim() != 1:
            t = torch.chunk(t, world_size, dim=1)[rank]
        x = torch.chunk(x, world_size, dim=1)[rank]

    # Time embeddings. A diffusion step supplies one identical timestep per
    # sample, so keep a singleton sequence dimension and rely on broadcasting
    # in every block. Expanding it across all spatial-temporal tokens creates
    # multi-GiB duplicate FP32 e/e0 tensors at high resolutions.
    if t.dim() == 1:
        t = t[:, None]
    with torch.amp.autocast('cuda', dtype=torch.float32):
        bt = t.size(0)
        timestep_seq_len = t.size(1)
        t = t.flatten()
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim,
                                    t).unflatten(
                                        0, (bt, timestep_seq_len)).float())
        e0 = self.time_projection(e).unflatten(2, (6, self.dim))
        assert e.dtype == torch.float32 and e0.dtype == torch.float32

    # context
    context_lens = None
    context = self.text_embedding(
        torch.stack([
            torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
            for u in context
        ]))

    # arguments
    kwargs = dict(
        e=e0,
        seq_lens=seq_lens,
        grid_sizes=grid_sizes,
        freqs=self.freqs,
        context=context,
        context_lens=context_lens)

    for block in self.blocks:
        x = block(x, **kwargs)

    # head
    x = self.head(x, e)

    # Context Parallel
    x = gather_forward(x, dim=1)

    # unpatchify
    x = self.unpatchify(x, grid_sizes)
    return [u.float() for u in x]


def sp_attn_forward(self, x, seq_lens, grid_sizes, freqs, dtype=torch.bfloat16):
    s, n, d = x.shape[1], self.num_heads, self.head_dim
    half_dtypes = (torch.float16, torch.bfloat16)

    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)

    # query, key, value function
    def qkv_fn(x):
        input_b, input_s = x.shape[:2]
        q = self.norm_q(self.q(x)).view(input_b, input_s, n, d)
        k = self.norm_k(self.k(x)).view(input_b, input_s, n, d)
        v = self.v(x).view(input_b, input_s, n, d)
        return q, k, v

    if getattr(self, "block_tiled_attn_enabled", False):
        # Prepare global head-sharded K/V once per block. Each tile then
        # exchanges only Q/output while applying its own rectified RoPE to K.
        x = self.block_tiled_self_attention(
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=freqs,
            hidden_states=x,
            distributed_kv_prepare_fn=prepare_kv_for_distributed_attention,
            distributed_prepared_attention_fn=(
                distributed_attention_with_prepared_kv),
            sequence_rank=get_rank(),
            sequence_world_size=get_world_size())
    else:
        q, k, v = qkv_fn(x)
        if getattr(self, "block_tiled_attn_global_rope_scaling", False):
            q = rope_apply(
                q, grid_sizes, freqs,
                global_max_relative_y=self.block_tiled_attn_max_relative_y,
                global_max_relative_x=self.block_tiled_attn_max_relative_x,
                global_freq_cache=self._global_rope_freq_cache)
            k = rope_apply(
                k, grid_sizes, freqs,
                global_max_relative_y=self.block_tiled_attn_max_relative_y,
                global_max_relative_x=self.block_tiled_attn_max_relative_x,
                global_freq_cache=self._global_rope_freq_cache)
        elif getattr(self, "block_tiled_attn_ntk_rope_scaling", False):
            q = rope_apply(
                q, grid_sizes, freqs,
                ntk_max_relative_y=self.block_tiled_attn_max_relative_y,
                ntk_max_relative_x=self.block_tiled_attn_max_relative_x,
                ntk_freq_cache=self._ntk_rope_freq_cache)
            k = rope_apply(
                k, grid_sizes, freqs,
                ntk_max_relative_y=self.block_tiled_attn_max_relative_y,
                ntk_max_relative_x=self.block_tiled_attn_max_relative_x,
                ntk_freq_cache=self._ntk_rope_freq_cache)
        else:
            q = rope_apply(q, grid_sizes, freqs)
            k = rope_apply(k, grid_sizes, freqs)

        x = distributed_attention(
            half(q),
            half(k),
            half(v),
            seq_lens,
            window_size=self.window_size,
            softmax_scale=1 / math.sqrt(d),
        )

    # output
    x = x.flatten(2)
    x = self.o(x)
    return x
