# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import math

import torch
import torch.distributed as dist
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin

from .attention import flash_attention

__all__ = ['WanModel']


def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


@torch.amp.autocast('cuda', enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


@torch.amp.autocast('cuda', enabled=False)
def rope_apply(x, grid_sizes, freqs):
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).float()


def _scaled_rope_axis_freqs(freq_axis, length, scale):
    """Build RoPE phases at uniformly scaled, possibly fractional positions."""
    phase_step = torch.angle(freq_axis[1] * freq_axis[0].conj())
    positions = torch.arange(
        length, device=freq_axis.device, dtype=phase_step.dtype) * scale
    phases = torch.outer(positions, phase_step)
    return torch.polar(torch.ones_like(phases), phases)


def _ntk_scaled_rope_axis_freqs(freq_axis, length, factor):
    """Build NTK-aware axis phases for a target/reference span ratio.

    This is the static NTK-aware base-scaling form: the highest-frequency
    rotary pair is unchanged, while progressively lower-frequency pairs are
    scaled so the lowest frequency approaches linear interpolation by
    ``factor``.
    """
    phase_step = torch.angle(freq_axis[1] * freq_axis[0].conj())
    if factor <= 1.0:
        return freq_axis[:length]

    axis_dim = 2 * phase_step.numel()
    if axis_dim <= 2:
        raise ValueError("NTK RoPE scaling needs at least two rotary pairs per axis.")
    band = torch.arange(
        phase_step.numel(), device=freq_axis.device,
        dtype=phase_step.dtype)
    # For rotary pair i, changing the base scales its frequency by
    # factor ** (-2*i/(axis_dim-2)).
    scaled_step = phase_step / torch.pow(
        torch.as_tensor(factor, device=freq_axis.device,
                        dtype=phase_step.dtype),
        2.0 * band / (axis_dim - 2))
    positions = torch.arange(
        length, device=freq_axis.device, dtype=phase_step.dtype)
    phases = torch.outer(positions, scaled_step)
    return torch.polar(torch.ones_like(phases), phases)


@torch.amp.autocast('cuda', enabled=False)
def rope_apply_global_scaled(q, k, grid_sizes, freqs, max_relative_y,
                             max_relative_x, cache):
    """Apply one global spatial RoPE scale to Q and K for full attention.

    The full target-grid spatial coordinate spans are mapped to the trained
    maximum relative offsets. Temporal coordinates remain unchanged.
    """
    n, c = q.size(2), q.size(3) // 2
    freq_t, freq_y, freq_x = freqs.split(
        [c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output_q, output_k = [], []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        scale_y = min(1.0, float(max_relative_y) / max(h - 1, 1))
        scale_x = min(1.0, float(max_relative_x) / max(w - 1, 1))
        cache_key = (h, w, str(freqs.device), scale_y, scale_x)
        scaled_axes = cache.get(cache_key)
        if scaled_axes is None:
            scaled_axes = (
                _scaled_rope_axis_freqs(freq_y, h, scale_y),
                _scaled_rope_axis_freqs(freq_x, w, scale_x))
            cache[cache_key] = scaled_axes
        scaled_y, scaled_x = scaled_axes
        freqs_i = torch.cat([
            freq_t[:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            scaled_y.view(1, h, 1, -1).expand(f, h, w, -1),
            scaled_x.view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(seq_len, 1, -1)

        def apply_one(x):
            x_complex = torch.view_as_complex(
                x[i, :seq_len].to(torch.float64).reshape(
                    seq_len, n, -1, 2))
            rotated = torch.view_as_real(x_complex * freqs_i).flatten(2)
            return torch.cat([rotated, x[i, seq_len:]])

        output_q.append(apply_one(q))
        output_k.append(apply_one(k))
    return torch.stack(output_q).float(), torch.stack(output_k).float()


@torch.amp.autocast('cuda', enabled=False)
def rope_apply_ntk_scaled(q, k, grid_sizes, freqs, max_relative_y,
                          max_relative_x, cache):
    """Apply NTK-aware spatial RoPE base scaling to full Q and K sequences."""
    n, c = q.size(2), q.size(3) // 2
    freq_t, freq_y, freq_x = freqs.split(
        [c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output_q, output_k = [], []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        factor_y = max(1.0, float(h - 1) / max(max_relative_y, 1))
        factor_x = max(1.0, float(w - 1) / max(max_relative_x, 1))
        cache_key = (h, w, str(freqs.device), factor_y, factor_x)
        scaled_axes = cache.get(cache_key)
        if scaled_axes is None:
            scaled_axes = (
                _ntk_scaled_rope_axis_freqs(freq_y, h, factor_y),
                _ntk_scaled_rope_axis_freqs(freq_x, w, factor_x))
            cache[cache_key] = scaled_axes
        scaled_y, scaled_x = scaled_axes
        freqs_i = torch.cat([
            freq_t[:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            scaled_y.view(1, h, 1, -1).expand(f, h, w, -1),
            scaled_x.view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(seq_len, 1, -1)

        def apply_one(x):
            x_complex = torch.view_as_complex(
                x[i, :seq_len].to(torch.float64).reshape(
                    seq_len, n, -1, 2))
            rotated = torch.view_as_real(x_complex * freqs_i).flatten(2)
            return torch.cat([rotated, x[i, seq_len:]])

        output_q.append(apply_one(q))
        output_k.append(apply_one(k))
    return torch.stack(output_q).float(), torch.stack(output_k).float()


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return super().forward(x.float()).type_as(x)


class WanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps
        self.block_tiled_attn_enabled = False
        self.block_tiled_attn_compress_rope = True
        self.block_tiled_attn_global_rope_scaling = False
        self.block_tiled_attn_ntk_rope_scaling = False
        self.block_tiled_attn_tile_h = 0
        self.block_tiled_attn_tile_w = 0
        self.block_tiled_attn_global_rope_threshold = 24.0
        self.block_tiled_attn_global_rope_threshold_y = None
        self.block_tiled_attn_global_rope_threshold_x = None
        self.block_tiled_attn_max_relative_y = 44
        self.block_tiled_attn_max_relative_x = 79
        self._cinescale_tile_geometry_cache = None
        self._global_rope_freq_cache = {}
        self._ntk_rope_freq_cache = {}

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, seq_lens, grid_sizes, freqs):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        if self.block_tiled_attn_enabled:
            x = self.block_tiled_self_attention(
                seq_lens,
                grid_sizes,
                freqs,
                hidden_states=x)
        else:
            q, k, v = qkv_fn(x)
            if self.block_tiled_attn_global_rope_scaling:
                q, k = rope_apply_global_scaled(
                    q, k, grid_sizes, freqs,
                    self.block_tiled_attn_max_relative_y,
                    self.block_tiled_attn_max_relative_x,
                    self._global_rope_freq_cache)
            elif self.block_tiled_attn_ntk_rope_scaling:
                q, k = rope_apply_ntk_scaled(
                    q, k, grid_sizes, freqs,
                    self.block_tiled_attn_max_relative_y,
                    self.block_tiled_attn_max_relative_x,
                    self._ntk_rope_freq_cache)
            else:
                q = rope_apply(q, grid_sizes, freqs)
                k = rope_apply(k, grid_sizes, freqs)
            x = flash_attention(
                q=q,
                k=k,
                v=v,
                k_lens=seq_lens,
                window_size=self.window_size,
                softmax_scale=1.0 / math.sqrt(d))

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x

    def block_tiled_self_attention(self,
                                   seq_lens,
                                   grid_sizes,
                                   freqs,
                                   hidden_states=None,
                                   distributed_kv_prepare_fn=None,
                                   distributed_prepared_attention_fn=None,
                                   sequence_rank=0,
                                   sequence_world_size=1):
        project_from_hidden = hidden_states is not None
        if project_from_hidden:
            b, s = hidden_states.shape[:2]
            out = hidden_states.new_zeros(
                b, s, self.num_heads, self.head_dim)
            attn_device = hidden_states.device

        scale = 1.0 / math.sqrt(self.head_dim)
        tile_h = self.block_tiled_attn_tile_h
        tile_w = self.block_tiled_attn_tile_w
        rope_threshold_y = self.block_tiled_attn_global_rope_threshold_y
        rope_threshold_x = self.block_tiled_attn_global_rope_threshold_x
        if rope_threshold_y is None:
            rope_threshold_y = self.block_tiled_attn_global_rope_threshold
        if rope_threshold_x is None:
            rope_threshold_x = self.block_tiled_attn_global_rope_threshold
        max_relative_y = self.block_tiled_attn_max_relative_y
        max_relative_x = self.block_tiled_attn_max_relative_x
        if min(tile_h, tile_w) <= 0:
            raise ValueError(
                "Block tiled self-attention tile values must be positive.")
        if min(rope_threshold_y, rope_threshold_x) < 0:
            raise ValueError(
                "Block tiled self-attention global RoPE thresholds must be "
                "non-negative."
            )


        def starts(length, tile):
            # Strict non-overlapping partition. The final tile is smaller when
            # the axis length is not divisible by the configured tile size.
            return list(range(0, length, tile))

        @torch.amp.autocast('cuda', enabled=False)
        def rope_apply_absolute(x, frame_idx, y_idx, x_idx, freqs):
            """Apply RoPE using absolute full-canvas positions per token."""
            if x.dim() != 3:
                raise ValueError(
                    "rope_apply_absolute expects [tokens, heads, head_dim], "
                    f"got {tuple(x.shape)}")
            n, c = x.size(1), x.size(2) // 2
            freq_t, freq_y, freq_x = freqs.split(
                [c - 2 * (c // 3), c // 3, c // 3], dim=1)
            x_complex = torch.view_as_complex(
                x.to(torch.float64).reshape(x.size(0), n, -1, 2))
            freqs_i = torch.cat([
                freq_t[frame_idx],
                freq_y[y_idx],
                freq_x[x_idx],
            ],dim=1).view(x.size(0), 1, -1)
            x_out = torch.view_as_real(x_complex * freqs_i).flatten(2)
            return x_out.float().type_as(x)

        def rope_apply_absolute_chunked(x, frame_idx, y_idx, x_idx, freqs,
                                        chunk_size=4096):
            """Apply absolute RoPE without a full-sequence float64 temporary."""
            if x.size(0) <= chunk_size:
                return rope_apply_absolute(
                    x, frame_idx, y_idx, x_idx, freqs)
            output = torch.empty_like(x)
            for start in range(0, x.size(0), chunk_size):
                end = min(start + chunk_size, x.size(0))
                output[start:end].copy_(
                    rope_apply_absolute(
                        x[start:end],
                        frame_idx[start:end],
                        y_idx[start:end],
                        x_idx[start:end],
                        freqs))
            return output


        def warp_axis_positions(pos, tile_min, tile_max, max_pos,
                                max_relative, rope_threshold):
            """Compress only positions whose distance from a tile exceeds the
            training-relative range.

            The result satisfies |key - query| <= max_relative for every query
            position in [tile_min, tile_max]. Nearby positions retain their
            original full-canvas coordinates.
            """
            tile_span = float(tile_max - tile_min)
            if tile_span > float(max_relative):
                raise ValueError(
                    "A self-attention tile exceeds the configured RoPE "
                    f"relative range ({tile_span:g} > {max_relative}). "
                    "Reduce the tile size.")

            external_budget = float(max_relative) - tile_span
            neg_room = float(tile_min)
            pos_room = float(max_pos - tile_max)
            t_neg = min(float(rope_threshold), neg_room, external_budget)
            t_pos = min(float(rope_threshold), pos_room, external_budget)

            left_keep = float(tile_min) - t_neg
            right_keep = float(tile_max) + t_pos
            left_target = max(0.0, float(tile_max) - float(max_relative))
            right_target = min(float(max_pos),
                               float(tile_min) + float(max_relative))

            pos_float = pos.float()
            if left_keep > 0.0 and left_target > 0.0:
                left_warped = left_target + (
                    pos_float / left_keep) * (left_keep - left_target)
            else:
                left_warped = pos_float

            right_source_span = float(max_pos) - right_keep
            right_target_span = right_target - right_keep
            if right_source_span > 0.0 and right_target < float(max_pos):
                right_warped = right_keep + (
                    (pos_float - right_keep) / right_source_span
                ) * right_target_span
            else:
                right_warped = pos_float

            warped = torch.where(
                pos_float < left_keep,
                left_warped,
                torch.where(pos_float > right_keep, right_warped, pos_float))
            return torch.round(warped).long().clamp(0, max_pos)

        def get_tile_geometry(f, h, w, device):
            """Cache feature-independent tile coordinates and RoPE index maps.

            Store only the per-axis maps (O(H + W) per tile), not full
            per-token complex phase tensors (O(F*H*W) per tile).
            """
            cache = self._cinescale_tile_geometry_cache
            if cache is None:
                cache = {}
                self._cinescale_tile_geometry_cache = cache
            cache_key = (
                f, h, w, str(device), tile_h, tile_w,
                bool(self.block_tiled_attn_compress_rope),
                float(rope_threshold_y), float(rope_threshold_x),
                int(max_relative_y), int(max_relative_x))
            plan = cache.get(cache_key)
            if plan is not None:
                return plan

            frame_axis = torch.arange(f, device=device, dtype=torch.long)
            y_axis = torch.arange(h, device=device, dtype=torch.long)
            x_axis = torch.arange(w, device=device, dtype=torch.long)
            frame_area = h * w
            all_frame_idx = frame_axis.view(f, 1, 1).expand(f, h, w).reshape(-1)
            all_y_idx = y_axis.view(1, h, 1).expand(f, h, w).reshape(-1)
            all_x_idx = x_axis.view(1, 1, w).expand(f, h, w).reshape(-1)
            tile_plans = {}
            for y0 in starts(h, tile_h):
                for x0 in starts(w, tile_w):
                    y1, x1 = min(y0 + tile_h, h), min(x0 + tile_w, w)
                    cy0, cy1 = max(0, y0), min(h, y1)
                    cx0, cx1 = max(0, x0), min(w, x1)
                    tile_frame = frame_axis.view(f, 1, 1).expand(
                        f, cy1 - cy0, cx1 - cx0).reshape(-1)
                    tile_y = torch.arange(cy0, cy1, device=device,
                                          dtype=torch.long).view(1, cy1-cy0, 1).expand(
                                              f, cy1-cy0, cx1-cx0).reshape(-1)
                    tile_x = torch.arange(cx0, cx1, device=device,
                                          dtype=torch.long).view(1, 1, cx1-cx0).expand(
                                              f, cy1-cy0, cx1-cx0).reshape(-1)
                    tile_global_idx = tile_frame * frame_area + tile_y * w + tile_x
                    tile_y_min, tile_y_max = y0, y1 - 1
                    tile_x_min, tile_x_max = x0, x1 - 1
                    warped_y_axis = (
                        warp_axis_positions(y_axis, tile_y_min, tile_y_max,
                                            h - 1, max_relative_y,
                                            rope_threshold_y)
                        if self.block_tiled_attn_compress_rope else y_axis)
                    warped_x_axis = (
                        warp_axis_positions(x_axis, tile_x_min, tile_x_max,
                                            w - 1, max_relative_x,
                                            rope_threshold_x)
                        if self.block_tiled_attn_compress_rope else x_axis)
                    tile_plans[(y0, x0)] = {
                        "bounds": (cy0, cy1, cx0, cx1),
                        "tile_frame": tile_frame,
                        "tile_y": tile_y,
                        "tile_x": tile_x,
                        "tile_global_idx": tile_global_idx,
                        "warped_y_axis": warped_y_axis,
                        "warped_x_axis": warped_x_axis,
                    }
            plan = {
                "all_frame_idx": all_frame_idx,
                "all_y_idx": all_y_idx,
                "all_x_idx": all_x_idx,
                "tile_coords": tuple(tile_plans),
                "tiles": tile_plans,
            }
            # Keep a small number of recent canvas plans so repeated
            # multi-resolution runs do not retain every geometry forever.
            if len(cache) >= 4:
                cache.pop(next(iter(cache)))
            cache[cache_key] = plan
            return plan

        distributed_mode = (
            distributed_kv_prepare_fn is not None
            and distributed_prepared_attention_fn is not None
            and sequence_world_size > 1)
        if distributed_mode:
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError(
                    "Distributed tiled attention requires an initialized "
                    "torch.distributed process group.")
            if self.num_heads % sequence_world_size != 0:
                raise ValueError(
                    "Wan attention heads must be divisible by the sequence "
                    f"parallel world size ({self.num_heads} heads, "
                    f"{sequence_world_size} ranks).")
            if torch.is_grad_enabled():
                raise RuntimeError(
                    "Distributed tiled self-attention is an inference-only "
                    "path and must run with gradients disabled.")

            local_s = hidden_states.size(1)
            for batch_idx, (f, h, w) in enumerate(grid_sizes.tolist()):
                seq_len = int(seq_lens[batch_idx].item())
                local_start = sequence_rank * local_s
                local_end = local_start + local_s
                hidden_local = hidden_states[batch_idx]
                canvas = out[batch_idx]
                frame_area = h * w

                k_local_raw = self.norm_k(self.k(hidden_local)).view(
                    1, local_s, self.num_heads, self.head_dim)
                v_local = self.v(hidden_local).view(
                    1, local_s, self.num_heads, self.head_dim)
                k_prepared_raw, v_prepared = distributed_kv_prepare_fn(
                    k_local_raw, v_local)
                del k_local_raw, v_local

                prepared_s = k_prepared_raw.size(1)
                geometry = get_tile_geometry(f, h, w, attn_device)
                key_geometry_key = (seq_len, prepared_s)
                key_geometry = geometry.get("distributed_key_positions", {}).get(
                    key_geometry_key)
                if key_geometry is None:
                    key_global_idx = torch.arange(
                        prepared_s, device=attn_device, dtype=torch.long)
                    valid_key = key_global_idx < seq_len
                    safe_key_idx = key_global_idx.clamp(
                        min=0, max=max(seq_len - 1, 0))
                    key_frame = torch.div(
                        safe_key_idx, frame_area, rounding_mode="floor")
                    key_spatial = safe_key_idx.remainder(frame_area)
                    key_y = torch.div(
                        key_spatial, w, rounding_mode="floor")
                    key_x = key_spatial.remainder(w)
                    key_geometry = (
                        torch.where(valid_key, key_frame,
                                    torch.zeros_like(key_frame)),
                        torch.where(valid_key, key_y, torch.zeros_like(key_y)),
                        torch.where(valid_key, key_x, torch.zeros_like(key_x)))
                    geometry.setdefault("distributed_key_positions", {})[
                        key_geometry_key] = key_geometry
                key_frame, key_y, key_x = key_geometry
                for y0, x0 in geometry["tile_coords"]:
                    tile_plan = geometry["tiles"][(y0, x0)]
                    cy0, cy1, cx0, cx1 = tile_plan["bounds"]
                    y1, x1 = min(y0 + tile_h, h), min(x0 + tile_w, w)
                    iy0, iy1 = y0 - cy0, y1 - cy0
                    ix0, ix1 = x0 - cx0, x1 - cx0
                    tile_frame = tile_plan["tile_frame"]
                    tile_y = tile_plan["tile_y"]
                    tile_x = tile_plan["tile_x"]
                    tile_global_idx = tile_plan["tile_global_idx"]
                    crop_len = tile_global_idx.numel()

                    # Gather only this tile's hidden states. Each token has one
                    # source rank, so summing sparse contributions reconstructs
                    # the tile without replicating the full video sequence.
                    tile_hidden = hidden_local.new_zeros(crop_len, self.dim)
                    source_owned = (
                        (tile_global_idx >= local_start)
                        & (tile_global_idx < local_end))
                    if source_owned.any():
                        source_offsets = (
                            tile_global_idx[source_owned] - local_start)
                        tile_hidden[source_owned] = hidden_local[source_offsets]
                    dist.all_reduce(tile_hidden, op=dist.ReduceOp.SUM)

                    q_per_rank = (
                        crop_len + sequence_world_size - 1
                    ) // sequence_world_size
                    q_partition_start = sequence_rank * q_per_rank
                    q_partition_end = min(
                        q_partition_start + q_per_rank, crop_len)
                    q_valid = max(
                        0, q_partition_end - q_partition_start)
                    q_hidden = hidden_local.new_zeros(
                        q_per_rank, self.dim)
                    q_frame = torch.zeros(
                        q_per_rank, device=attn_device, dtype=torch.long)
                    q_y = torch.zeros_like(q_frame)
                    q_x = torch.zeros_like(q_frame)
                    if q_valid:
                        q_slice = slice(q_partition_start, q_partition_end)
                        q_hidden[:q_valid] = tile_hidden[q_slice]
                        q_frame[:q_valid] = tile_frame[q_slice]
                        q_y[:q_valid] = tile_y[q_slice]
                        q_x[:q_valid] = tile_x[q_slice]
                    del tile_hidden

                    q_local = self.norm_q(self.q(q_hidden)).view(
                        q_per_rank, self.num_heads, self.head_dim)
                    q_local = rope_apply_absolute_chunked(
                        q_local, q_frame, q_y, q_x, freqs).unsqueeze(0)

                    if self.block_tiled_attn_compress_rope:
                        warped_y = tile_plan["warped_y_axis"][key_y]
                        warped_x = tile_plan["warped_x_axis"][key_x]
                    else:
                        warped_y, warped_x = key_y, key_x
                    k_prepared = rope_apply_absolute_chunked(
                        k_prepared_raw.squeeze(0), key_frame, warped_y,
                        warped_x, freqs).unsqueeze(0)

                    y_local = distributed_prepared_attention_fn(
                        q_local,
                        k_prepared,
                        v_prepared,
                        seq_lens[batch_idx:batch_idx + 1],
                        window_size=self.window_size,
                        softmax_scale=scale)
                    gathered_y = [
                        torch.empty_like(y_local)
                        for _ in range(sequence_world_size)
                    ]
                    dist.all_gather(gathered_y, y_local)
                    y_crop = torch.cat(gathered_y, dim=1)[
                        0, :crop_len].view(
                            f, cy1 - cy0, cx1 - cx0,
                            self.num_heads, self.head_dim)
                    del q_local, k_prepared, y_local, gathered_y

                    y_inner = y_crop[:, iy0:iy1, ix0:ix1]
                    core_frame = torch.arange(
                        f, device=attn_device, dtype=torch.long).view(
                            f, 1, 1).expand(
                                f, y1 - y0, x1 - x0).reshape(-1)
                    core_y = torch.arange(
                        y0, y1, device=attn_device, dtype=torch.long).view(
                            1, y1 - y0, 1).expand(
                                f, y1 - y0, x1 - x0).reshape(-1)
                    core_x = torch.arange(
                        x0, x1, device=attn_device, dtype=torch.long).view(
                            1, 1, x1 - x0).expand(
                                f, y1 - y0, x1 - x0).reshape(-1)
                    core_global_idx = (
                        core_frame * frame_area + core_y * w + core_x)
                    output_owned = (
                        (core_global_idx >= local_start)
                        & (core_global_idx < local_end))
                    if output_owned.any():
                        local_output_idx = (
                            core_global_idx[output_owned] - local_start)
                        owned_output = y_inner.reshape(
                            -1, self.num_heads,
                            self.head_dim)[output_owned]
                        canvas[local_output_idx] = owned_output.to(
                            dtype=canvas.dtype)
                    del y_crop, y_inner

                del k_prepared_raw, v_prepared
            return out

        tile_world_size = (
            dist.get_world_size()
            if dist.is_available() and dist.is_initialized() else 1)
        tile_rank = (
            dist.get_rank()
            if dist.is_available() and dist.is_initialized() else 0)

        for batch_idx, (f, h, w) in enumerate(grid_sizes.tolist()):
            seq_len = int(seq_lens[batch_idx].item())
            if project_from_hidden:
                hidden_grid = hidden_states[batch_idx, :seq_len].view(
                    f, h, w, self.dim)
            canvas = out[batch_idx, :seq_len].view(
                f, h, w, self.num_heads, self.head_dim)
            all_k_flat = None
            all_v_flat = None
            all_frame_idx = None
            all_y_idx = None
            all_x_idx = None

            if torch.is_grad_enabled():
                raise RuntimeError(
                    "Full-global tiled self-attention is an inference-only "
                    "path and must run with gradients disabled.")
            hidden_flat = hidden_grid.reshape(seq_len, self.dim)
            projection_chunk_size = 8192
            first_end = min(projection_chunk_size, seq_len)
            first_hidden = hidden_flat[:first_end]
            first_k = self.norm_k(self.k(first_hidden)).view(
                first_end, self.num_heads, self.head_dim)
            first_v = self.v(first_hidden).view(
                first_end, self.num_heads, self.head_dim)
            all_k_flat = first_k.new_empty(
                seq_len, self.num_heads, self.head_dim)
            all_v_flat = first_v.new_empty(
                seq_len, self.num_heads, self.head_dim)
            all_k_flat[:first_end].copy_(first_k)
            all_v_flat[:first_end].copy_(first_v)
            del first_hidden, first_k, first_v
            for start in range(first_end, seq_len,
                                projection_chunk_size):
                end = min(start + projection_chunk_size, seq_len)
                hidden_chunk = hidden_flat[start:end]
                all_k_flat[start:end].copy_(
                    self.norm_k(self.k(hidden_chunk)).view(
                        end - start, self.num_heads, self.head_dim))
                all_v_flat[start:end].copy_(
                    self.v(hidden_chunk).view(
                        end - start, self.num_heads, self.head_dim))
            geometry = get_tile_geometry(f, h, w, attn_device)
            all_frame_idx = geometry["all_frame_idx"]
            all_y_idx = geometry["all_y_idx"]
            all_x_idx = geometry["all_x_idx"]
            tile_coords = geometry["tile_coords"]
            if tile_coords:
                for tile_index, (y0, x0) in enumerate(tile_coords):
                    if tile_index % tile_world_size != tile_rank:
                        continue
                    tile_plan = geometry["tiles"][(y0, x0)]
                    cy0, cy1, cx0, cx1 = tile_plan["bounds"]
                    y1, x1 = min(y0 + tile_h, h), min(x0 + tile_w, w)
                    iy0, iy1 = y0 - cy0, y1 - cy0
                    ix0, ix1 = x0 - cx0, x1 - cx0
                    # Rectified global RoPE is bounded against the output core.
                    crop_len = f * (cy1 - cy0) * (cx1 - cx0)
                    if project_from_hidden:
                        hidden_crop = hidden_grid[:, cy0:cy1,
                                                  cx0:cx1].reshape(
                                                      1, crop_len, self.dim)
                        q_flat = self.norm_q(self.q(hidden_crop)).view(
                            1, crop_len, self.num_heads, self.head_dim)

                    local_frame = tile_plan["tile_frame"]
                    local_y = tile_plan["tile_y"]
                    local_x = tile_plan["tile_x"]
                    q_flat = rope_apply_absolute(
                        q_flat.squeeze(0), local_frame, local_y, local_x,
                        freqs).unsqueeze(0)
                    global_k_flat = None
                    if self.block_tiled_attn_compress_rope:
                        g_y = tile_plan["warped_y_axis"][all_y_idx]
                        g_x = tile_plan["warped_x_axis"][all_x_idx]
                    else:
                        g_y, g_x = all_y_idx, all_x_idx
                    global_k_flat = rope_apply_absolute_chunked(
                        all_k_flat, all_frame_idx, g_y, g_x,
                        freqs).unsqueeze(0)
                    y_crop = flash_attention(
                        q=q_flat,
                        k=global_k_flat,
                        v=all_v_flat.unsqueeze(0),
                        softmax_scale=scale).view(
                            f, cy1 - cy0, cx1 - cx0, self.num_heads,
                            self.head_dim)
                    del global_k_flat

                    y_inner = y_crop[:, iy0:iy1, ix0:ix1]
                    canvas[:, y0:y1, x0:x1] = y_inner.to(
                        dtype=canvas.dtype)

            if tile_world_size > 1:
                dist.all_reduce(canvas, op=dist.ReduceOp.SUM)

        return out

class WanCrossAttention(WanSelfAttention):

    def forward(self,
                x,
                context,
                context_lens):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)

        # compute attention
        x = flash_attention(q, k, v, k_lens=context_lens)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanAttentionBlock(nn.Module):

    def __init__(self,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm,
                                          eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WanCrossAttention(dim, num_heads, (-1, -1), qk_norm,
                                            eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def _forward_upstream(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, L1, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        assert e.dtype == torch.float32
        with torch.amp.autocast('cuda', dtype=torch.float32):
            e = (self.modulation.unsqueeze(0) + e).chunk(6, dim=2)
        assert e[0].dtype == torch.float32

        # self-attention
        y = self.self_attn(
            self.norm1(x).float() * (1 + e[1].squeeze(2)) + e[0].squeeze(2),
            seq_lens, grid_sizes, freqs)
        with torch.amp.autocast('cuda', dtype=torch.float32):
            x = x + y * e[2].squeeze(2)

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e):
            x = x + self.cross_attn(self.norm3(x), context, context_lens)
            y = self.ffn(
                self.norm2(x).float() * (1 + e[4].squeeze(2)) + e[3].squeeze(2))
            with torch.amp.autocast('cuda', dtype=torch.float32):
                x = x + y * e[5].squeeze(2)
            return x

        x = cross_attn_ffn(x, context, context_lens, e)
        return x

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, L1, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        if (not self.self_attn.block_tiled_attn_enabled
                and not self.self_attn.block_tiled_attn_global_rope_scaling
                and not self.self_attn.block_tiled_attn_ntk_rope_scaling):
            return self._forward_upstream(
                x, e, seq_lens, grid_sizes, freqs, context, context_lens)

        assert e.dtype == torch.float32
        with torch.amp.autocast('cuda', dtype=torch.float32):
            e = (self.modulation.unsqueeze(0) + e).chunk(6, dim=2)
        assert e[0].dtype == torch.float32

        # LayerNorm/modulation and the MLP operate independently on every
        # token.  At high resolutions, materializing their full-sequence
        # float32/FFN intermediates can consume several GiB per rank.  Keep
        # the same computation, but bound those intermediates to a token
        # chunk.  The attention call still receives the complete sequence.
        token_chunk_size = 2048

        def modulation_slice(value, start, end):
            value = value.squeeze(2)
            return value if value.shape[1] == 1 else value[:, start:end]

        def modulate_in_chunks(hidden, norm, scale, bias):
            output = torch.empty_like(hidden, dtype=torch.float32)
            for start in range(0, hidden.shape[1], token_chunk_size):
                end = min(start + token_chunk_size, hidden.shape[1])
                modulated = norm(hidden[:, start:end]).float()
                modulated = (
                    modulated
                    * (1 + modulation_slice(scale, start, end))
                    + modulation_slice(bias, start, end)
                )
                output[:, start:end].copy_(modulated)
            return output

        def ffn_in_chunks(hidden, scale, bias):
            output = torch.empty_like(hidden)
            for start in range(0, hidden.shape[1], token_chunk_size):
                end = min(start + token_chunk_size, hidden.shape[1])
                modulated = self.norm2(hidden[:, start:end]).float()
                modulated = (
                    modulated
                    * (1 + modulation_slice(scale, start, end))
                    + modulation_slice(bias, start, end)
                )
                output[:, start:end].copy_(self.ffn(modulated))
            return output

        def add_residual_in_chunks(hidden, residual, scale=None):
            # Modulation parameters are float32, so the original expression
            # produces a float32 residual stream.  Preserve that behavior,
            # but update it in place so a full-sequence float32 temporary is
            # never materialized.
            if hidden.dtype != torch.float32:
                hidden = hidden.float()
            for start in range(0, hidden.shape[1], token_chunk_size):
                end = min(start + token_chunk_size, hidden.shape[1])
                update = residual[:, start:end].float()
                if scale is not None:
                    update = update * modulation_slice(scale, start, end)
                hidden[:, start:end].add_(update)
            return hidden

        # self-attention
        self_attn_input = modulate_in_chunks(x, self.norm1, e[1], e[0])
        y = self.self_attn(
            self_attn_input,
            seq_lens, grid_sizes, freqs)
        del self_attn_input
        x = add_residual_in_chunks(x, y, e[2])
        del y

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e):
            cross_attn_output = self.cross_attn(
                self.norm3(x),
                context,
                context_lens
            )
            x = add_residual_in_chunks(x, cross_attn_output)
            del cross_attn_output
            y = ffn_in_chunks(x, e[4], e[3])
            x = add_residual_in_chunks(x, y, e[5])
            del y
            return x

        x = cross_attn_ffn(x, context, context_lens, e)
        return x


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, L1, C]
        """
        assert e.dtype == torch.float32
        with torch.amp.autocast('cuda', dtype=torch.float32):
            e = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2)
            x = (
                self.head(
                    self.norm(x) * (1 + e[1].squeeze(2)) + e[0].squeeze(2)))
        return x


class WanModel(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    ]
    _no_split_modules = ['WanAttentionBlock']

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            window_size (`tuple`, *optional*, defaults to (-1, -1)):
                Window size for local attention (-1 indicates global attention)
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v', 'ti2v', 's2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        self.blocks = nn.ModuleList([
            WanAttentionBlock(dim, ffn_dim, num_heads, window_size, qk_norm,
                              cross_attn_norm, eps) for _ in range(num_layers)
        ])

        # head
        self.head = Head(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
                               dim=1)

        # initialize weights
        self.init_weights()

    def forward(
        self,
        x,
        t,
        context,
        seq_len,
        y=None
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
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
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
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
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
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

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return [u.float() for u in x]

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)
