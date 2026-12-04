"""CPU parity checks against a separately downloaded official Wan2.2 checkout.

Usage: python tests/test_upstream_alignment.py --upstream /path/to/Wan2.2
Requires torch and numpy. Uses SDPA instead of CUDA FlashAttention and loads
source definitions without importing Wan's CUDA-initializing package.
This is numerical unit coverage, not a checkpoint or NCCL integration test.
"""
import argparse
import ast
import math
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist

LOCAL = Path(__file__).resolve().parents[1]
UPSTREAM = None


def cpu_attention(q, k, v, k_lens=None, softmax_scale=None, **kwargs):
    outputs = []
    for i in range(q.shape[0]):
        length = int(k_lens[i]) if k_lens is not None else k.shape[1]
        out = torch.nn.functional.scaled_dot_product_attention(
            q[i:i+1].transpose(1, 2).float(),
            k[i:i+1, :length].transpose(1, 2).float(),
            v[i:i+1, :length].transpose(1, 2).float(), scale=softmax_scale)
        outputs.append(out.transpose(1, 2).to(q.dtype))
    return torch.cat(outputs)


def definitions(path, names=None, **extra):
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
             and (names is None or n.name in names)]
    ns = dict(torch=torch, nn=nn, dist=dist, math=math, np=np,
              flash_attention=cpu_attention, ModelMixin=nn.Module,
              ConfigMixin=type('ConfigMixin', (), {}), register_to_config=lambda f: f)
    ns.update(extra)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def distributed_worker(rank, rendezvous):
    """Exercise real collectives with CPU all-gather emulating NCCL all-to-all."""
    torch.set_num_threads(1)
    ns = definitions(LOCAL / 'wan/modules/model.py')
    torch.manual_seed(123)
    attention = ns['WanSelfAttention'](32, 4).eval()
    attention.block_tiled_attn_enabled = True
    attention.block_tiled_attn_tile_h = 2
    attention.block_tiled_attn_tile_w = 3
    attention.block_tiled_attn_max_relative_y = 2
    attention.block_tiled_attn_max_relative_x = 3
    freqs = ns['rope_params'](1024, 8)
    cases = []
    with torch.no_grad():
        for frames in (1, 2):
            length = frames * 5 * 7
            padded = (length + 1) // 2 * 2
            hidden = torch.randn(1, padded, 32)
            lengths = torch.tensor([length])
            grid = torch.tensor([[frames, 5, 7]])
            expected = attention(hidden, lengths, grid, freqs)
            cases.append((hidden, lengths, grid, expected))
    dist.init_process_group('gloo', init_method='file://' + rendezvous,
                            rank=rank, world_size=2)
    try:
        def exchange(x, scatter_dim, gather_dim):
            gathered = [torch.empty_like(x) for _ in range(2)]
            dist.all_gather(gathered, x)
            return torch.cat([part.chunk(2, dim=scatter_dim)[rank]
                              for part in gathered], dim=gather_dim).contiguous()
        helpers = definitions(LOCAL / 'wan/distributed/ulysses.py',
                              all_to_all=exchange)
        with torch.no_grad():
            for hidden, lengths, grid, expected in cases:
                shard = hidden.chunk(2, dim=1)[rank].contiguous()
                actual = attention.block_tiled_self_attention(
                    lengths, grid, freqs, hidden_states=shard,
                    distributed_kv_prepare_fn=helpers['prepare_kv_for_distributed_attention'],
                    distributed_prepared_attention_fn=helpers['distributed_attention_with_prepared_kv'],
                    sequence_rank=rank, sequence_world_size=2)
                actual = attention.o(actual.flatten(2))
                valid = max(0, min(shard.shape[1], int(lengths[0]) - rank * shard.shape[1]))
                reference = expected.chunk(2, dim=1)[rank][:, :valid]
                torch.testing.assert_close(actual[:, :valid], reference, rtol=1e-4, atol=1e-5)
    finally:
        dist.destroy_process_group()


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.local = definitions(LOCAL / 'wan/modules/model.py')
        cls.official = definitions(UPSTREAM / 'wan/modules/model.py')

    def test_plain_and_unwarped_tiled_model_match_official(self):
        torch.manual_seed(13)
        kwargs = dict(dim=32, ffn_dim=48, freq_dim=16, text_dim=16,
                      in_dim=4, out_dim=4, num_heads=4, num_layers=2, text_len=5)
        official = self.official['WanModel'](**kwargs).eval()
        local = self.local['WanModel'](**kwargs).eval()
        # Upstream zero-initializes its output head; avoid a vacuous comparison.
        nn.init.normal_(official.head.head.weight, std=0.1)
        local.load_state_dict(official.state_dict(), strict=True)
        latent = [torch.randn(4, 2, 8, 12)]
        context = [torch.randn(3, 16)]
        with torch.no_grad():
            expected = official(latent, torch.tensor([400.]), context, 52)[0]
            actual = local(latent, torch.tensor([400.]), context, 52)[0]
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            for block in local.blocks:
                block.self_attn.block_tiled_attn_enabled = True
                block.self_attn.block_tiled_attn_tile_h = 2
                block.self_attn.block_tiled_attn_tile_w = 3
            actual = local(latent, torch.tensor([400.]), context, 52)[0]
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_chunked_modulation_and_ffn_match_official(self):
        class FixedAttention(nn.Module):
            block_tiled_attn_enabled = True
            def forward(self, x, *args):
                return x * 0.125
        for dtype in (torch.float32, torch.bfloat16):
            torch.manual_seed(19)
            official = self.official['WanAttentionBlock'](16, 32, 2).eval()
            local = self.local['WanAttentionBlock'](16, 32, 2).eval()
            local.load_state_dict(official.state_dict())
            official.self_attn = FixedAttention()
            local.self_attn = FixedAttention()
            x = torch.randn(1, 2051, 16).to(dtype)
            args = (torch.randn(1, 1, 6, 16), torch.tensor([2051]),
                    torch.tensor([[1, 1, 2051]]), None, torch.randn(1, 3, 16), None)
            with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16,
                                                enabled=dtype == torch.bfloat16):
                expected = official(x.clone(), *args)
                actual = local(x.clone(), *args)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_chunked_rope_preserves_upstream_dtype_and_values(self):
        extras = dict(get_rank=lambda: 1, get_world_size=lambda: 2)
        local = definitions(LOCAL / 'wan/distributed/sequence_parallel.py',
                            names={'rope_apply', 'pad_freqs'}, **extras)
        official = definitions(UPSTREAM / 'wan/distributed/sequence_parallel.py',
                               names={'rope_apply', 'pad_freqs'}, **extras)
        freqs = self.local['rope_params'](1024, 8)
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(1, 17, 4, 8).to(dtype)
            grid = torch.tensor([[2, 4, 4]])
            expected = official['rope_apply'](x, grid, freqs)
            actual = local['rope_apply'](x, grid, freqs, chunk_size=5)
            self.assertEqual(actual.dtype, torch.float32)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_base_noise_matches_official_seed_and_upscale_stays_fp32(self):
        ns = definitions(LOCAL / 'cinescale.py', names={
            'parse_size', 'best_latent_size', 'compute_seq_len',
            'create_prompt_noise_latent', 'resize_latent_spatial',
            'resize_latent_to_size'}, F=torch.nn.functional)
        model = SimpleNamespace(vae_stride=(4, 8, 8), patch_size=(1, 2, 2),
                                device='cpu', sp_size=2,
                                vae=SimpleNamespace(dtype=torch.float16,
                                                    model=SimpleNamespace(z_dim=16)))
        generator = torch.Generator().manual_seed(42)
        torch.manual_seed(12345)
        torch.randn(123)  # Model initialization/global RNG cannot alter base noise.
        actual, _, _ = ns['create_prompt_noise_latent'](
            model, '1280*720', 5, generator=generator)
        expected = torch.randn(16, 2, 90, 160,
                               generator=torch.Generator().manual_seed(42))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        resized, _ = ns['resize_latent_to_size'](model, actual, '1280*720', '1920*1080')
        self.assertEqual(resized.dtype, torch.float32)

    def test_solver_and_restart_trajectory_match_upstream(self):
        packages = {}
        for name in ('wan', 'wan.utils'):
            package = ModuleType(name)
            package.__path__ = []
            packages[name] = package
        for stem in ('fm_solvers', 'fm_solvers_unipc'):
            name = 'wan.utils.' + stem
            spec = importlib.util.spec_from_file_location(
                name, UPSTREAM / 'wan/utils' / (stem + '.py'))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            packages[name] = module
        names = {'make_unipc_scheduler', 'make_dpmpp_scheduler',
                 'make_sampling_scheduler', 'reset_scheduler_state',
                 'move_scheduler_to_device', 'denoise_trajectory',
                 'predict_cond_uncond', 'prepare_dit_for_timestep',
                 'guide_scale_for_timestep'}
        ns = definitions(LOCAL / 'cinescale.py', names=names,
                         tqdm=lambda x, **kw: x, is_main_process=lambda: True)
        def expert(factor):
            return lambda latents, t, context, seq_len: [
                latents[0] * factor + context[0].item() + t[0] * 0.0001]
        model = SimpleNamespace(device=torch.device('cpu'), num_train_timesteps=1000,
                                boundary=0.875, param_dtype=torch.bfloat16)
        model._prepare_model_for_timestep = lambda t, boundary, offload: expert(
            0.2 if t >= boundary else 0.1)
        with patch.dict(sys.modules, packages), torch.no_grad():
            for solver in ('unipc', 'dpm++'):
                for start in (0, 3):
                    actual_sched, timesteps, sigmas = ns['make_sampling_scheduler'](
                        model, 8, 12.0, solver)
                    self.assertEqual(actual_sched.config.solver_order, 2)
                    if solver == 'unipc':
                        reference = packages['wan.utils.fm_solvers_unipc'].FlowUniPCMultistepScheduler(
                            num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
                        reference.set_timesteps(8, device='cpu', shift=12.0)
                    else:
                        module = packages['wan.utils.fm_solvers']
                        reference = module.FlowDPMSolverMultistepScheduler(
                            num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
                        module.retrieve_timesteps(reference, device='cpu',
                            sigmas=module.get_sampling_sigmas(8, 12.0))
                    torch.testing.assert_close(timesteps, reference.timesteps)
                    torch.testing.assert_close(sigmas, reference.sigmas)
                    initial = torch.randn(2, 2, 2, 2)
                    expected = initial.clone()
                    reference.set_begin_index(start)
                    for t in reference.timesteps[start:]:
                        factor, guidance = (0.2, 4.0) if t >= 875 else (0.1, 3.0)
                        conditional = expected * factor + 2.0 + t * 0.0001
                        unconditional = expected * factor + t * 0.0001
                        flow = unconditional + guidance * (conditional - unconditional)
                        expected = reference.step(flow[None], t, expected[None],
                                                  return_dict=False)[0][0]
                    actual, _ = ns['denoise_trajectory'](
                        model, initial, [torch.tensor(2.)], [torch.tensor(0.)],
                        8, actual_sched, timesteps, sigmas, 8, start, (3., 4.), False)
                    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_two_rank_tiled_attention_matches_single_rank(self):
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(distributed_worker, args=(str(Path(directory) / 'rendezvous'),),
                     nprocs=2, join=True)

    def test_backbone_components_are_unmodified(self):
        for relative in ('wan/modules/attention.py', 'wan/modules/t5.py',
                         'wan/modules/vae2_1.py', 'wan/modules/vae2_2.py',
                         'wan/utils/fm_solvers.py', 'wan/utils/fm_solvers_unipc.py',
                         'wan/configs/wan_t2v_A14B.py', 'wan/configs/wan_ti2v_5B.py'):
            self.assertEqual((LOCAL / relative).read_bytes(), (UPSTREAM / relative).read_bytes(), relative)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--upstream', required=True, type=Path)
    args, remaining = parser.parse_known_args()
    UPSTREAM = args.upstream
    unittest.main(argv=[__file__] + remaining)
