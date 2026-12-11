"""High-throughput CUDA Graph + torch.compile + BF16 runners for EntityV2.

Provides three drop-in accelerated runners on CUDA while preserving exact
mathematical semantics and transparent fallback on CPU or non-EntityV2 models:

- ``FastEvalRunner``: fixed-shape CUDA-Graphed greedy inference for evaluation
  and teacher/student campaign rollouts.
- ``FastSupervisedRunner``: GPU-resident dataset + packed-bitmask CUDA-Graphed
  BC/OPD supervised training epoch with zero per-step CPU-GPU sync.
- ``FastPPORunner``: CUDA-Graphed rollout sampling (direct multinomial + value)
  with GPU-resident rollout slabs and CUDA-Graphed PPO minibatch updates.
"""

from __future__ import annotations

import copy
import os
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from entity_v2 import ACTION_COUNT, EntityV2, OBS_FIELDS, PHASE_BATTLE
from xla_runtime import XLAEvalRunner, is_xla_device, resolve_device

_TF32_CONFIGURED = False


def _configure_cuda_math() -> None:
    global _TF32_CONFIGURED
    if not _TF32_CONFIGURED and torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        _TF32_CONFIGURED = True


def unwrap_entity_v2(model: nn.Module | None) -> EntityV2 | None:
    """Return the underlying ``EntityV2`` module if present."""
    if model is None:
        return None
    if isinstance(model, EntityV2):
        return model
    backbone = getattr(model, "backbone", None)
    if isinstance(backbone, EntityV2):
        return backbone
    policy = getattr(model, "policy", None)
    if policy is not None:
        return unwrap_entity_v2(policy)
    return None


def set_optimizer_lr(optimizer: torch.optim.Optimizer, base_lr: float) -> None:
    """Update each group's scaled LR without replacing tensors used by CUDA graphs."""
    for group in optimizer.param_groups:
        lr = base_lr * group.get("lr_scale", 1.0)
        if torch.is_tensor(group["lr"]):
            group["lr"].fill_(lr)
        else:
            group["lr"] = lr


def fast_gpu_enabled(model: nn.Module | None, device: str | torch.device) -> bool:
    """Return True when CUDA-Graphed fast EntityV2 execution should be used."""
    if os.environ.get("ASTRA_DISABLE_FAST_GPU", "").strip() in ("1", "true", "yes"):
        return False
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    bb = unwrap_entity_v2(model)
    return bb is not None and hasattr(bb, "forward_packed")


def _amp_dtype() -> torch.dtype:
    mode = os.environ.get("ASTRA_FAST_PRECISION", "bf16").strip().lower()
    if mode in ("fp32", "float32"):
        return torch.float32
    if mode in ("fp16", "float16"):
        return torch.float16
    return torch.bfloat16


def _pack_capacities(batch_size: int, *, battle_per_row: int = 72, camp_per_row: int = 12) -> tuple[int, int]:
    cap_b = max(batch_size * battle_per_row, 1024)
    cap_c = max(batch_size * camp_per_row, 256)
    return cap_b, cap_c


def _coarse_cap(needed: int, minimum: int) -> int:
    cap = minimum
    while cap < needed:
        cap *= 2
    return cap


def _next_bucket(n: int, max_size: int) -> int:
    if n >= max_size:
        return max_size
    b = 16
    while b < n and b < max_size:
        b *= 2
    return min(b, max_size)


class FastEvalRunner:
    """CUDA-Graphed greedy inference runner with pinned H2D staging and overflow safety."""

    def __init__(self, model: nn.Module, max_batch: int, device: str | torch.device, *,
                 value_heads: tuple[nn.Module, nn.Module] | None = None) -> None:
        _configure_cuda_math()
        self.device = torch.device(device)
        self.backbone = unwrap_entity_v2(model)
        if self.backbone is None:
            raise TypeError("FastEvalRunner requires an EntityV2 model")
        self.value_heads = value_heads
        self.max_batch = int(max_batch)
        self.preview_dim = int(getattr(self.backbone.config, "preview_dim", 0))
        self.amp_dtype = _amp_dtype()
        self._graphs: dict[int, dict[str, Any]] = {}
        self._stream = torch.cuda.Stream(device=self.device)
        # Pre-allocate pinned host buffers at max_batch for fast DMA.
        self._h_obs = torch.zeros((self.max_batch, OBS_FIELDS), dtype=torch.int16, pin_memory=True)
        self._h_legal = torch.zeros((self.max_batch, ACTION_COUNT), dtype=torch.bool, pin_memory=True)
        self._h_legal[:, 0] = True
        self._h_obs_np = self._h_obs.numpy()
        self._h_legal_np = self._h_legal.numpy()
        if self.preview_dim > 0:
            self._h_prev = torch.zeros(
                (self.max_batch, ACTION_COUNT, self.preview_dim), dtype=torch.int16, pin_memory=True
            )
            self._h_prev_np = self._h_prev.numpy()
        else:
            self._h_prev = None
            self._h_prev_np = None

    def _build_graph(self, bs: int) -> dict[str, Any]:
        cap_b, cap_c = _pack_capacities(bs, battle_per_row=72, camp_per_row=12)
        s_obs = torch.zeros((bs, OBS_FIELDS), dtype=torch.int16, device=self.device)
        s_legal = torch.zeros((bs, ACTION_COUNT), dtype=torch.bool, device=self.device)
        s_legal[:, 0] = True
        s_prev = (
            torch.zeros((bs, ACTION_COUNT, self.preview_dim), dtype=torch.int16, device=self.device)
            if self.preview_dim > 0
            else None
        )
        bb = self.backbone
        amp_dtype = self.amp_dtype
        use_amp = amp_dtype != torch.float32

        heads = self.value_heads
        use_compile = os.environ.get("ASTRA_FAST_NO_COMPILE", "").strip().lower() not in ("1", "true", "yes")

        def format_output(scores, hidden, legal, counters):
            scores = scores.float()
            overflow = ((counters[0] > cap_b) | (counters[1] > cap_c)).to(torch.int32).unsqueeze(0)
            nonfinite = ((~torch.isfinite(scores)) & legal).any().to(torch.int32).unsqueeze(0)
            if heads is not None:
                values = torch.cat([head(hidden.float()) for head in heads], dim=1)
                meta = torch.cat((overflow, nonfinite)).to(torch.float32)
                return torch.cat((scores.flatten(), values.flatten(), meta))
            actions = scores.argmax(dim=1).to(torch.int32)
            return torch.cat((actions, overflow, nonfinite), dim=0)

        if s_prev is not None:
            def infer_fn(obs: torch.Tensor, legal: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        scores, _, _, _, hidden, counters, _ = bb.forward_packed(
                            obs,
                            legal,
                            cap_b=cap_b,
                            cap_c=cap_c,
                            packed_bits=False,
                            canonical_board=True,
                            preview_dense=prev,
                        )
                else:
                    scores, _, _, _, hidden, counters, _ = bb.forward_packed(
                        obs,
                        legal,
                        cap_b=cap_b,
                        cap_c=cap_c,
                        packed_bits=False,
                        canonical_board=True,
                        preview_dense=prev,
                    )
                return format_output(scores, hidden, legal, counters)
        else:
            def infer_fn(obs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        scores, _, _, _, hidden, counters, _ = bb.forward_packed(
                            obs, legal, cap_b=cap_b, cap_c=cap_c, packed_bits=False, canonical_board=True
                        )
                else:
                    scores, _, _, _, hidden, counters, _ = bb.forward_packed(
                        obs, legal, cap_b=cap_b, cap_c=cap_c, packed_bits=False, canonical_board=True
                    )
                return format_output(scores, hidden, legal, counters)

        if use_compile:
            infer_fn = torch.compile(infer_fn, mode="default")

        bb.eval()
        with torch.inference_mode():
            self._stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._stream):
                for _ in range(3):
                    _ = infer_fn(s_obs, s_legal, s_prev) if s_prev is not None else infer_fn(s_obs, s_legal)
            torch.cuda.current_stream(self.device).wait_stream(self._stream)
            torch.cuda.synchronize(self.device)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self._stream):
                s_out = infer_fn(s_obs, s_legal, s_prev) if s_prev is not None else infer_fn(s_obs, s_legal)
            torch.cuda.synchronize(self.device)

        h_out = torch.empty(s_out.shape, dtype=s_out.dtype, pin_memory=True)
        return dict(
            bs=bs,
            cap_b=cap_b,
            cap_c=cap_c,
            s_obs=s_obs,
            s_legal=s_legal,
            s_prev=s_prev,
            s_out=s_out,
            h_out=h_out,
            h_out_np=h_out.numpy(),
            graph=graph,
        )

    def warmup(self):
        """Compile and capture the fixed-size graph before timed inference."""
        if self.max_batch not in self._graphs:
            self._graphs[self.max_batch] = self._build_graph(self.max_batch)

    def greedy_actions(
        self,
        obs_np: np.ndarray,
        legal_np: np.ndarray,
        preview_np: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return one int32 greedy legal action per row."""
        if self.value_heads is not None:
            raise RuntimeError("use policy_values with value heads")
        return self._evaluate(obs_np, legal_np, preview_np)

    def policy_values(self, obs_np, legal_np, preview_np=None):
        """Return logits and critic values, in the order of value_heads."""
        if self.value_heads is None:
            raise RuntimeError("policy_values requires value heads")
        return self._evaluate(obs_np, legal_np, preview_np)

    def _evaluate(self, obs_np, legal_np, preview_np):
        n = obs_np.shape[0]
        if n > self.max_batch:
            # Chunk if a caller ever passes a larger batch than configured.
            parts = [
                self._evaluate(
                    obs_np[i : i + self.max_batch],
                    legal_np[i : i + self.max_batch],
                    None if preview_np is None else preview_np[i : i + self.max_batch],
                )
                for i in range(0, n, self.max_batch)
            ]
            if self.value_heads is not None:
                return tuple(np.concatenate(items, axis=0) for items in zip(*parts))
            return np.concatenate(parts, axis=0)

        bs = self.max_batch
        self.warmup()
        entry = self._graphs[bs]

        self._h_obs_np[:n] = obs_np
        self._h_legal_np[:n] = legal_np
        if n < bs:
            self._h_obs_np[n:bs] = obs_np[0]
            self._h_legal_np[n:bs] = False
            self._h_legal_np[n:bs, 0] = True
        if self.preview_dim > 0:
            if preview_np is not None:
                self._h_prev_np[:n] = preview_np
            else:
                self._h_prev_np[:n] = 0
            if n < bs:
                self._h_prev_np[n:bs] = 0

        entry["s_obs"].copy_(self._h_obs[:bs], non_blocking=True)
        entry["s_legal"].copy_(self._h_legal[:bs], non_blocking=True)
        if entry["s_prev"] is not None:
            entry["s_prev"].copy_(self._h_prev[:bs], non_blocking=True)
        entry["graph"].replay()
        entry["h_out"].copy_(entry["s_out"], non_blocking=False)
        out = entry["h_out_np"]
        overflow = int(out[-2])
        nonfinite = int(out[-1])

        if overflow:
            # Exact dense fallback when an extreme batch exceeds packed capacity.
            with torch.inference_mode():
                obs_t = entry["s_obs"][:n]
                legal_t = entry["s_legal"][:n]
                prev_t = None if entry["s_prev"] is None else entry["s_prev"][:n]
                use_amp = self.amp_dtype != torch.float32
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                        scores, _, _, _, hidden = self.backbone.forward_compact(
                            obs_t, legal_t, sparse=False, canonical_board=True, preview_dense=prev_t
                        )
                else:
                    scores, _, _, _, hidden = self.backbone.forward_compact(
                        obs_t, legal_t, sparse=False, canonical_board=True, preview_dense=prev_t
                    )
                if not torch.isfinite(scores[legal_t]).all():
                    raise RuntimeError("nonfinite policy score for a legal action")
                if self.value_heads is not None:
                    values = torch.cat([head(hidden.float()) for head in self.value_heads], dim=1)
                    return scores.float().cpu().numpy(), values.cpu().numpy()
                return scores.argmax(dim=1).to(torch.int32).cpu().numpy()

        if nonfinite:
            raise RuntimeError("nonfinite policy score for a legal action")
        if self.value_heads is not None:
            offset = bs * ACTION_COUNT
            return (out[:offset].reshape(bs, ACTION_COUNT)[:n].copy(),
                    out[offset:-2].reshape(bs, 2)[:n].copy())
        return out[:n].copy()


def get_eval_runner(model: nn.Module, max_batch: int, device: str | torch.device) -> FastEvalRunner | XLAEvalRunner | None:
    """Return a cached fixed-batch runner on supported CUDA and XLA devices."""
    use_xla = is_xla_device(device)
    if not use_xla and not fast_gpu_enabled(model, device):
        return None
    bb = unwrap_entity_v2(model)
    if bb is None:
        if use_xla:
            raise TypeError("XLA evaluation requires an EntityV2 model")
        return None
    dev = resolve_device(device)
    cache = getattr(bb, "_fast_eval_cache", None)
    if cache is None:
        cache = {}
        setattr(bb, "_fast_eval_cache", cache)
    key = (str(dev), int(max_batch))
    runner = cache.get(key)
    if runner is None:
        runner_type = XLAEvalRunner if use_xla else FastEvalRunner
        runner = runner_type(bb, max_batch, dev)
        cache[key] = runner
    return runner


class FastSupervisedRunner:
    """GPU-resident packed-bitmask CUDA-Graphed BC/OPD trainer."""

    def __init__(
        self,
        policy: nn.Module,
        optimizer: torch.optim.Optimizer,
        minibatch: int,
        device: str | torch.device,
    ) -> None:
        _configure_cuda_math()
        self.device = torch.device(device)
        self.policy = policy
        self.backbone = unwrap_entity_v2(policy)
        if self.backbone is None:
            raise TypeError("FastSupervisedRunner requires an EntityV2 policy")
        self.optimizer = optimizer
        self.minibatch = int(minibatch)
        self.amp_dtype = _amp_dtype()
        self._stream = torch.cuda.Stream(device=self.device)
        self._params = [p for p in self.policy.parameters() if p.requires_grad]
        self._graph_cache: dict[tuple[int, int], dict[str, Any]] = {}

    def _get_or_build(
        self,
        cap_b: int,
        cap_c: int,
        all_obs: torch.Tensor,
        all_legal_packed: torch.Tensor,
        all_target: torch.Tensor,
    ) -> dict[str, Any]:
        # Re-capture per dataset tensor set (buffers live on GPU, capture takes ~0.5s after first compile).
        bs = self.minibatch
        bb = self.backbone
        opt = self.optimizer
        params = self._params
        amp_dtype = self.amp_dtype
        use_amp = amp_dtype != torch.float32

        compiled_key = (cap_b, cap_c)
        fwd_fn = self._graph_cache.get(compiled_key)
        if fwd_fn is None:
            @torch.compile(mode="default")
            def _fwd_loss(
                obs: torch.Tensor,
                packed: torch.Tensor,
                target: torch.Tensor,
                row_valid: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits, _, _, _, _, counters, choices = bb.forward_packed(
                            obs,
                            packed,
                            cap_b=cap_b,
                            cap_c=cap_c,
                            packed_bits=True,
                            canonical_board=True,
                        )
                else:
                    logits, _, _, _, _, counters, choices = bb.forward_packed(
                        obs,
                        packed,
                        cap_b=cap_b,
                        cap_c=cap_c,
                        packed_bits=True,
                        canonical_board=True,
                    )
                choices = choices & row_valid
                per_row = F.cross_entropy(logits, target.long(), reduction="none")
                battle = obs[:, 0] == PHASE_BATTLE
                b_mask = battle & choices
                o_mask = (~battle) & choices
                b_cnt = b_mask.sum()
                o_cnt = o_mask.sum()
                b_mean = (per_row * b_mask).sum() / b_cnt.clamp(min=1)
                o_mean = (per_row * o_mask).sum() / o_cnt.clamp(min=1)
                has_b = (b_cnt > 0).to(per_row.dtype)
                has_o = (o_cnt > 0).to(per_row.dtype)
                n_groups = has_b + has_o
                loss = (b_mean * has_b + o_mean * has_o) / n_groups.clamp(min=1)
                has_any = n_groups > 0
                correct = ((logits.argmax(dim=-1) == target) & choices).sum()
                return loss, correct, choices.sum(), has_any

            fwd_fn = _fwd_loss
            self._graph_cache[compiled_key] = fwd_fn

        s_idx = torch.zeros((bs,), dtype=torch.int64, device=self.device)
        s_valid = torch.ones((bs,), dtype=torch.bool, device=self.device)
        s_loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        s_correct_sum = torch.zeros((), dtype=torch.int64, device=self.device)
        s_active_sum = torch.zeros((), dtype=torch.int64, device=self.device)
        s_steps_sum = torch.zeros((), dtype=torch.int64, device=self.device)

        # Save initial weights/optimizer so warmup does not perturb weights before epoch.
        saved_state = {k: v.detach().clone() for k, v in self.policy.state_dict().items()}
        saved_opt_state = {
            p: {
                sk: (sv.detach().clone() if torch.is_tensor(sv) else copy.deepcopy(sv))
                for sk, sv in st.items()
            }
            for p, st in opt.state.items()
        }

        self.policy.train()
        self._stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._stream):
            for _ in range(3):
                opt.zero_grad(set_to_none=False)
                b_obs = all_obs.index_select(0, s_idx)
                b_leg = all_legal_packed.index_select(0, s_idx)
                b_tgt = all_target.index_select(0, s_idx)
                loss, corr, act, has_any = fwd_fn(b_obs, b_leg, b_tgt, s_valid)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                del loss, corr, act, has_any
        torch.cuda.current_stream(self.device).wait_stream(self._stream)
        torch.cuda.synchronize(self.device)

        # Capture full step (gather + fwd + bwd + clip + fused AdamW + GPU metric accum).
        grads = [p.grad for p in params if p.grad is not None]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self._stream):
            torch._foreach_zero_(grads)
            b_obs = all_obs.index_select(0, s_idx)
            b_leg = all_legal_packed.index_select(0, s_idx)
            b_tgt = all_target.index_select(0, s_idx)
            loss, corr, act, has_any = fwd_fn(b_obs, b_leg, b_tgt, s_valid)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            s_loss_sum.add_(loss.detach().to(torch.float64) * has_any.to(torch.float64))
            s_correct_sum.add_(corr)
            s_active_sum.add_(act)
            s_steps_sum.add_(has_any.to(torch.int64))
        torch.cuda.synchronize(self.device)

        # Restore exact pre-warmup weights and optimizer state in-place so captured
        # CUDA Graph tensor addresses stay valid and restored state is never mutated.
        with torch.no_grad():
            for k, p in self.policy.state_dict().items():
                p.copy_(saved_state[k])
            for p, st in opt.state.items():
                prev = saved_opt_state.get(p)
                for sk, sv in st.items():
                    if torch.is_tensor(sv):
                        if prev is not None and sk in prev:
                            sv.copy_(prev[sk])
                        else:
                            sv.zero_()
                    elif prev is not None and sk in prev:
                        st[sk] = copy.deepcopy(prev[sk])
        s_loss_sum.zero_()
        s_correct_sum.zero_()
        s_active_sum.zero_()
        s_steps_sum.zero_()

        return dict(
            graph=graph,
            s_idx=s_idx,
            s_valid=s_valid,
            s_loss_sum=s_loss_sum,
            s_correct_sum=s_correct_sum,
            s_active_sum=s_active_sum,
            s_steps_sum=s_steps_sum,
        )

    def run_epoch(
        self,
        obs_np: np.ndarray,
        packed_legal_np: np.ndarray,
        target_np: np.ndarray,
        order_np: np.ndarray,
        *,
        log_every: int = 0,
        log_fn=None,
    ) -> dict[str, Any]:
        """Run one full supervised epoch on GPU with zero per-step CPU-GPU sync."""
        import time

        start = time.monotonic()
        n = len(order_np)
        bs = self.minibatch

        # Stage entire epoch arrays on GPU once (obs int16 + packed legal uint8 + target int16).
        all_obs = torch.as_tensor(obs_np, dtype=torch.int16, device=self.device).contiguous()
        all_legal = torch.as_tensor(packed_legal_np, dtype=torch.uint8, device=self.device).contiguous()
        all_target = torch.as_tensor(target_np, dtype=torch.int16, device=self.device).contiguous()
        order_t = torch.as_tensor(order_np, dtype=torch.int64, device=self.device).contiguous()

        # Compute exact max battle/camp legal actions across all minibatches in ONE fast pass.
        # Byte popcount LUT on GPU (256 bytes).
        pop_lut = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.int32, device=self.device)
        byte_bits = pop_lut[all_legal.long()]  # [N, 74] int32
        # Battle bits: 0..93 (bytes 0..10 full, byte 11 bits 0..5) and 216..591 (bytes 27..73).
        # Camp bits: 94..215 (byte 11 bits 6..7, bytes 12..26 full).
        b11_battle = pop_lut[(all_legal[:, 11] & 0x3F).long()]
        b11_camp = pop_lut[(all_legal[:, 11] >> 6).long()]
        row_b = byte_bits[:, :11].sum(dim=1) + b11_battle + byte_bits[:, 27:].sum(dim=1)
        row_c = b11_camp + byte_bits[:, 12:27].sum(dim=1)

        pad = (-n) % bs
        if pad:
            pad_idx = torch.arange(pad, device=self.device) % n
            order_padded = torch.cat((order_t, order_t[pad_idx]), dim=0)
        else:
            order_padded = order_t
        n_batches = order_padded.shape[0] // bs
        max_b = int(row_b[order_padded].view(n_batches, bs).sum(dim=1).max().item())
        max_c = int(row_c[order_padded].view(n_batches, bs).sum(dim=1).max().item())
        # Round capacities to coarse power-of-2 buckets to avoid recompilation across epochs.
        cap_b = _coarse_cap(max_b, max(4096, bs * 16))
        cap_c = _coarse_cap(max_c, max(512, bs * 2))

        runner = self._get_or_build(cap_b, cap_c, all_obs, all_legal, all_target)
        graph = runner["graph"]
        s_idx = runner["s_idx"]
        s_valid = runner["s_valid"]
        s_loss_sum = runner["s_loss_sum"]
        s_correct_sum = runner["s_correct_sum"]
        s_active_sum = runner["s_active_sum"]
        s_steps_sum = runner["s_steps_sum"]

        s_valid.fill_(True)
        full_batches = n // bs
        for step_idx in range(full_batches):
            off = step_idx * bs
            s_idx.copy_(order_t[off : off + bs])
            graph.replay()
            if log_every and log_fn is not None and (step_idx + 1) % log_every == 0:
                torch.cuda.synchronize(self.device)
                steps_now = int(s_steps_sum.item())
                if steps_now:
                    log_fn(
                        rows_seen=off + bs,
                        total_rows=n,
                        optimizer_steps=steps_now,
                        loss=float(s_loss_sum.item()) / steps_now,
                        seconds=time.monotonic() - start,
                    )

        rem = n - full_batches * bs
        if rem > 0:
            off = full_batches * bs
            pad_len = bs - rem
            s_idx[:rem].copy_(order_t[off:])
            s_idx[rem:].copy_(order_t[torch.arange(pad_len, device=self.device) % n])
            s_valid[:rem].fill_(True)
            s_valid[rem:].fill_(False)
            graph.replay()
            if log_every and log_fn is not None and (full_batches + 1) % log_every == 0:
                torch.cuda.synchronize(self.device)
                steps_now = int(s_steps_sum.item())
                if steps_now:
                    log_fn(
                        rows_seen=n,
                        total_rows=n,
                        optimizer_steps=steps_now,
                        loss=float(s_loss_sum.item()) / steps_now,
                        seconds=time.monotonic() - start,
                    )

        torch.cuda.synchronize(self.device)
        steps = int(s_steps_sum.item())
        active_rows = int(s_active_sum.item())
        correct = int(s_correct_sum.item())
        loss_sum = float(s_loss_sum.item())
        if not active_rows or not steps:
            raise ValueError("no trainable rows in supervised batch plan")
        return dict(
            rows=n,
            trainable_rows=active_rows,
            optimizer_steps=steps,
            loss=loss_sum / steps,
            accuracy=correct / active_rows,
            seconds=time.monotonic() - start,
        )


class FastPPORunner:
    """CUDA-Graphed rollout sampler + GPU-slab PPO updater for ``train_legend_ppo.py``."""

    def __init__(
        self,
        ppo_policy: nn.Module,
        optimizer: torch.optim.Optimizer,
        rollout_slots: int,
        minibatch: int,
        device: str | torch.device,
        *,
        clip: float = 0.2,
        battle_entropy: float = 0.01,
        outside_entropy: float = 0.05,
        lr_tensor: torch.Tensor | None = None,
        base_lr: float | None = None,
        warmup_updates: int = 0,
    ) -> None:
        _configure_cuda_math()
        self.device = torch.device(device)
        self.ppo_policy = ppo_policy
        self.backbone = unwrap_entity_v2(ppo_policy)
        if self.backbone is None:
            raise TypeError("FastPPORunner requires an EntityV2-backed PPOPolicy")
        self.dual_critic = bool(getattr(ppo_policy, "dual_critic", False))
        self.critic = getattr(ppo_policy, "critic", None)
        self.battle_critic = getattr(ppo_policy, "battle_critic", None)
        self.outside_critic = getattr(ppo_policy, "outside_critic", None)
        if self.dual_critic:
            if self.battle_critic is None or self.outside_critic is None:
                raise TypeError("Dual-critic PPOPolicy must define battle_critic and outside_critic")
        elif self.critic is None:
            raise TypeError("Single-critic PPOPolicy must define critic")
        self.optimizer = optimizer
        if lr_tensor is None and optimizer.param_groups:
            group_lr = optimizer.param_groups[0].get("lr")
            if torch.is_tensor(group_lr):
                lr_tensor = group_lr
        self.lr_tensor = lr_tensor
        if base_lr is None:
            if self.lr_tensor is not None:
                base_lr = float(self.lr_tensor.item())
            elif optimizer.param_groups:
                base_lr = float(optimizer.param_groups[0]["lr"])
            else:
                base_lr = 3e-4
        self.base_lr = float(base_lr)
        self.warmup_updates = int(warmup_updates)
        self.total_updates = 0
        self.current_lr = self.base_lr
        self.rollout_slots = int(rollout_slots)
        self.preview_dim = int(getattr(self.backbone.config, "preview_dim", 0))
        self.minibatch = int(minibatch)
        self.clip = float(clip)
        self.battle_entropy = float(battle_entropy)
        self.outside_entropy = float(outside_entropy)
        self.amp_dtype = _amp_dtype()
        self._stream = torch.cuda.Stream(device=self.device)
        self._params = [p for p in self.ppo_policy.parameters() if p.requires_grad]

        # Pinned host staging for rollout H2D/D2H.
        self._h_obs = torch.zeros((self.rollout_slots, OBS_FIELDS), dtype=torch.int16, pin_memory=True)
        self._h_legal = torch.zeros((self.rollout_slots, ACTION_COUNT), dtype=torch.bool, pin_memory=True)
        self._h_legal[:, 0] = True
        self._h_obs_np = self._h_obs.numpy()
        self._h_legal_np = self._h_legal.numpy()
        if self.preview_dim > 0:
            self._h_prev = torch.zeros(
                (self.rollout_slots, ACTION_COUNT, self.preview_dim), dtype=torch.int16, pin_memory=True
            )
            self._h_prev_np = self._h_prev.numpy()
        else:
            self._h_prev = None
            self._h_prev_np = None
        self._last_preview_gpu: torch.Tensor | None = None

        self._rollout_graph: dict[str, Any] | None = None
        self._mid_slots = 256 if self.rollout_slots >= 1024 else 0
        self._mid_graph: dict[str, Any] | None = None
        self._tail_slots = 32 if self.rollout_slots >= 128 else 0
        self._tail_graph: dict[str, Any] | None = None
        self._ppo_fwd_cache: dict[tuple[int, int], Any] = {}
        # Pre-allocate persistent GPU rollout slabs (grown dynamically if needed).
        self._rollout_buf_prev: torch.Tensor | None = None
        self._slab_cap = 0
        self._slab_obs: torch.Tensor | None = None
        self._slab_legal: torch.Tensor | None = None
        self._slab_prev: torch.Tensor | None = None
        self._slab_act: torch.Tensor | None = None
        self._slab_lp: torch.Tensor | None = None
        self._slab_adv: torch.Tensor | None = None
        self._slab_ret: torch.Tensor | None = None
        self._update_graph_cache: dict[tuple[int, int, int], dict[str, Any]] = {}

    def _eval_critic(self, obs: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        h = hidden.float()
        if self.dual_critic:
            b_val = self.battle_critic(h)
            o_val = self.outside_critic(h)
            return torch.where((obs[:, 0] == PHASE_BATTLE).unsqueeze(-1), b_val, o_val).squeeze(-1)
        return self.critic(h).squeeze(-1)

    def _scheduled_lr(self, step: int) -> float:
        if self.warmup_updates <= 0 or step >= self.warmup_updates:
            return self.base_lr
        return self.base_lr * (0.1 + 0.9 * (float(step) / float(self.warmup_updates)))

    def _set_lr(self, base_lr: float) -> None:
        set_optimizer_lr(self.optimizer, base_lr)
        self.current_lr = base_lr

    def _apply_step_lr(self) -> None:
        if self.warmup_updates > 0 and self.total_updates <= self.warmup_updates:
            self._set_lr(self._scheduled_lr(self.total_updates))

    def _build_rollout_graph(self, bs: int | None = None) -> dict[str, Any]:
        bs = self.rollout_slots if bs is None else int(bs)
        cap_b, cap_c = _pack_capacities(bs, battle_per_row=72, camp_per_row=12)
        s_obs = torch.zeros((bs, OBS_FIELDS), dtype=torch.int16, device=self.device)
        s_legal = torch.zeros((bs, ACTION_COUNT), dtype=torch.bool, device=self.device)
        s_legal[:, 0] = True
        s_prev = (
            torch.zeros((bs, ACTION_COUNT, self.preview_dim), dtype=torch.int16, device=self.device)
            if self.preview_dim > 0
            else None
        )
        bb = self.backbone
        dual_critic = self.dual_critic
        critic = self.critic
        battle_critic = self.battle_critic
        outside_critic = self.outside_critic
        amp_dtype = self.amp_dtype
        use_amp = amp_dtype != torch.float32

        if s_prev is not None:
            @torch.compile(mode="default")
            def sample_fn(
                obs: torch.Tensor, legal: torch.Tensor, prev: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits, _, _, _, hidden, counters, _ = bb.forward_packed(
                            obs,
                            legal,
                            cap_b=cap_b,
                            cap_c=cap_c,
                            packed_bits=False,
                            canonical_board=True,
                            preview_dense=prev,
                        )
                else:
                    logits, _, _, _, hidden, counters, _ = bb.forward_packed(
                        obs,
                        legal,
                        cap_b=cap_b,
                        cap_c=cap_c,
                        packed_bits=False,
                        canonical_board=True,
                        preview_dense=prev,
                    )
                h = hidden.float()
                if dual_critic:
                    b_val = battle_critic(h)
                    o_val = outside_critic(h)
                    values = torch.where((obs[:, 0] == PHASE_BATTLE).unsqueeze(-1), b_val, o_val).squeeze(-1)
                else:
                    values = critic(h).squeeze(-1)
                has_finite = torch.isfinite(logits).any(dim=-1, keepdim=True)
                safe_logits = torch.where(has_finite, logits, torch.zeros_like(logits))
                log_probs = F.log_softmax(safe_logits, dim=-1)
                probs = log_probs.exp()
                actions = torch.multinomial(probs, 1).squeeze(1)
                lp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
                overflow = ((counters[0] > cap_b) | (counters[1] > cap_c)).to(torch.int32).unsqueeze(0)
                return actions.to(torch.int32), lp.float(), values.float(), overflow
        else:
            @torch.compile(mode="default")
            def sample_fn(obs: torch.Tensor, legal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits, _, _, _, hidden, counters, _ = bb.forward_packed(
                            obs, legal, cap_b=cap_b, cap_c=cap_c, packed_bits=False, canonical_board=True
                        )
                else:
                    logits, _, _, _, hidden, counters, _ = bb.forward_packed(
                        obs, legal, cap_b=cap_b, cap_c=cap_c, packed_bits=False, canonical_board=True
                    )
                h = hidden.float()
                if dual_critic:
                    b_val = battle_critic(h)
                    o_val = outside_critic(h)
                    values = torch.where((obs[:, 0] == PHASE_BATTLE).unsqueeze(-1), b_val, o_val).squeeze(-1)
                else:
                    values = critic(h).squeeze(-1)
                has_finite = torch.isfinite(logits).any(dim=-1, keepdim=True)
                safe_logits = torch.where(has_finite, logits, torch.zeros_like(logits))
                log_probs = F.log_softmax(safe_logits, dim=-1)
                probs = log_probs.exp()
                actions = torch.multinomial(probs, 1).squeeze(1)
                lp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
                overflow = ((counters[0] > cap_b) | (counters[1] > cap_c)).to(torch.int32).unsqueeze(0)
                return actions.to(torch.int32), lp.float(), values.float(), overflow

        self.ppo_policy.eval()
        with torch.no_grad():
            self._stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._stream):
                for _ in range(3):
                    _ = sample_fn(s_obs, s_legal, s_prev) if s_prev is not None else sample_fn(s_obs, s_legal)
            torch.cuda.current_stream(self.device).wait_stream(self._stream)
            torch.cuda.synchronize(self.device)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self._stream):
                s_act, s_lp, s_val, s_ovf = (
                    sample_fn(s_obs, s_legal, s_prev) if s_prev is not None else sample_fn(s_obs, s_legal)
                )
            torch.cuda.synchronize(self.device)

        h_act = torch.empty((bs,), dtype=torch.int32, pin_memory=True)
        h_lp = torch.empty((bs,), dtype=torch.float32, pin_memory=True)
        h_val = torch.empty((bs,), dtype=torch.float32, pin_memory=True)
        h_ovf = torch.empty((1,), dtype=torch.int32, pin_memory=True)
        return dict(
            cap_b=cap_b,
            cap_c=cap_c,
            s_obs=s_obs,
            s_legal=s_legal,
            s_prev=s_prev,
            s_act=s_act,
            s_lp=s_lp,
            s_val=s_val,
            s_ovf=s_ovf,
            h_act=h_act,
            h_lp=h_lp,
            h_val=h_val,
            h_ovf=h_ovf,
            graph=graph,
        )

    def sample_all(
        self,
        obs_np: np.ndarray,
        legal_np: np.ndarray,
        active_np: np.ndarray,
        active_slots: np.ndarray | None = None,
        preview_np: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, bool]:
        """Run rollout sampling in one CUDA Graph replay (with a fast small-batch tail bucket).

        Returns ``(actions_np, lp_np, values_np, obs_gpu, legal_gpu, compacted)``.
        When ``compacted`` is True, ``obs_gpu``/``legal_gpu`` are ``[n_act, ...]`` matching
        ``active_slots``; otherwise they are ``[rollout_slots, ...]``.
        When ``self.preview_dim > 0``, ``self._last_preview_gpu`` holds the matching GPU preview view.
        """
        if active_slots is None:
            active_slots = np.flatnonzero(active_np)
        n_act = len(active_slots)
        self.ppo_policy.eval()

        if self._tail_slots and n_act <= self._tail_slots:
            if self._tail_graph is None:
                self._tail_graph = self._build_rollout_graph(self._tail_slots)
            return self._run_compacted_bucket(
                self._tail_graph, self._tail_slots, obs_np, legal_np, active_slots, preview_np=preview_np
            )

        if self._mid_slots and n_act <= self._mid_slots:
            if self._mid_graph is None:
                self._mid_graph = self._build_rollout_graph(self._mid_slots)
            return self._run_compacted_bucket(
                self._mid_graph, self._mid_slots, obs_np, legal_np, active_slots, preview_np=preview_np
            )

        if self._rollout_graph is None:
            self._rollout_graph = self._build_rollout_graph(self.rollout_slots)
        g = self._rollout_graph

        self._h_obs_np[:] = obs_np
        self._h_legal_np[:] = legal_np
        if n_act < self.rollout_slots:
            inactive = ~active_np
            self._h_legal_np[inactive] = False
            self._h_legal_np[inactive, 0] = True
        if self.preview_dim > 0:
            if preview_np is not None:
                self._h_prev_np[:] = preview_np
            else:
                self._h_prev_np[:] = 0

        g["s_obs"].copy_(self._h_obs, non_blocking=True)
        g["s_legal"].copy_(self._h_legal, non_blocking=True)
        if g["s_prev"] is not None:
            g["s_prev"].copy_(self._h_prev, non_blocking=True)
        g["graph"].replay()
        g["h_act"].copy_(g["s_act"], non_blocking=True)
        g["h_lp"].copy_(g["s_lp"], non_blocking=True)
        g["h_val"].copy_(g["s_val"], non_blocking=True)
        g["h_ovf"].copy_(g["s_ovf"], non_blocking=False)

        self._last_preview_gpu = g["s_prev"]
        if int(g["h_ovf"][0].item()):
            act_a, lp_a, val_a = self._sample_dense_fallback(g["s_obs"], g["s_legal"], g["s_prev"])
            return act_a, lp_a, val_a, g["s_obs"], g["s_legal"], False

        return (
            g["h_act"].numpy().copy(),
            g["h_lp"].numpy().copy(),
            g["h_val"].numpy().copy(),
            g["s_obs"],
            g["s_legal"],
            False,
        )

    def _run_compacted_bucket(
        self,
        g: dict[str, Any],
        bs: int,
        obs_np: np.ndarray,
        legal_np: np.ndarray,
        active_slots: np.ndarray,
        preview_np: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, bool]:
        n_act = len(active_slots)
        self._h_obs_np[:n_act] = obs_np[active_slots]
        self._h_legal_np[:n_act] = legal_np[active_slots]
        if n_act < bs:
            self._h_obs_np[n_act:bs] = self._h_obs_np[0]
            self._h_legal_np[n_act:bs] = False
            self._h_legal_np[n_act:bs, 0] = True
        if self.preview_dim > 0:
            if preview_np is not None:
                self._h_prev_np[:n_act] = preview_np[active_slots]
            else:
                self._h_prev_np[:n_act] = 0
            if n_act < bs:
                self._h_prev_np[n_act:bs] = 0
        g["s_obs"].copy_(self._h_obs[:bs], non_blocking=True)
        g["s_legal"].copy_(self._h_legal[:bs], non_blocking=True)
        if g["s_prev"] is not None:
            g["s_prev"].copy_(self._h_prev[:bs], non_blocking=True)
        g["graph"].replay()
        g["h_act"].copy_(g["s_act"], non_blocking=True)
        g["h_lp"].copy_(g["s_lp"], non_blocking=True)
        g["h_val"].copy_(g["s_val"], non_blocking=True)
        g["h_ovf"].copy_(g["s_ovf"], non_blocking=False)
        self._last_preview_gpu = None if g["s_prev"] is None else g["s_prev"][:n_act]
        if int(g["h_ovf"][0].item()):
            act_s, lp_s, val_s = self._sample_dense_fallback(
                g["s_obs"][:n_act], g["s_legal"][:n_act], self._last_preview_gpu
            )
        else:
            act_s = g["h_act"].numpy()[:n_act]
            lp_s = g["h_lp"].numpy()[:n_act]
            val_s = g["h_val"].numpy()[:n_act]
        actions_out = np.full(self.rollout_slots, -1, dtype=np.int32)
        lps_out = np.zeros(self.rollout_slots, dtype=np.float32)
        vals_out = np.zeros(self.rollout_slots, dtype=np.float32)
        actions_out[active_slots] = act_s
        lps_out[active_slots] = lp_s
        vals_out[active_slots] = val_s
        return actions_out, lps_out, vals_out, g["s_obs"][:n_act], g["s_legal"][:n_act], True

    def _sample_dense_fallback(
        self,
        obs_t: torch.Tensor,
        legal_t: torch.Tensor,
        prev_t: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with torch.no_grad():
            use_amp = self.amp_dtype != torch.float32
            if use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    logits, _, _, _, hidden = self.backbone.forward_compact(
                        obs_t, legal_t, sparse=False, canonical_board=True, preview_dense=prev_t
                    )
            else:
                logits, _, _, _, hidden = self.backbone.forward_compact(
                    obs_t, legal_t, sparse=False, canonical_board=True, preview_dense=prev_t
                )
            values = self._eval_critic(obs_t, hidden)
            log_probs = F.log_softmax(logits, dim=-1)
            actions = torch.multinomial(log_probs.exp(), 1).squeeze(1)
            lp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
            return (
                actions.to(torch.int32).cpu().numpy(),
                lp.float().cpu().numpy(),
                values.float().cpu().numpy(),
            )

    def value_batch(self, obs_np: np.ndarray, legal_np: np.ndarray) -> np.ndarray:
        """Evaluate scalar critic values for a small batch of truncated successor states."""
        n = obs_np.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float32)
        obs_t = torch.as_tensor(obs_np, dtype=torch.int16, device=self.device)
        legal_t = torch.as_tensor(legal_np, dtype=torch.bool, device=self.device)
        self.ppo_policy.eval()
        with torch.no_grad():
            use_amp = self.amp_dtype != torch.float32
            if use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    _, _, _, _, hidden = self.backbone.forward_compact(
                        obs_t, legal_t, sparse=False, canonical_board=True
                    )
            else:
                _, _, _, _, hidden = self.backbone.forward_compact(
                    obs_t, legal_t, sparse=False, canonical_board=True
                )
            values = self._eval_critic(obs_t, hidden)
        return values.float().cpu().numpy()

    def ensure_rollout_buf(self, needed: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pre-allocated GPU rollout staging buffers of at least ``needed`` rows."""
        buf_obs = getattr(self, "_rollout_buf_obs", None)
        buf_legal = getattr(self, "_rollout_buf_legal", None)
        if buf_obs is not None and buf_obs.shape[0] >= needed:
            return buf_obs, buf_legal
        cur = 0 if buf_obs is None else buf_obs.shape[0]
        new_cap = max(needed, int(cur * 1.5), 65536)
        new_cap = ((new_cap + 16383) // 16384) * 16384
        new_obs = torch.empty((new_cap, OBS_FIELDS), dtype=torch.int16, device=self.device)
        new_legal = torch.empty((new_cap, ACTION_COUNT), dtype=torch.bool, device=self.device)
        if buf_obs is not None and cur > 0:
            new_obs[:cur].copy_(buf_obs)
            new_legal[:cur].copy_(buf_legal)
        self._rollout_buf_obs = new_obs
        self._rollout_buf_legal = new_legal
        if self.preview_dim > 0:
            buf_prev = self._rollout_buf_prev
            new_prev = torch.empty(
                (new_cap, ACTION_COUNT, self.preview_dim), dtype=torch.int16, device=self.device
            )
            if buf_prev is not None and cur > 0:
                new_prev[:cur].copy_(buf_prev)
            self._rollout_buf_prev = new_prev
        return new_obs, new_legal

    def ensure_slabs(self, total_rows: int) -> None:
        if total_rows <= self._slab_cap:
            return
        # Round up generously so CUDA Graphs rarely need re-capture.
        new_cap = max(total_rows, int(self._slab_cap * 1.5), 65536)
        new_cap = ((new_cap + 16383) // 16384) * 16384
        self._slab_cap = new_cap
        self._slab_obs = torch.empty((new_cap, OBS_FIELDS), dtype=torch.int16, device=self.device)
        self._slab_legal = torch.empty((new_cap, ACTION_COUNT), dtype=torch.bool, device=self.device)
        if self.preview_dim > 0:
            self._slab_prev = torch.empty(
                (new_cap, ACTION_COUNT, self.preview_dim), dtype=torch.int16, device=self.device
            )
        self._slab_act = torch.empty((new_cap,), dtype=torch.int64, device=self.device)
        self._slab_lp = torch.empty((new_cap,), dtype=torch.float32, device=self.device)
        self._slab_adv = torch.empty((new_cap,), dtype=torch.float32, device=self.device)
        self._slab_ret = torch.empty((new_cap,), dtype=torch.float32, device=self.device)
        # Re-capture update graphs bound to new slab addresses.
        self._update_graph_cache.clear()

    def _get_update_graph(self, cap_b: int, cap_c: int) -> dict[str, Any]:
        key = (self._slab_cap, cap_b, cap_c)
        cached = self._update_graph_cache.get(key)
        if cached is not None:
            return cached

        bs = self.minibatch
        bb = self.backbone
        dual_critic = self.dual_critic
        critic = self.critic
        battle_critic = self.battle_critic
        outside_critic = self.outside_critic
        opt = self.optimizer
        params = self._params
        clip = self.clip
        b_ent = self.battle_entropy
        o_ent = self.outside_entropy
        amp_dtype = self.amp_dtype
        use_amp = amp_dtype != torch.float32
        use_prev = self.preview_dim > 0

        fwd_key = (cap_b, cap_c)
        fwd_fn = self._ppo_fwd_cache.get(fwd_key)
        if fwd_fn is None:
            if use_prev:
                @torch.compile(mode="default")
                def _ppo_step_loss(
                    obs: torch.Tensor,
                    legal: torch.Tensor,
                    prev: torch.Tensor,
                    action: torch.Tensor,
                    behavior_lp: torch.Tensor,
                    advantage: torch.Tensor,
                    target: torch.Tensor,
                    weight: torch.Tensor,
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            logits, _, _, _, hidden, _, _ = bb.forward_packed(
                                obs,
                                legal,
                                cap_b=cap_b,
                                cap_c=cap_c,
                                packed_bits=False,
                                canonical_board=True,
                                preview_dense=prev,
                            )
                    else:
                        logits, _, _, _, hidden, _, _ = bb.forward_packed(
                            obs,
                            legal,
                            cap_b=cap_b,
                            cap_c=cap_c,
                            packed_bits=False,
                            canonical_board=True,
                            preview_dense=prev,
                        )
                    h = hidden.float()
                    if dual_critic:
                        b_val = battle_critic(h)
                        o_val = outside_critic(h)
                        value = torch.where((obs[:, 0] == PHASE_BATTLE).unsqueeze(-1), b_val, o_val).squeeze(-1)
                    else:
                        value = critic(h).squeeze(-1)
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()
                    safe_lp = torch.where(probs > 0, log_probs, torch.zeros_like(log_probs))
                    entropy = -(probs * safe_lp).sum(dim=-1)
                    new_lp = log_probs.gather(1, action.unsqueeze(1)).squeeze(1)
                    log_ratio = new_lp - behavior_lp
                    ratio = log_ratio.exp()
                    surr1 = ratio * advantage
                    surr2 = ratio.clamp(1.0 - clip, 1.0 + clip) * advantage
                    w_sum = weight.sum().clamp(min=1.0)
                    policy_loss = -(torch.minimum(surr1, surr2) * weight).sum() / w_sum
                    value_loss = (((value - target) ** 2) * weight).sum() / w_sum
                    ent_w = torch.where(obs[:, 0] == PHASE_BATTLE, b_ent, o_ent)
                    ent_term = (ent_w * entropy * weight).sum() / w_sum
                    loss = policy_loss + 0.5 * value_loss - ent_term
                    with torch.no_grad():
                        ent_mean = (entropy * weight).sum() / w_sum
                        kl = ((torch.expm1(log_ratio) - log_ratio) * weight).sum() / w_sum
                    return loss, policy_loss.detach(), value_loss.detach(), ent_mean, kl
            else:
                @torch.compile(mode="default")
                def _ppo_step_loss(
                    obs: torch.Tensor,
                    legal: torch.Tensor,
                    action: torch.Tensor,
                    behavior_lp: torch.Tensor,
                    advantage: torch.Tensor,
                    target: torch.Tensor,
                    weight: torch.Tensor,
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            logits, _, _, _, hidden, _, _ = bb.forward_packed(
                                obs,
                                legal,
                                cap_b=cap_b,
                                cap_c=cap_c,
                                packed_bits=False,
                                canonical_board=True,
                            )
                    else:
                        logits, _, _, _, hidden, _, _ = bb.forward_packed(
                            obs,
                            legal,
                            cap_b=cap_b,
                            cap_c=cap_c,
                            packed_bits=False,
                            canonical_board=True,
                        )
                    h = hidden.float()
                    if dual_critic:
                        b_val = battle_critic(h)
                        o_val = outside_critic(h)
                        value = torch.where((obs[:, 0] == PHASE_BATTLE).unsqueeze(-1), b_val, o_val).squeeze(-1)
                    else:
                        value = critic(h).squeeze(-1)
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()
                    safe_lp = torch.where(probs > 0, log_probs, torch.zeros_like(log_probs))
                    entropy = -(probs * safe_lp).sum(dim=-1)
                    new_lp = log_probs.gather(1, action.unsqueeze(1)).squeeze(1)
                    log_ratio = new_lp - behavior_lp
                    ratio = log_ratio.exp()
                    surr1 = ratio * advantage
                    surr2 = ratio.clamp(1.0 - clip, 1.0 + clip) * advantage
                    w_sum = weight.sum().clamp(min=1.0)
                    policy_loss = -(torch.minimum(surr1, surr2) * weight).sum() / w_sum
                    value_loss = (((value - target) ** 2) * weight).sum() / w_sum
                    ent_w = torch.where(obs[:, 0] == PHASE_BATTLE, b_ent, o_ent)
                    ent_term = (ent_w * entropy * weight).sum() / w_sum
                    loss = policy_loss + 0.5 * value_loss - ent_term
                    with torch.no_grad():
                        ent_mean = (entropy * weight).sum() / w_sum
                        kl = ((torch.expm1(log_ratio) - log_ratio) * weight).sum() / w_sum
                    return loss, policy_loss.detach(), value_loss.detach(), ent_mean, kl

            fwd_fn = _ppo_step_loss
            self._ppo_fwd_cache[fwd_key] = fwd_fn

        s_idx = torch.zeros((bs,), dtype=torch.int64, device=self.device)
        s_weight = torch.ones((bs,), dtype=torch.float32, device=self.device)
        s_accum = torch.zeros((4,), dtype=torch.float64, device=self.device)

        # Save weights/optimizer around warmup+capture so math is untouched.
        saved_state = {k: v.detach().clone() for k, v in self.ppo_policy.state_dict().items()}
        saved_opt_state = {
            p: {
                sk: (sv.detach().clone() if torch.is_tensor(sv) else copy.deepcopy(sv))
                for sk, sv in st.items()
            }
            for p, st in opt.state.items()
        }

        def _call_fwd():
            if use_prev:
                return fwd_fn(
                    self._slab_obs.index_select(0, s_idx),
                    self._slab_legal.index_select(0, s_idx),
                    self._slab_prev.index_select(0, s_idx),
                    self._slab_act.index_select(0, s_idx),
                    self._slab_lp.index_select(0, s_idx),
                    self._slab_adv.index_select(0, s_idx),
                    self._slab_ret.index_select(0, s_idx),
                    s_weight,
                )
            return fwd_fn(
                self._slab_obs.index_select(0, s_idx),
                self._slab_legal.index_select(0, s_idx),
                self._slab_act.index_select(0, s_idx),
                self._slab_lp.index_select(0, s_idx),
                self._slab_adv.index_select(0, s_idx),
                self._slab_ret.index_select(0, s_idx),
                s_weight,
            )

        # Keep dropout disabled (matches train_legend_ppo.py model.eval() during update).
        self.ppo_policy.eval()
        self._stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._stream):
            for _ in range(3):
                opt.zero_grad(set_to_none=False)
                loss, pl, vl, em, kl = _call_fwd()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                del loss, pl, vl, em, kl
        torch.cuda.current_stream(self.device).wait_stream(self._stream)
        torch.cuda.synchronize(self.device)

        grads = [p.grad for p in params if p.grad is not None]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self._stream):
            torch._foreach_zero_(grads)
            loss, pl, vl, em, kl = _call_fwd()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            s_accum[0].add_(pl.to(torch.float64))
            s_accum[1].add_(vl.to(torch.float64))
            s_accum[2].add_(em.to(torch.float64))
            s_accum[3].add_(kl.to(torch.float64))
        torch.cuda.synchronize(self.device)

        # Restore weights and optimizer state in-place so captured CUDA Graph
        # addresses (including lr_tensor and Adam state tensors) stay intact.
        with torch.no_grad():
            for k, p in self.ppo_policy.state_dict().items():
                p.copy_(saved_state[k])
            for p, st in opt.state.items():
                prev = saved_opt_state.get(p)
                for sk, sv in st.items():
                    if torch.is_tensor(sv):
                        if prev is not None and sk in prev:
                            sv.copy_(prev[sk])
                        else:
                            sv.zero_()
                    elif prev is not None and sk in prev:
                        st[sk] = copy.deepcopy(prev[sk])
        s_accum.zero_()

        entry = dict(graph=graph, s_idx=s_idx, s_weight=s_weight, s_accum=s_accum)
        self._update_graph_cache[key] = entry
        return entry

    def run_ppo_update(
        self,
        n_valid: int,
        rng: np.random.Generator,
        *,
        epochs: int = 2,
        kl_limit: float = 0.03,
    ) -> tuple[np.ndarray, int, int]:
        """Run up to ``epochs`` of CUDA-Graphed PPO updates on ``self._slab_*[:n_valid]``."""
        bs = self.minibatch
        legal_v = self._slab_legal[:n_valid]
        is_b = self.backbone._is_battle_action
        row_b = (legal_v & is_b).sum(dim=1, dtype=torch.int32)
        row_c = (legal_v & (~is_b)).sum(dim=1, dtype=torch.int32)

        self.ppo_policy.eval()
        updates = 0
        averages = np.zeros(4, dtype=np.float64)
        pad = (-n_valid) % bs
        n_batches = (n_valid + pad) // bs
        for epoch in range(epochs):
            perm_np = rng.permutation(n_valid)
            perm_t = torch.as_tensor(perm_np, dtype=torch.int64, device=self.device)
            if pad:
                perm_padded = torch.cat((perm_t, perm_t[torch.arange(pad, device=self.device) % n_valid]), dim=0)
            else:
                perm_padded = perm_t
            max_b = int(row_b[perm_padded].view(n_batches, bs).sum(dim=1).max().item())
            max_c = int(row_c[perm_padded].view(n_batches, bs).sum(dim=1).max().item())
            cap_b = _coarse_cap(max_b, max(4096, bs * 16))
            cap_c = _coarse_cap(max_c, max(512, bs * 2))

            entry = self._get_update_graph(cap_b, cap_c)
            graph = entry["graph"]
            s_idx = entry["s_idx"]
            s_weight = entry["s_weight"]
            s_accum = entry["s_accum"]

            s_accum.zero_()
            s_weight.fill_(1.0)
            full_batches = n_valid // bs
            for step_idx in range(full_batches):
                off = step_idx * bs
                s_idx.copy_(perm_t[off : off + bs])
                self._apply_step_lr()
                graph.replay()
                self.total_updates += 1
            minibatches = full_batches
            rem = n_valid - full_batches * bs
            if rem > 0:
                off = full_batches * bs
                pad_len = bs - rem
                s_idx[:rem].copy_(perm_t[off:])
                s_idx[rem:].copy_(perm_t[torch.arange(pad_len, device=self.device) % n_valid])
                s_weight[:rem].fill_(1.0)
                s_weight[rem:].fill_(0.0)
                self._apply_step_lr()
                graph.replay()
                self.total_updates += 1
                minibatches += 1
            updates += minibatches
            torch.cuda.synchronize(self.device)
            averages = s_accum.cpu().numpy() / minibatches
            if not np.isfinite(averages).all():
                raise RuntimeError(f"nonfinite PPO update metrics: {averages.tolist()}")
            if averages[-1] > kl_limit:
                break
        return averages, epoch + 1, updates
