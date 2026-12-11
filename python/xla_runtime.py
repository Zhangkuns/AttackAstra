"""Optional single-device PyTorch/XLA runtime for EntityV2."""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch
from torch import nn


def is_xla_device(device: str | torch.device) -> bool:
    return str(device).split(':', 1)[0] in {'tpu', 'xla'}


def resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device) or not is_xla_device(device):
        return torch.device(device)
    try:
        import torch_xla
    except ImportError as exc:
        raise RuntimeError('Install the torch-xla build matching PyTorch before requesting a TPU') from exc
    if device == 'tpu':
        from torch_xla import runtime

        if runtime.device_type() != 'TPU':
            raise RuntimeError('--device tpu requires a TPU XLA runtime (PJRT_DEVICE=TPU)')
    if device.startswith('xla:'):
        index = int(device.split(':', 1)[1])
        from torch_xla.core import xla_model as xm

        return xm.xla_device(index)
    if hasattr(torch_xla, 'device'):
        return torch_xla.device()
    from torch_xla.core import xla_model as xm

    return xm.xla_device()


def xla_sync() -> None:
    import torch_xla

    if hasattr(torch_xla, 'sync'):
        torch_xla.sync()
    else:
        from torch_xla.core import xla_model as xm

        xm.mark_step()


def xla_optimizer_step(optimizer: torch.optim.Optimizer) -> None:
    from torch_xla.core import xla_model as xm

    xm.optimizer_step(optimizer, barrier=True)


def xla_autocast(enabled: bool):
    return torch.amp.autocast('xla', dtype=torch.bfloat16) if enabled else nullcontext()


class XLAEvalRunner:
    """Pad host inference inputs to a fixed batch for XLA graph reuse."""

    def __init__(self, model: nn.Module, max_batch: int, device: str | torch.device, *,
                 value_heads: tuple[nn.Module, nn.Module] | None = None, bf16: bool = True):
        from fast_entity_v2 import unwrap_entity_v2

        self.backbone = unwrap_entity_v2(model)
        if self.backbone is None or max_batch < 1:
            raise ValueError('XLAEvalRunner requires EntityV2 and a positive batch size')
        self.max_batch = max_batch
        self.device = resolve_device(device)
        self.value_heads = value_heads
        self.bf16 = bf16 and self.device.type == 'xla'
        self.preview_dim = self.backbone.config.preview_dim

    def warmup(self) -> None:
        # The first real evaluation batch triggers XLA compilation.
        pass

    def greedy_actions(self, obs, legal, preview=None):
        if self.value_heads is not None:
            raise TypeError('Use policy_values when value heads are configured')
        return self._evaluate(obs, legal, preview)

    def policy_values(self, obs, legal, preview=None):
        if self.value_heads is None:
            raise TypeError('policy_values requires value heads')
        return self._evaluate(obs, legal, preview)

    @torch.no_grad()
    def _evaluate(self, obs, legal, preview):
        n = len(obs)
        if n == 0:
            if self.value_heads is None:
                return np.empty(0, dtype=np.int32)
            return np.empty((0, legal.shape[1]), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
        if n > self.max_batch:
            parts = []
            for start in range(0, n, self.max_batch):
                part = slice(start, start + self.max_batch)
                parts.append(self._evaluate(obs[part], legal[part], None if preview is None else preview[part]))
            if self.value_heads is None:
                return np.concatenate(parts)
            return tuple(np.concatenate(column) for column in zip(*parts))

        obs_pad = np.empty((self.max_batch, obs.shape[1]), dtype=np.int16)
        obs_pad[:n], obs_pad[n:] = obs, obs[0]
        legal_pad = np.zeros((self.max_batch, legal.shape[1]), dtype=np.bool_)
        legal_pad[:n], legal_pad[n:, 0] = legal, True
        preview_t = None
        if self.preview_dim > 0:
            preview_pad = np.zeros((*legal_pad.shape, self.preview_dim), dtype=np.int16)
            if preview is not None:
                preview_pad[:n] = preview
            preview_t = torch.as_tensor(preview_pad, device=self.device)
        obs_t = torch.as_tensor(obs_pad, device=self.device)
        legal_t = torch.as_tensor(legal_pad, device=self.device)
        with xla_autocast(self.bf16):
            scores, _, _, _, hidden = self.backbone.forward_compact(
                obs_t, legal_t, sparse=False, canonical_board=True, preview_dense=preview_t)
        # Fixed-shape reduction avoids a data-dependent gather on the device.
        bad = ((~scores.isfinite()) & legal_t).any().to(torch.float32).reshape(1)
        if self.value_heads is None:
            actions = scores.argmax(dim=1).to(torch.int32)
            output = torch.cat((actions, bad.to(torch.int32))).cpu().numpy()
            if output[-1]:
                raise RuntimeError('nonfinite XLA policy score for a legal action')
            return output[:n].copy()
        values = torch.cat([head(hidden.float()) for head in self.value_heads], dim=1).float()
        output = torch.cat((scores.float().flatten(), values.flatten(), bad)).cpu().numpy()
        score_size = self.max_batch * legal_pad.shape[1]
        values_np = output[score_size:-1].reshape(self.max_batch, 2)[:n]
        if output[-1] or not np.isfinite(values_np).all():
            raise RuntimeError('nonfinite XLA policy or value output')
        return output[:score_size].reshape(legal_pad.shape)[:n].copy(), values_np.copy()
