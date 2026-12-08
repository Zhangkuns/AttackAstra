"""Fused zero-transpose Triton FlashAttention-64 with shared per-head relative bias for EntityV2.

EntityV2 operates on exactly 64 tokens (1 global + 31 tiles + 3 heroes +
4 scrolls + 12 summons + 7 upgrades + 6 offers) with head_dim=32 (d_model=128,
heads=4) and a canonical 31-tile hex board whose relative-coordinate attention
bias has shape [H, 64, 64] (shared across the entire batch).

By reading Q, K, V directly from the packed [B, 64, 3 * H * D] projection
output and writing Out directly to [B, 64, H * D], this kernel eliminates all
QKV split/transpose/contiguous memory copies in both forward and backward passes
while keeping the 64x64 attention scores entirely inside SRAM/registers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _flash_attn_64_qkv_fwd_kernel(
    QKV_ptr,
    Bias_ptr,
    Mask_ptr,
    Out_ptr,
    Lse_ptr,
    scale,
    H: tl.constexpr,
    D: tl.constexpr,
    L: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H

    offs_m = tl.arange(0, L)
    offs_d = tl.arange(0, D)

    d_model: tl.constexpr = H * D
    qkv_row_stride: tl.constexpr = 3 * d_model
    base_qkv = b * L * qkv_row_stride + offs_m[:, None] * qkv_row_stride + offs_d[None, :]

    q = tl.load(QKV_ptr + base_qkv + h * D)
    k = tl.load(QKV_ptr + base_qkv + d_model + h * D)
    v = tl.load(QKV_ptr + base_qkv + 2 * d_model + h * D)

    bias = tl.load(Bias_ptr + h * L * L + offs_m[:, None] * L + offs_m[None, :]).to(tl.float32)
    mask = tl.load(Mask_ptr + b * L + offs_m)

    # S = Q @ K^T * scale + bias, masked on invalid keys.
    s = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32) * scale + bias
    s = tl.where(mask[None, :] != 0, s, float("-inf"))

    m = tl.max(s, axis=1)
    p = tl.exp(s - m[:, None])
    l = tl.sum(p, axis=1)
    p = p / l[:, None]

    out = tl.dot(p.to(q.dtype), v, input_precision="ieee").to(q.dtype)
    base_out = b * L * d_model + offs_m[:, None] * d_model + h * D + offs_d[None, :]
    tl.store(Out_ptr + base_out, out)
    tl.store(Lse_ptr + pid * L + offs_m, m + tl.log(l))


@triton.jit
def _flash_attn_64_qkv_bwd_kernel(
    QKV_ptr,
    Bias_ptr,
    Mask_ptr,
    Out_ptr,
    Lse_ptr,
    dOut_ptr,
    dQKV_ptr,
    dBias_part_ptr,
    scale,
    B,
    H: tl.constexpr,
    D: tl.constexpr,
    L: tl.constexpr,
    GROUP_B: tl.constexpr,
):
    # Each program handles GROUP_B consecutive batch rows for one head h,
    # accumulating dBias in registers with zero atomic contention.
    pid_g = tl.program_id(0)
    h = tl.program_id(1)

    offs_m = tl.arange(0, L)
    offs_d = tl.arange(0, D)

    d_model: tl.constexpr = H * D
    qkv_row_stride: tl.constexpr = 3 * d_model

    bias = tl.load(Bias_ptr + h * L * L + offs_m[:, None] * L + offs_m[None, :]).to(tl.float32)
    dbias_acc = tl.zeros((L, L), dtype=tl.float32)

    b_start = pid_g * GROUP_B
    for i in range(GROUP_B):
        b = b_start + i
        if b < B:
            bh = b * H + h
            base_qkv = b * L * qkv_row_stride + offs_m[:, None] * qkv_row_stride + offs_d[None, :]
            base_out = b * L * d_model + offs_m[:, None] * d_model + h * D + offs_d[None, :]

            q = tl.load(QKV_ptr + base_qkv + h * D)
            k = tl.load(QKV_ptr + base_qkv + d_model + h * D)
            v = tl.load(QKV_ptr + base_qkv + 2 * d_model + h * D)
            o = tl.load(Out_ptr + base_out)
            do = tl.load(dOut_ptr + base_out)
            lse = tl.load(Lse_ptr + bh * L + offs_m)
            mask = tl.load(Mask_ptr + b * L + offs_m)

            s = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32) * scale + bias
            s = tl.where(mask[None, :] != 0, s, float("-inf"))
            p = tl.exp(s - lse[:, None])
            p_low = p.to(q.dtype)

            dv = tl.dot(tl.trans(p_low), do, input_precision="ieee").to(q.dtype)
            dp = tl.dot(do, tl.trans(v), input_precision="ieee").to(tl.float32)
            delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)
            ds = p * (dp - delta[:, None])
            dbias_acc += ds

            ds_low = (ds * scale).to(q.dtype)
            dq = tl.dot(ds_low, k, input_precision="ieee").to(q.dtype)
            dk = tl.dot(tl.trans(ds_low), q, input_precision="ieee").to(q.dtype)

            tl.store(dQKV_ptr + base_qkv + h * D, dq)
            tl.store(dQKV_ptr + base_qkv + d_model + h * D, dk)
            tl.store(dQKV_ptr + base_qkv + 2 * d_model + h * D, dv)

    part_off = (pid_g * H + h) * L * L
    tl.store(dBias_part_ptr + part_off + offs_m[:, None] * L + offs_m[None, :], dbias_acc)


@torch.library.custom_op("entity_v2::flash_attn_64_qkv_fwd", mutates_args=())
def _flash_attn_64_qkv_fwd_op(
    qkv: torch.Tensor,
    bias: torch.Tensor,
    key_mask: torch.Tensor,
    heads: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    qkv_c = qkv.contiguous()
    bias_c = bias.contiguous()
    mask_c = key_mask.to(torch.uint8).contiguous()
    B, L, three_d = qkv_c.shape
    d_model = three_d // 3
    D = d_model // heads
    out = torch.empty((B, L, d_model), dtype=qkv_c.dtype, device=qkv_c.device)
    lse = torch.empty((B, heads, L), dtype=torch.float32, device=qkv_c.device)
    _flash_attn_64_qkv_fwd_kernel[(B * heads,)](
        qkv_c, bias_c, mask_c, out, lse, scale,
        H=heads, D=D, L=L, num_warps=4, num_stages=2,
    )
    return out, lse


@_flash_attn_64_qkv_fwd_op.register_fake
def _flash_attn_64_qkv_fwd_fake(qkv, bias, key_mask, heads, scale):
    B, L, three_d = qkv.shape
    d_model = three_d // 3
    return (
        torch.empty((B, L, d_model), dtype=qkv.dtype, device=qkv.device),
        torch.empty((B, heads, L), dtype=torch.float32, device=qkv.device),
    )


@torch.library.custom_op("entity_v2::flash_attn_64_qkv_bwd", mutates_args=())
def _flash_attn_64_qkv_bwd_op(
    qkv: torch.Tensor,
    bias: torch.Tensor,
    key_mask: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    heads: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    qkv_c = qkv.contiguous()
    bias_c = bias.contiguous()
    mask_c = key_mask.to(torch.uint8).contiguous()
    out_c = out.contiguous()
    lse_c = lse.contiguous()
    dout_c = dout.contiguous()
    B, L, three_d = qkv_c.shape
    d_model = three_d // 3
    D = d_model // heads
    dqkv = torch.empty_like(qkv_c)
    group_b = 8 if B >= 512 else (4 if B >= 128 else 1)
    num_groups = (B + group_b - 1) // group_b
    dbias_part = torch.empty((num_groups, heads, L, L), dtype=torch.float32, device=qkv_c.device)
    _flash_attn_64_qkv_bwd_kernel[(num_groups, heads)](
        qkv_c, bias_c, mask_c, out_c, lse_c, dout_c,
        dqkv, dbias_part,
        scale, B,
        H=heads, D=D, L=L, GROUP_B=group_b, num_warps=4, num_stages=2,
    )
    dbias = dbias_part.sum(dim=0).to(bias_c.dtype)
    return dqkv, dbias


@_flash_attn_64_qkv_bwd_op.register_fake
def _flash_attn_64_qkv_bwd_fake(qkv, bias, key_mask, out, lse, dout, heads, scale):
    return (
        torch.empty(qkv.shape, dtype=qkv.dtype, device=qkv.device),
        torch.empty(bias.shape, dtype=bias.dtype, device=bias.device),
    )


def _qkv_setup_context(ctx, inputs, output):
    qkv, bias, key_mask, heads, scale = inputs
    out, lse = output
    ctx.save_for_backward(qkv, bias, key_mask, out, lse)
    ctx.heads = heads
    ctx.scale = scale


def _qkv_backward(ctx, dout, _dlse):
    qkv, bias, key_mask, out, lse = ctx.saved_tensors
    dqkv, dbias = _flash_attn_64_qkv_bwd_op(
        qkv, bias, key_mask, out, lse, dout, ctx.heads, ctx.scale
    )
    return dqkv, dbias, None, None, None


_flash_attn_64_qkv_fwd_op.register_autograd(_qkv_backward, setup_context=_qkv_setup_context)


def flash_attn_64_qkv_relbias(
    qkv: torch.Tensor,
    bias: torch.Tensor,
    key_mask: torch.Tensor,
    heads: int,
    scale: float,
) -> torch.Tensor:
    """Compute fused attention for L=64 directly on packed [B, 64, 3*d_model] QKV."""
    out, _ = _flash_attn_64_qkv_fwd_op(qkv, bias, key_mask, int(heads), float(scale))
    return out


# ---------------------------------------------------------------------------
# Static-capacity flat-sparse legal action packer (100% CUDA-Graph safe)
# ---------------------------------------------------------------------------

@triton.jit
def _pack_legal_592_kernel(
    Legal_ptr,
    Counter_ptr,
    BRows_ptr,
    BActs_ptr,
    CRows_ptr,
    CActs_ptr,
    Choices_ptr,
    CAP_B: tl.constexpr,
    CAP_C: tl.constexpr,
    PACKED_BITS: tl.constexpr,
):
    b = tl.program_id(0)
    offs = tl.arange(0, 1024)
    in_bounds = offs < 592

    if PACKED_BITS:
        byte_val = tl.load(Legal_ptr + b * 74 + (offs >> 3), mask=in_bounds, other=0)
        is_legal = ((byte_val >> (offs & 7)) & 1) != 0
    else:
        is_legal = tl.load(Legal_ptr + b * 592 + offs, mask=in_bounds, other=0) != 0

    is_battle = is_legal & ((offs < 94) | (offs >= 216))
    is_camp = is_legal & (offs >= 94) & (offs < 216)

    b_i = is_battle.to(tl.int32)
    c_i = is_camp.to(tl.int32)
    nb = tl.sum(b_i, axis=0)
    nc = tl.sum(c_i, axis=0)
    tl.store(Choices_ptr + b, (nb + nc) > 1)

    if nb > 0:
        b_local = tl.cumsum(b_i, axis=0) - 1
        b_base = tl.atomic_add(Counter_ptr + 0, nb)
        b_dst = b_base + b_local
        b_store = is_battle & (b_dst < CAP_B)
        tl.store(BRows_ptr + b_dst, b, mask=b_store)
        tl.store(BActs_ptr + b_dst, offs, mask=b_store)

    if nc > 0:
        c_local = tl.cumsum(c_i, axis=0) - 1
        c_base = tl.atomic_add(Counter_ptr + 1, nc)
        c_dst = c_base + c_local
        c_store = is_camp & (c_dst < CAP_C)
        tl.store(CRows_ptr + c_dst, b, mask=c_store)
        tl.store(CActs_ptr + c_dst, offs, mask=c_store)


@torch.library.custom_op("entity_v2::pack_legal_592", mutates_args=())
def _pack_legal_592_op(
    legal: torch.Tensor,
    cap_b: int,
    cap_c: int,
    packed_bits: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    legal_c = legal.to(torch.uint8).contiguous()
    B = legal_c.shape[0]
    dev = legal_c.device
    counters = torch.zeros(2, dtype=torch.int32, device=dev)
    # Unused entries point to sink row B (which is sliced off after scatter, so zero gradient!).
    b_rows = torch.full((cap_b,), B, dtype=torch.int64, device=dev)
    b_acts = torch.zeros((cap_b,), dtype=torch.int64, device=dev)
    c_rows = torch.full((cap_c,), B, dtype=torch.int64, device=dev)
    c_acts = torch.full((cap_c,), 94, dtype=torch.int64, device=dev)
    choices = torch.empty((B,), dtype=torch.bool, device=dev)
    _pack_legal_592_kernel[(B,)](
        legal_c, counters, b_rows, b_acts, c_rows, c_acts, choices,
        CAP_B=cap_b, CAP_C=cap_c, PACKED_BITS=packed_bits,
        num_warps=4,
    )
    return b_rows, b_acts, c_rows, c_acts, counters, choices


@_pack_legal_592_op.register_fake
def _pack_legal_592_fake(legal, cap_b, cap_c, packed_bits):
    dev = legal.device
    B = legal.shape[0]
    return (
        torch.empty((cap_b,), dtype=torch.int64, device=dev),
        torch.empty((cap_b,), dtype=torch.int64, device=dev),
        torch.empty((cap_c,), dtype=torch.int64, device=dev),
        torch.empty((cap_c,), dtype=torch.int64, device=dev),
        torch.empty((2,), dtype=torch.int32, device=dev),
        torch.empty((B,), dtype=torch.bool, device=dev),
    )


def pack_legal_592(
    legal: torch.Tensor,
    cap_b: int,
    cap_c: int,
    *,
    packed_bits: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flat-pack legal battle & camp actions into static-capacity buffers with zero CPU sync."""
    return _pack_legal_592_op(legal, int(cap_b), int(cap_c), bool(packed_bits))

