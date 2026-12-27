"""MXFP4 experts kernels as `experts_implementation="mxfp4_splitk_moe_kernel"`.

MXFP4 packs two 4-bit floats (e2m1) into a byte, the low nibble first, with one e8m0 scale per 32
values along K. The kernels read the split-K layout produced by
`Mxfp4SplitKExperts.to_splitk_layout`, with N as the innermost dimension:

    blocks  [slots, K/2,  N] uint8
    scales  [rows,  K/32, N] uint8
    bias    [rows,  N]

A routed id is an expert index or, with offloading, a slot. It indexes the blocks directly. It also
indexes the scales and the bias, unless `slot_to_expert` is set, which maps it to the global expert
id that indexes them instead.

There are two paths:

  * Up to `_DECODE_MAX_TOKENS` tokens (decode): one GEMV per (token, expert) pair, split along K.
  * More tokens (prefill): a GEMM over the tokens grouped by expert.
"""

import torch
import triton
import triton.language as tl
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

from .register_triton_fused_moe_kernel import moe_align_block_size_compact

EXPERTS_IMPLEMENTATION = "mxfp4_splitk_moe_kernel"

# Largest number of tokens handled by the GEMV.
_DECODE_MAX_TOKENS = 16
# Number of output columns per GEMV program, which uses a single warp.
_GEMV_BLOCK_N = 64
# Target number of (token, expert, K split) rows per GEMV, for each projection.
_GATE_UP_ROWS = 180
_DOWN_ROWS = 72

# Tile sizes of the GEMM.
_GEMM_BLOCK_M = 64
_GEMM_BLOCK_N = 128
_GEMM_BLOCK_K = 64
_GEMM_GROUP_M = 8

# Value of each 4-bit code.
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
               -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_FP4_LUT: dict[torch.device, torch.Tensor] = {}


def _fp4_lut(device: torch.device) -> torch.Tensor:
    """Return the table of 4-bit values on `device`."""
    if device not in _FP4_LUT:
        _FP4_LUT[device] = torch.tensor(_FP4_VALUES, dtype=torch.float32, device=device)
    return _FP4_LUT[device]


@triton.jit
def _e8m0_to_fp32(scale):
    """Convert e8m0 scales to fp32. The byte is the biased exponent of the fp32 value."""
    return (scale.to(tl.int32) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _scale_row(slot_to_expert_ptr, routed_id):
    """Return the row of the scales and the bias for a routed id."""
    row = routed_id
    if slot_to_expert_ptr is not None:
        # Clamp the -1 of an unbound slot to stay in bounds. The device cache reports the error.
        row = tl.maximum(tl.load(slot_to_expert_ptr + routed_id), 0).to(tl.int64)
    return row


@triton.jit
def _swiglu(gate, up, alpha, limit):
    """Apply the clamped SwiGLU activation of GPT-OSS."""
    gate = tl.minimum(gate, limit)
    up = tl.minimum(tl.maximum(up, -limit), limit)
    return gate / (1.0 + tl.exp(-alpha * gate)) * (up + 1.0)


# ── Decode: split-K GEMV ─────────────────────────────────────────────────────────

@triton.jit
def _gemv_kernel(
    x_ptr, blocks_ptr, scales_ptr, bias_ptr, ids_ptr, slot_to_expert_ptr, lut_ptr, part_ptr,
    N, n_groups, groups_per_split,
    stride_xm,
    stride_be, stride_bk,
    stride_se, stride_sk,
    stride_bias,
    NUM_SPLITS: tl.constexpr,
    ROUTES_PER_X: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Compute the partial dot products of one route over its share of the K groups.

    A route is a (token, expert) pair, and a K group consists of the 32 values that share a scale.
    Each program handles BLOCK_N output columns. The first split also adds the bias.
    """
    pid_n = tl.program_id(0)
    pid_row = tl.program_id(1)
    route = pid_row // NUM_SPLITS
    split = pid_row % NUM_SPLITS

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    routed_id = tl.load(ids_ptr + route)
    row = _scale_row(slot_to_expert_ptr, routed_id)
    x_row = x_ptr + (route // ROUTES_PER_X) * stride_xm
    blocks_row = blocks_ptr + routed_id * stride_be
    scales_row = scales_ptr + row * stride_se

    first = split * groups_per_split
    last = tl.minimum(first + groups_per_split, n_groups)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for g in range(first, last):
        group = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for b in tl.static_range(16):
            packed = tl.load(blocks_row + (g * 16 + b) * stride_bk + offs_n,
                             mask=n_mask, other=0).to(tl.int32)
            x_low = tl.load(x_row + g * 32 + 2 * b).to(tl.float32)
            x_high = tl.load(x_row + g * 32 + 2 * b + 1).to(tl.float32)
            group += tl.load(lut_ptr + (packed & 0xF)) * x_low
            group += tl.load(lut_ptr + (packed >> 4)) * x_high
        scale = tl.load(scales_row + g * stride_sk + offs_n, mask=n_mask, other=0)
        acc += group * _e8m0_to_fp32(scale)

    if split == 0:
        acc += tl.load(bias_ptr + row * stride_bias + offs_n, mask=n_mask, other=0.0).to(tl.float32)

    tl.store(part_ptr + pid_row * N + offs_n, acc, mask=n_mask)


@triton.jit
def _reduce_swiglu_kernel(
    part_ptr, out_ptr,
    N_out,
    alpha, limit,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Sum the K splits of the interleaved (gate, up) output and apply the activation."""
    pid_n = tl.program_id(0)
    route = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N_out

    gate = tl.zeros((BLOCK_N,), dtype=tl.float32)
    up = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for s in tl.static_range(NUM_SPLITS):
        src = part_ptr + (route * NUM_SPLITS + s) * 2 * N_out + 2 * offs_n
        gate += tl.load(src, mask=n_mask, other=0.0)
        up += tl.load(src + 1, mask=n_mask, other=0.0)

    tl.store(out_ptr + route * N_out + offs_n, _swiglu(gate, up, alpha, limit), mask=n_mask)


@triton.jit
def _reduce_routes_kernel(
    part_ptr, weights_ptr, residual_ptr, out_ptr,
    N,
    TOP_K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Sum the routes of a token, weighted by the routing weights, and add the residual, if any."""
    dtype = out_ptr.dtype.element_ty
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for r in tl.static_range(TOP_K):
        route = pid_m * TOP_K + r
        route_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for s in range(NUM_SPLITS):
            route_acc += tl.load(part_ptr + (route * NUM_SPLITS + s) * N + offs_n,
                                 mask=n_mask, other=0.0)
        # The weights are always applied in the output dtype.
        acc += route_acc * tl.load(weights_ptr + route).to(dtype)

    out = acc.to(dtype)
    if residual_ptr is not None:
        residual = tl.load(residual_ptr + pid_m * N + offs_n, mask=n_mask, other=0.0)
        out = (residual.to(tl.float32) + out.to(tl.float32)).to(dtype)
    tl.store(out_ptr + pid_m * N + offs_n, out, mask=n_mask)


def _gemv(x, routes_per_x, blocks, scales, bias, ids, slot_to_expert, target_rows):
    """Launch the GEMV of one projection.

    Returns:
        The fp32 partial results of shape [routes * num_splits, N], and the number of K splits.
    """
    n_groups, N = scales.shape[1], scales.shape[2]
    routes = ids.shape[0]
    num_splits = max(1, min(n_groups, -(-target_rows // routes)))
    part = torch.empty((routes * num_splits, N), dtype=torch.float32, device=x.device)
    _gemv_kernel[(triton.cdiv(N, _GEMV_BLOCK_N), routes * num_splits)](
        x, blocks, scales, bias, ids, slot_to_expert, _fp4_lut(x.device), part,
        N, n_groups, triton.cdiv(n_groups, num_splits),
        x.stride(0),
        blocks.stride(0), blocks.stride(1),
        scales.stride(0), scales.stride(1),
        bias.stride(0),
        NUM_SPLITS=num_splits, ROUTES_PER_X=routes_per_x, BLOCK_N=_GEMV_BLOCK_N,
        num_warps=1,
    )
    return part, num_splits


def _decode_forward(experts, hidden_states, ids, weights, residual, out):
    """Run the experts with one GEMV per (token, expert) pair."""
    M, top_k = ids.shape
    H, I = experts.hidden_size, experts.intermediate_size
    ids = ids.reshape(-1).contiguous()
    weights = weights.reshape(-1).contiguous()
    s2e = experts.slot_to_expert

    part, num_splits = _gemv(
        hidden_states, top_k, experts.gate_up_proj_blocks, experts.gate_up_proj_scales,
        experts.gate_up_proj_bias, ids, s2e, _GATE_UP_ROWS)
    act = torch.empty((M * top_k, I), dtype=torch.float32, device=hidden_states.device)
    _reduce_swiglu_kernel[(triton.cdiv(I, _GEMV_BLOCK_N), M * top_k)](
        part, act, I, experts.alpha, experts.limit,
        NUM_SPLITS=num_splits, BLOCK_N=_GEMV_BLOCK_N, num_warps=1,
    )

    part, num_splits = _gemv(
        act, 1, experts.down_proj_blocks, experts.down_proj_scales,
        experts.down_proj_bias, ids, s2e, _DOWN_ROWS)
    if out is None:
        out = torch.empty((M, H), dtype=hidden_states.dtype, device=hidden_states.device)
    _reduce_routes_kernel[(triton.cdiv(H, _GEMV_BLOCK_N), M)](
        part, weights, residual, out, H,
        TOP_K=top_k, NUM_SPLITS=num_splits, BLOCK_N=_GEMV_BLOCK_N, num_warps=1,
    )
    return out


# ── Prefill: GEMM over the tokens grouped by expert ──────────────────────────────

@triton.jit
def _fp4_decode(code):
    """Decode a 4-bit float with a sign, a 2-bit exponent and a 1-bit mantissa."""
    exponent = (code >> 1) & 3
    mantissa = (code & 1).to(tl.float32) * 0.5
    normal = (1.0 + mantissa) * ((exponent + 126) << 23).to(tl.float32, bitcast=True)
    value = tl.where(exponent == 0, mantissa, normal)
    return tl.where((code & 8) != 0, -value, value)


# These arguments depend on the prompt length, so specializing on them would trigger recompilation.
@triton.jit(do_not_specialize=["M_padded", "n_routes"])
def _gemm_kernel(
    a_ptr, blocks_ptr, scales_ptr, bias_ptr, out_ptr,
    routes_ptr, block_ids_ptr, n_padded_ptr, slot_to_expert_ptr,
    M_padded, n_routes, N, K,
    stride_am,
    stride_be, stride_bk,
    stride_se, stride_sk,
    stride_bias,
    ROUTES_PER_A: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Compute out[route] = a[route // ROUTES_PER_A] @ weight + bias.

    Each program handles one block of BLOCK_M routes to the same expert and BLOCK_N output columns.
    K must be a multiple of BLOCK_K.
    """
    pid = tl.program_id(0)
    n_pid_m = tl.cdiv(M_padded, BLOCK_M)
    n_pid_n = tl.cdiv(N, BLOCK_N)
    group = pid // (GROUP_M * n_pid_n)
    first_m = group * GROUP_M
    group_m = min(n_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % (GROUP_M * n_pid_n)) % group_m
    pid_n = (pid % (GROUP_M * n_pid_n)) // group_m

    if pid_m * BLOCK_M >= tl.load(n_padded_ptr):
        return

    routes = tl.load(routes_ptr + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    m_mask = routes < n_routes
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)

    routed_id = tl.load(block_ids_ptr + pid_m).to(tl.int64)
    row = _scale_row(slot_to_expert_ptr, routed_id)
    a_rows = a_ptr + (routes // ROUTES_PER_A) * stride_am
    blocks_row = blocks_ptr + routed_id * stride_be
    scales_row = scales_ptr + row * stride_se

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        ks = k + offs_k
        a = tl.load(a_rows[:, None] + ks[None, :], mask=m_mask[:, None], other=0.0)
        packed = tl.load(blocks_row + (ks[:, None] // 2) * stride_bk + offs_n[None, :],
                         mask=n_mask[None, :], other=0).to(tl.int32)
        code = tl.where((ks[:, None] & 1) == 0, packed & 0xF, packed >> 4)
        scale = tl.load(scales_row + (ks[:, None] // 32) * stride_sk + offs_n[None, :],
                        mask=n_mask[None, :], other=0)
        # The conversion to the activation dtype is exact.
        w = (_fp4_decode(code) * _e8m0_to_fp32(scale)).to(a_ptr.dtype.element_ty)
        acc += tl.dot(a, w)

    acc += tl.load(bias_ptr + row * stride_bias + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
    tl.store(out_ptr + routes[:, None] * N + offs_n[None, :],
             acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _swiglu_kernel(
    gate_up_ptr, out_ptr,
    N_out,
    alpha, limit,
    BLOCK_N: tl.constexpr,
):
    """Apply the activation to rows of interleaved (gate, up) values."""
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N_out
    route = tl.program_id(1).to(tl.int64)
    src = gate_up_ptr + route * 2 * N_out + 2 * offs_n
    gate = tl.load(src, mask=n_mask, other=0.0).to(tl.float32)
    up = tl.load(src + 1, mask=n_mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + route * N_out + offs_n,
             _swiglu(gate, up, alpha, limit).to(out_ptr.dtype.element_ty), mask=n_mask)


def _gemm(a, routes_per_a, blocks, scales, bias, alignment, n_routes, slot_to_expert):
    """Launch the GEMM of one projection. Returns [n_routes, N] in the dtype of `a`."""
    routes, block_ids, n_padded = alignment
    K, N = blocks.shape[1] * 2, blocks.shape[2]
    out = torch.empty((n_routes, N), dtype=a.dtype, device=a.device)
    M_padded = routes.shape[0]
    _gemm_kernel[(triton.cdiv(M_padded, _GEMM_BLOCK_M) * triton.cdiv(N, _GEMM_BLOCK_N),)](
        a, blocks, scales, bias, out,
        routes, block_ids, n_padded, slot_to_expert,
        M_padded, n_routes, N, K,
        a.stride(0),
        blocks.stride(0), blocks.stride(1),
        scales.stride(0), scales.stride(1),
        bias.stride(0),
        ROUTES_PER_A=routes_per_a,
        BLOCK_M=_GEMM_BLOCK_M, BLOCK_N=_GEMM_BLOCK_N, BLOCK_K=_GEMM_BLOCK_K, GROUP_M=_GEMM_GROUP_M,
        num_warps=4, num_stages=3,
    )
    return out


def _prefill_forward(experts, hidden_states, ids, weights):
    """Run the experts with a GEMM over the tokens grouped by expert."""
    M, top_k = ids.shape
    I = experts.intermediate_size
    n_routes = M * top_k
    s2e = experts.slot_to_expert
    alignment = moe_align_block_size_compact(
        ids.to(torch.int32).contiguous(), _GEMM_BLOCK_M, experts.gate_up_proj_blocks.shape[0])

    gate_up = _gemm(hidden_states, top_k, experts.gate_up_proj_blocks, experts.gate_up_proj_scales,
                    experts.gate_up_proj_bias, alignment, n_routes, s2e)
    act = torch.empty((n_routes, I), dtype=hidden_states.dtype, device=hidden_states.device)
    _swiglu_kernel[(triton.cdiv(I, 128), n_routes)](
        gate_up, act, I, experts.alpha, experts.limit, BLOCK_N=128, num_warps=4,
    )
    down = _gemm(act, 1, experts.down_proj_blocks, experts.down_proj_scales,
                 experts.down_proj_bias, alignment, n_routes, s2e)
    out = torch.bmm(weights.to(torch.float32)[:, None, :], down.view(M, top_k, -1).to(torch.float32))
    return out.squeeze(1).to(hidden_states.dtype)


# ── Registration ─────────────────────────────────────────────────────────────────

def mxfp4_splitk_experts_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Experts function for `Mxfp4SplitKExperts`.

    Args:
        self: The experts module.
        hidden_states: Input of shape [tokens, H].
        top_k_index: Selected experts of each token or, with offloading, their slots.
        top_k_weights: Routing weights of the selected experts.
        residual: Optional tensor to add to the result. Contiguous, with the shape of
            `hidden_states`.
        out: Optional tensor to write the result to, with the same requirements.

    Returns:
        The weighted sum of the expert outputs, plus the residual.
    """
    hidden_states = hidden_states.contiguous()
    with torch.cuda.device(hidden_states.device):
        if hidden_states.shape[0] <= _DECODE_MAX_TOKENS:
            return _decode_forward(self, hidden_states, top_k_index, top_k_weights, residual, out)
        result = _prefill_forward(self, hidden_states, top_k_index, top_k_weights)
        if residual is not None:
            result = residual + result
        return result if out is None else out.copy_(result)


_REGISTERED = False


def register_mxfp4_splitk_moe_kernel():
    """Register `mxfp4_splitk_moe_kernel` with transformers. Idempotent."""
    global _REGISTERED
    if _REGISTERED:
        return
    ALL_EXPERTS_FUNCTIONS.register(EXPERTS_IMPLEMENTATION, mxfp4_splitk_experts_forward)
    _REGISTERED = True
