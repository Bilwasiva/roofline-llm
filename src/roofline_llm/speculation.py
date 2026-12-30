"""Exact analytical speculative decoding / EAGLE verification & batch-size crossover model."""

from __future__ import annotations

from dataclasses import dataclass

from .hardware import GPUSpec
from .models import ModelSpec
from .simulator import _tp_allreduce_time_s, get_quant, simulate_serving


def expected_accepted_tokens(alpha: float, draft_k: int) -> float:
    """Exact expected tokens accepted per verification cycle: E[tau] = (1 - alpha^(K+1)) / (1 - alpha)."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("Acceptance rate alpha must lie in [0, 1].")
    if draft_k < 1:
        raise ValueError("draft_k must be >= 1.")
    if abs(1.0 - alpha) < 1e-12:
        return float(draft_k + 1)
    return (1.0 - (alpha ** (draft_k + 1))) / (1.0 - alpha)


@dataclass(frozen=True)
class SpeculativeResult:
    """Throughput, latency, speedup, and compute-bound crossover analysis for speculative decoding."""

    model_name: str
    gpu_name: str
    tp_degree: int
    quant_mode: str
    batch_size: int
    draft_k: int
    acceptance_alpha: float
    expected_tokens_per_step: float
    baseline_tpot_ms: float
    speculative_effective_tpot_ms: float
    verify_step_ms: float
    draft_overhead_ms: float
    speedup_x: float
    verify_arithmetic_intensity: float
    gpu_ridge_point: float
    is_profitable: bool


def simulate_speculative_decoding(
    model: ModelSpec,
    gpu: GPUSpec,
    *,
    tp_degree: int = 1,
    quant_mode: str = "FP8",
    batch_size: int = 1,
    prompt_len: int = 2048,
    output_len: int = 512,
    draft_k: int = 5,
    acceptance_alpha: float = 0.78,
    draft_cost_ratio: float = 0.05,  # EAGLE-style lightweight head ~5% of target step latency
    mfu: float = 0.55,
    mbu: float = 0.72,
) -> SpeculativeResult:
    """Simulate EAGLE / draft-model speculative decoding and its compute-bound saturation with batch size."""
    base = simulate_serving(
        model,
        gpu,
        tp_degree=tp_degree,
        quant_mode=quant_mode,
        batch_size=batch_size,
        prompt_len=prompt_len,
        output_len=output_len,
        mfu=mfu,
        mbu=mbu,
    )
    quant = get_quant(quant_mode)
    e_tokens = expected_accepted_tokens(acceptance_alpha, draft_k)

    # Target model verifies (K + 1) tokens in parallel per sequence -> effective batch for FLOPs is B * (K + 1),
    # while model weights are still read from HBM ONLY ONCE!
    mid_context = prompt_len + 0.5 * output_len
    verify_tokens = batch_size * (draft_k + 1)
    eff_flops_s = tp_degree * gpu.peak_tflops(quant.compute_precision) * mfu * 1e12
    eff_bw_bytes_s = tp_degree * gpu.hbm_bw_tb_s * mbu * 1e12

    verify_flops = (
        2.0 * model.active_params_b * 1e9 * verify_tokens
        + 4.0 * model.num_layers * batch_size * (draft_k + 1) * mid_context * model.hidden_size
    )
    weight_bytes = model.active_weight_bytes(quant.weight_bytes)
    kv_bytes = batch_size * (mid_context + draft_k) * model.kv_bytes_per_token(quant.kv_bytes)
    verify_bytes = weight_bytes + kv_bytes
    verify_ai = verify_flops / verify_bytes

    verify_compute_ms = 1000.0 * (verify_flops / eff_flops_s)
    verify_mem_ms = 1000.0 * (verify_bytes / eff_bw_bytes_s)
    verify_comm_ms = 1000.0 * _tp_allreduce_time_s(model, gpu, tp_degree, verify_tokens, quant.activation_bytes)
    verify_step_ms = max(verify_compute_ms, verify_mem_ms) + verify_comm_ms

    # K serial draft steps (EAGLE / small draft head) scale lightly with batch size.
    draft_step_ms = base.tpot_ms * draft_cost_ratio
    draft_overhead_ms = draft_k * draft_step_ms

    cycle_ms = verify_step_ms + draft_overhead_ms
    effective_tpot_ms = cycle_ms / e_tokens
    speedup = base.tpot_ms / effective_tpot_ms

    return SpeculativeResult(
        model_name=model.name,
        gpu_name=gpu.name,
        tp_degree=tp_degree,
        quant_mode=quant.name,
        batch_size=batch_size,
        draft_k=draft_k,
        acceptance_alpha=acceptance_alpha,
        expected_tokens_per_step=round(e_tokens, 3),
        baseline_tpot_ms=base.tpot_ms,
        speculative_effective_tpot_ms=round(effective_tpot_ms, 2),
        verify_step_ms=round(verify_step_ms, 2),
        draft_overhead_ms=round(draft_overhead_ms, 2),
        speedup_x=round(speedup, 3),
        verify_arithmetic_intensity=round(verify_ai, 1),
        gpu_ridge_point=base.gpu_ridge_point,
        is_profitable=speedup > 1.0,
    )


def find_speculation_batch_crossover(
    model: ModelSpec,
    gpu: GPUSpec,
    *,
    tp_degree: int = 1,
    quant_mode: str = "FP8",
    prompt_len: int = 2048,
    output_len: int = 512,
    draft_k: int = 5,
    acceptance_alpha: float = 0.78,
    draft_cost_ratio: float = 0.05,
    max_batch_scan: int = 1024,
) -> int | None:
    """Find the smallest batch size B* where speculative decoding loses profitability (speedup <= 1.0x)."""
    for b in range(1, max_batch_scan + 1):
        res = simulate_speculative_decoding(
            model,
            gpu,
            tp_degree=tp_degree,
            quant_mode=quant_mode,
            batch_size=b,
            prompt_len=prompt_len,
            output_len=output_len,
            draft_k=draft_k,
            acceptance_alpha=acceptance_alpha,
            draft_cost_ratio=draft_cost_ratio,
        )
        if not res.is_profitable:
            return b
    return None
