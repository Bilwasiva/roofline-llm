"""First-principles GPU Roofline, KV-cache capacity, TP NVLink All-Reduce, and disaggregated fleet simulator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .hardware import GPUSpec
from .models import ModelSpec


@dataclass(frozen=True)
class QuantProfile:
    name: str
    weight_bytes: float
    kv_bytes: float
    compute_precision: str
    activation_bytes: float = 2.0


QUANT_PROFILES: dict[str, QuantProfile] = {
    "FP16": QuantProfile("FP16", weight_bytes=2.0, kv_bytes=2.0, compute_precision="FP16", activation_bytes=2.0),
    "FP8": QuantProfile("FP8", weight_bytes=1.0, kv_bytes=1.0, compute_precision="FP8", activation_bytes=1.0),
    "W4A16": QuantProfile("W4A16", weight_bytes=0.5625, kv_bytes=2.0, compute_precision="FP16", activation_bytes=2.0),
    "W4A8": QuantProfile("W4A8", weight_bytes=0.5625, kv_bytes=1.0, compute_precision="FP8", activation_bytes=1.0),
}


def get_quant(mode: str) -> QuantProfile:
    key = mode.upper().strip()
    if key not in QUANT_PROFILES:
        raise KeyError(f"Unknown quantization mode '{mode}'. Choose from: {', '.join(QUANT_PROFILES)}")
    return QUANT_PROFILES[key]


@dataclass(frozen=True)
class ServingProfile:
    """Comprehensive first-principles serving performance, memory, roofline, and unit-economics report."""

    model_name: str
    gpu_name: str
    tp_degree: int
    quant_mode: str
    batch_size: int
    prompt_len: int
    output_len: int
    fits_in_hbm: bool
    weights_per_gpu_gb: float
    kv_cache_per_gpu_gb: float
    runtime_overhead_gb: float
    total_hbm_used_per_gpu_gb: float
    hbm_capacity_per_gpu_gb: float
    hbm_utilization_pct: float
    max_safe_batch_size: int
    gpu_ridge_point: float
    prefill_arithmetic_intensity: float
    prefill_regime: str
    decode_arithmetic_intensity: float
    decode_regime: str
    ttft_ms: float
    tpot_ms: float
    tp_allreduce_ms_per_step: float
    per_user_tok_s: float
    aggregate_decode_tok_s: float
    blended_tok_s: float
    cost_per_1m_output_tokens_usd: float
    cost_per_1m_blended_tokens_usd: float
    watts_per_1k_output_tokens: float


def _tp_allreduce_time_s(
    model: ModelSpec,
    gpu: GPUSpec,
    tp_degree: int,
    tokens_per_step: int,
    activation_bytes: float,
) -> float:
    """Ring All-Reduce communication time across 2 collectives/layer (Attention + MLP)."""
    if tp_degree <= 1:
        return 0.0
    collectives = 2 * model.num_layers
    msg_bytes = tokens_per_step * model.hidden_size * activation_bytes
    # Ring All-Reduce sends 2 * (TP - 1) / TP * msg_bytes over bidirectional interconnect.
    bw_bytes_s = gpu.interconnect_bw_gb_s * 1e9 * 0.80  # 80% effective bus efficiency
    transfer_s = collectives * (2.0 * (tp_degree - 1) / tp_degree) * msg_bytes / bw_bytes_s
    latency_s = collectives * (gpu.interconnect_latency_us * 1e-6)
    return transfer_s + latency_s


def simulate_serving(
    model: ModelSpec,
    gpu: GPUSpec,
    *,
    tp_degree: int = 1,
    quant_mode: str = "FP16",
    batch_size: int = 16,
    prompt_len: int = 2048,
    output_len: int = 512,
    mfu: float = 0.55,
    mbu: float = 0.72,
    kv_headroom_fraction: float = 0.90,
) -> ServingProfile:
    """Simulate memory footprint, roofline regimes, TTFT, TPOT, throughput, and $/1M tokens."""
    if tp_degree < 1 or batch_size < 1 or prompt_len < 1 or output_len < 1:
        raise ValueError("tp_degree, batch_size, prompt_len, and output_len must be >= 1.")

    quant = get_quant(quant_mode)
    total_seq = prompt_len + output_len

    # 1. HBM capacity accounting per GPU.
    weights_per_gpu_gb = model.weight_gb(quant.weight_bytes) / tp_degree
    kv_per_seq_gb = (model.kv_bytes_per_token(quant.kv_bytes) * total_seq) / 1e9
    # KV cache is sharded across TP GPUs (for GQA, replicated if TP > num_kv_heads).
    kv_shard_factor = min(tp_degree, model.num_kv_heads) if model.mla_kv_latent_dim is None else 1
    kv_per_seq_per_gpu_gb = kv_per_seq_gb / kv_shard_factor
    kv_cache_per_gpu_gb = batch_size * kv_per_seq_per_gpu_gb
    runtime_overhead_gb = max(1.5, 0.06 * gpu.hbm_gb)

    usable_hbm_gb = gpu.hbm_gb * kv_headroom_fraction
    total_used_gb = weights_per_gpu_gb + kv_cache_per_gpu_gb + runtime_overhead_gb
    fits = total_used_gb <= usable_hbm_gb

    free_for_kv = usable_hbm_gb - weights_per_gpu_gb - runtime_overhead_gb
    max_batch = max(0, int(math.floor(free_for_kv / kv_per_seq_per_gpu_gb))) if free_for_kv > 0 else 0

    # 2. Effective cluster compute and HBM bandwidth.
    eff_tflops_total = tp_degree * gpu.peak_tflops(quant.compute_precision) * mfu
    eff_flops_s = eff_tflops_total * 1e12
    eff_bw_bytes_s = tp_degree * gpu.hbm_bw_tb_s * 1e12 * mbu
    ridge_point = gpu.ridge_point(quant.compute_precision, mfu=mfu, mbu=mbu)

    # 3. Prefill phase (interactive continuous-batching TTFT for 1 incoming prompt of length prompt_len).
    prefill_flops_1 = (
        2.0 * model.active_params_b * 1e9 * prompt_len
        + 4.0 * model.num_layers * (prompt_len ** 2) * model.hidden_size
    )
    active_weight_bytes = model.active_weight_bytes(quant.weight_bytes)
    prefill_kv_write_bytes_1 = prompt_len * model.kv_bytes_per_token(quant.kv_bytes)
    prefill_bytes_1 = active_weight_bytes + prefill_kv_write_bytes_1
    prefill_ai = prefill_flops_1 / prefill_bytes_1
    prefill_regime = "COMPUTE_BOUND" if prefill_ai >= ridge_point else "MEMORY_BOUND"

    prefill_compute_s = prefill_flops_1 / eff_flops_s
    prefill_mem_s = prefill_bytes_1 / eff_bw_bytes_s
    prefill_comm_s = _tp_allreduce_time_s(model, gpu, tp_degree, prompt_len, quant.activation_bytes)
    ttft_s = max(prefill_compute_s, prefill_mem_s) + prefill_comm_s

    # 4. Decode phase (steady-state step across batch_size concurrent sequences at midpoint context).
    mid_context = prompt_len + 0.5 * output_len
    decode_linear_flops = 2.0 * model.active_params_b * 1e9 * batch_size
    decode_attn_flops = 4.0 * model.num_layers * batch_size * mid_context * model.hidden_size
    decode_flops = decode_linear_flops + decode_attn_flops

    # For MoE with batch_size > 1, distinct tokens activate a union of experts bounded by total_params.
    if model.is_moe:
        expert_union_ratio = 1.0 - (1.0 - model.active_params_b / model.total_params_b) ** min(batch_size, 16)
        decode_weight_bytes = model.total_params_b * 1e9 * quant.weight_bytes * max(
            model.active_params_b / model.total_params_b, expert_union_ratio
        )
    else:
        decode_weight_bytes = active_weight_bytes

    decode_kv_read_bytes = batch_size * mid_context * model.kv_bytes_per_token(quant.kv_bytes)
    decode_bytes = decode_weight_bytes + decode_kv_read_bytes
    decode_ai = decode_flops / decode_bytes
    decode_regime = "COMPUTE_BOUND" if decode_ai >= ridge_point else "MEMORY_BOUND"

    decode_compute_s = decode_flops / eff_flops_s
    decode_mem_s = decode_bytes / eff_bw_bytes_s
    decode_comm_s = _tp_allreduce_time_s(model, gpu, tp_degree, batch_size, quant.activation_bytes)
    tpot_s = max(decode_compute_s, decode_mem_s) + decode_comm_s

    # 5. Throughput, unit economics ($/1M tokens), and energy efficiency.
    per_user_tok_s = 1.0 / tpot_s
    agg_decode_tok_s = batch_size / tpot_s
    # Total GPU time to complete a steady-state wave of B prompts + B outputs:
    total_batch_time_s = (batch_size * ttft_s) + (output_len * tpot_s)
    blended_tok_s = (batch_size * (prompt_len + output_len)) / total_batch_time_s

    cluster_cost_per_s = (tp_degree * gpu.hourly_cost_usd) / 3600.0
    cost_per_1m_out = (1e6 / agg_decode_tok_s) * cluster_cost_per_s
    cost_per_1m_blended = (1e6 / blended_tok_s) * cluster_cost_per_s
    watts_per_1k_out = (tp_degree * gpu.tdp_watts) / (agg_decode_tok_s / 1000.0)

    return ServingProfile(
        model_name=model.name,
        gpu_name=gpu.name,
        tp_degree=tp_degree,
        quant_mode=quant.name,
        batch_size=batch_size,
        prompt_len=prompt_len,
        output_len=output_len,
        fits_in_hbm=fits,
        weights_per_gpu_gb=round(weights_per_gpu_gb, 2),
        kv_cache_per_gpu_gb=round(kv_cache_per_gpu_gb, 2),
        runtime_overhead_gb=round(runtime_overhead_gb, 2),
        total_hbm_used_per_gpu_gb=round(total_used_gb, 2),
        hbm_capacity_per_gpu_gb=gpu.hbm_gb,
        hbm_utilization_pct=round(100.0 * total_used_gb / gpu.hbm_gb, 1),
        max_safe_batch_size=max_batch,
        gpu_ridge_point=round(ridge_point, 1),
        prefill_arithmetic_intensity=round(prefill_ai, 1),
        prefill_regime=prefill_regime,
        decode_arithmetic_intensity=round(decode_ai, 2),
        decode_regime=decode_regime,
        ttft_ms=round(ttft_s * 1000.0, 2),
        tpot_ms=round(tpot_s * 1000.0, 2),
        tp_allreduce_ms_per_step=round(decode_comm_s * 1000.0, 3),
        per_user_tok_s=round(per_user_tok_s, 2),
        aggregate_decode_tok_s=round(agg_decode_tok_s, 1),
        blended_tok_s=round(blended_tok_s, 1),
        cost_per_1m_output_tokens_usd=round(cost_per_1m_out, 4),
        cost_per_1m_blended_tokens_usd=round(cost_per_1m_blended, 4),
        watts_per_1k_output_tokens=round(watts_per_1k_out, 2),
    )


@dataclass(frozen=True)
class DisaggregatedFleetPlan:
    """Comparison of co-located serving vs Prefill/Decode disaggregated serving under strict SLAs."""

    model_name: str
    gpu_name: str
    quant_mode: str
    target_rps: float
    prompt_len: int
    output_len: int
    ttft_sla_ms: float
    tpot_sla_ms: float
    colocated_batch_size: int
    colocated_replicas: int
    colocated_total_gpus: int
    colocated_cost_per_1m_out_usd: float
    prefill_replicas: int
    decode_replicas: int
    decode_batch_size: int
    disaggregated_total_gpus: int
    prefill_to_decode_gpu_ratio: str
    disaggregated_cost_per_1m_out_usd: float
    gpu_savings_pct: float
    cost_savings_pct: float


def optimize_disaggregated_fleet(
    model: ModelSpec,
    gpu: GPUSpec,
    *,
    tp_degree: int = 2,
    quant_mode: str = "FP8",
    target_rps: float = 20.0,
    prompt_len: int = 4096,
    output_len: int = 512,
    ttft_sla_ms: float = 600.0,
    tpot_sla_ms: float = 40.0,
) -> DisaggregatedFleetPlan:
    """Optimize Prefill-pool vs Decode-pool GPU counts under strict TTFT & TPOT SLAs.

    In co-located continuous batching, arriving prefill jobs share the same GPU stream with
    ongoing decode steps: each replica's prefill duty cycle u_p = rps * ttft_1 inflates decode
    TPOT by 1 / (1 - u_p) and adds queueing latency to tail TTFT. Disaggregating Prefill and
    Decode onto dedicated replica pools eliminates cross-phase interference so decode replicas
    pack up to their HBM/TPOT ceiling cleanly.
    """
    probe = simulate_serving(
        model, gpu, tp_degree=tp_degree, quant_mode=quant_mode, batch_size=1, prompt_len=prompt_len, output_len=output_len
    )
    max_b = max(1, probe.max_safe_batch_size)
    ttft_1_s = probe.ttft_ms / 1000.0

    best_coloc_b = 1
    best_coloc_rps = 0.0
    for b in range(1, min(max_b, 256) + 1):
        prof = simulate_serving(
            model, gpu, tp_degree=tp_degree, quant_mode=quant_mode, batch_size=b, prompt_len=prompt_len, output_len=output_len
        )
        tpot_base_s = prof.tpot_ms / 1000.0
        # Solve steady-state co-located replica throughput:
        # rps = b / (ttft_1 + output_len * eff_tpot), where prefill duty cycle u_p = rps * ttft_1
        # and chunked-prefill / scheduling interference multiplies decode step time by (1 + 0.35) / (1 - u_p).
        # Closed-form steady-state throughput for a co-located replica with active batch b:
        # Time spent per request = ttft_1 (prefill) + (output_len / b) * tpot_base * 1.20 (decode + chunk overhead)
        # => rps_replica = 1 / (ttft_1 + (output_len / b) * tpot_base * 1.20)
        rps_rep = 1.0 / (ttft_1_s + (output_len / b) * tpot_base_s * 1.20)
        u_p = min(0.85, rps_rep * ttft_1_s)
        # Effective P95 TPOT suffers from prefill pauses proportional to 1 / (1 - u_p), plus chunked scheduling tax.
        eff_tpot_ms = (prof.tpot_ms * 1.20) / max(0.15, 1.0 - u_p)
        # Effective P95 TTFT includes queueing behind in-flight prefill (M/D/1 factor 1 + u_p / (2*(1-u_p))).
        eff_ttft_ms = prof.ttft_ms * (1.0 + 0.5 * u_p / max(0.15, 1.0 - u_p))
        if prof.fits_in_hbm and eff_ttft_ms <= ttft_sla_ms and eff_tpot_ms <= tpot_sla_ms:
            if rps_rep > best_coloc_rps:
                best_coloc_rps = rps_rep
                best_coloc_b = b

    if best_coloc_rps <= 0.0:
        best_coloc_rps = 1.0 / (ttft_1_s + output_len * (probe.tpot_ms / 1000.0))
        best_coloc_b = 1

    coloc_replicas = max(1, math.ceil(target_rps / best_coloc_rps))
    coloc_gpus = coloc_replicas * tp_degree

    # Disaggregated Prefill Pool: dedicated prefill replicas (target 70% max utilization to keep M/D/1 tail TTFT under SLA).
    safe_prefill_util = 0.70 if probe.ttft_ms * 1.5 <= ttft_sla_ms else 0.50
    prefill_rps_per_replica = safe_prefill_util / ttft_1_s
    prefill_replicas = max(1, math.ceil(target_rps / prefill_rps_per_replica))

    # Disaggregated Decode Pool: zero prefill interference -> scales up to max HBM / TPOT SLA batch!
    best_decode_b = 1
    best_decode_tok_s = 0.0
    for db in range(1, min(max_b, 256) + 1):
        d_prof = simulate_serving(
            model, gpu, tp_degree=tp_degree, quant_mode=quant_mode, batch_size=db, prompt_len=prompt_len, output_len=output_len
        )
        if d_prof.fits_in_hbm and d_prof.tpot_ms <= tpot_sla_ms:
            if d_prof.aggregate_decode_tok_s > best_decode_tok_s:
                best_decode_tok_s = d_prof.aggregate_decode_tok_s
                best_decode_b = db
    if best_decode_tok_s <= 0.0:
        best_decode_tok_s = probe.aggregate_decode_tok_s
        best_decode_b = 1

    target_out_tok_s = target_rps * output_len
    decode_replicas = max(1, math.ceil(target_out_tok_s / best_decode_tok_s))
    disagg_gpus = (prefill_replicas + decode_replicas) * tp_degree

    coloc_cost_1m = (coloc_gpus * gpu.hourly_cost_usd / 3600.0) * (1e6 / target_out_tok_s)
    disagg_cost_1m = (disagg_gpus * gpu.hourly_cost_usd / 3600.0) * (1e6 / target_out_tok_s)
    gpu_savings_pct = 100.0 * (1.0 - disagg_gpus / coloc_gpus)
    cost_savings_pct = 100.0 * (1.0 - disagg_cost_1m / coloc_cost_1m)

    g = math.gcd(prefill_replicas, decode_replicas)
    ratio_str = f"{prefill_replicas // g}P:{decode_replicas // g}D"

    return DisaggregatedFleetPlan(
        model_name=model.name,
        gpu_name=gpu.name,
        quant_mode=quant_mode.upper(),
        target_rps=target_rps,
        prompt_len=prompt_len,
        output_len=output_len,
        ttft_sla_ms=ttft_sla_ms,
        tpot_sla_ms=tpot_sla_ms,
        colocated_batch_size=best_coloc_b,
        colocated_replicas=coloc_replicas,
        colocated_total_gpus=coloc_gpus,
        colocated_cost_per_1m_out_usd=round(coloc_cost_1m, 4),
        prefill_replicas=prefill_replicas,
        decode_replicas=decode_replicas,
        decode_batch_size=best_decode_b,
        disaggregated_total_gpus=disagg_gpus,
        prefill_to_decode_gpu_ratio=ratio_str,
        disaggregated_cost_per_1m_out_usd=round(disagg_cost_1m, 4),
        gpu_savings_pct=round(gpu_savings_pct, 2),
        cost_savings_pct=round(cost_savings_pct, 2),
    )
