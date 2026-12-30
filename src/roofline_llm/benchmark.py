"""Reproducible first-principles GPU roofline & inference economics benchmark suite."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .hardware import get_gpu
from .models import get_model
from .simulator import optimize_disaggregated_fleet, simulate_serving
from .speculation import find_speculation_batch_crossover, simulate_speculative_decoding


def run_benchmark() -> dict[str, Any]:
    """Execute 4 canonical MLSys inference benchmarks: quantization Pareto, MLA KV savings, EAGLE crossover, and Disaggregation."""
    # 1. Quantization & Hardware Pareto for Llama-3.1-70B (4096 prompt / 512 output, batch=16).
    llama70 = get_model("llama-3.1-70b")
    quant_pareto = [
        asdict(
            simulate_serving(
                llama70, get_gpu("h100-sxm5"), tp_degree=2, quant_mode="FP16", batch_size=16, prompt_len=4096, output_len=512
            )
        ),
        asdict(
            simulate_serving(
                llama70, get_gpu("h100-sxm5"), tp_degree=2, quant_mode="FP8", batch_size=16, prompt_len=4096, output_len=512
            )
        ),
        asdict(
            simulate_serving(
                llama70, get_gpu("h100-sxm5"), tp_degree=1, quant_mode="W4A8", batch_size=16, prompt_len=4096, output_len=512
            )
        ),
        asdict(
            simulate_serving(
                llama70, get_gpu("b200-sxm"), tp_degree=1, quant_mode="FP8", batch_size=16, prompt_len=4096, output_len=512
            )
        ),
    ]

    # 2. DeepSeek-V3-671B MLA latent KV-cache compression vs Llama-3.1-405B GQA KV cache (at FP8, 32k context).
    ds_v3 = get_model("deepseek-v3-671b")
    llama405 = get_model("llama-3.1-405b")
    ds_kv_kb = ds_v3.kv_bytes_per_token(1.0) / 1024.0
    l405_kv_kb = llama405.kv_bytes_per_token(1.0) / 1024.0
    ds_profile = simulate_serving(
        ds_v3, get_gpu("h200-sxm"), tp_degree=8, quant_mode="FP8", batch_size=32, prompt_len=8192, output_len=512
    )
    l405_profile = simulate_serving(
        llama405, get_gpu("h200-sxm"), tp_degree=8, quant_mode="FP8", batch_size=32, prompt_len=8192, output_len=512
    )

    # 3. EAGLE Speculative Decoding speedup curve & exact compute-bound batch crossover (Llama-3.1-70B FP8 on 2x H100).
    h100 = get_gpu("h100-sxm5")
    spec_curve = [
        asdict(
            simulate_speculative_decoding(
                llama70, h100, tp_degree=2, quant_mode="FP8", batch_size=b, draft_k=5, acceptance_alpha=0.78
            )
        )
        for b in (1, 8, 32, 64, 128, 256, 512)
    ]
    crossover_b = find_speculation_batch_crossover(
        llama70, h100, tp_degree=2, quant_mode="FP8", draft_k=5, acceptance_alpha=0.78, max_batch_scan=1024
    )

    # 4. Disaggregated Prefill-Decode Fleet Optimization under strict SLA (20 RPS, 4096->512, TTFT<=600ms, TPOT<=40ms).
    disagg = optimize_disaggregated_fleet(
        llama70,
        h100,
        tp_degree=2,
        quant_mode="FP8",
        target_rps=20.0,
        prompt_len=4096,
        output_len=512,
        ttft_sla_ms=600.0,
        tpot_sla_ms=40.0,
    )

    return {
        "quantization_pareto_llama70b": quant_pareto,
        "mla_vs_gqa_kv_cache": {
            "deepseek_v3_kv_kb_per_tok_fp8": round(ds_kv_kb, 2),
            "llama_405b_kv_kb_per_tok_fp8": round(l405_kv_kb, 2),
            "kv_compression_ratio_x": round(l405_kv_kb / ds_kv_kb, 2),
            "deepseek_v3_8x_h200_decode_tok_s": ds_profile.aggregate_decode_tok_s,
            "llama_405b_8x_h200_decode_tok_s": l405_profile.aggregate_decode_tok_s,
            "deepseek_v3_cost_per_1m_out_usd": ds_profile.cost_per_1m_output_tokens_usd,
            "llama_405b_cost_per_1m_out_usd": l405_profile.cost_per_1m_output_tokens_usd,
        },
        "speculative_decoding_eagle": {
            "model": llama70.name,
            "gpu": "2x NVIDIA H100 SXM5 (FP8)",
            "draft_k": 5,
            "acceptance_alpha": 0.78,
            "batch_crossover_b_star": crossover_b,
            "batch_sweep": spec_curve,
        },
        "disaggregated_serving_sla": asdict(disagg),
    }
