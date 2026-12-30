"""Command-line interface for RooflineLLM."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys

from .benchmark import run_benchmark
from .hardware import GPU_CATALOG, get_gpu
from .models import MODEL_CATALOG, get_model
from .simulator import optimize_disaggregated_fleet, simulate_serving
from .speculation import find_speculation_batch_crossover, simulate_speculative_decoding


def _cmd_profile(args: argparse.Namespace) -> int:
    prof = simulate_serving(
        get_model(args.model),
        get_gpu(args.gpu),
        tp_degree=args.tp,
        quant_mode=args.quant,
        batch_size=args.batch,
        prompt_len=args.prompt_len,
        output_len=args.output_len,
    )
    if args.json:
        print(json.dumps(asdict(prof), indent=2))
        return 0
    print(f"{prof.model_name} on {prof.tp_degree}x {prof.gpu_name} ({prof.quant_mode}, B={prof.batch_size})")
    print(
        f"  HBM/GPU : {prof.total_hbm_used_per_gpu_gb}/{prof.hbm_capacity_per_gpu_gb} GB "
        f"({prof.hbm_utilization_pct}%, fits={prof.fits_in_hbm}, max_safe_batch={prof.max_safe_batch_size})"
    )
    print(
        f"  Roofline: ridge={prof.gpu_ridge_point} | prefill AI={prof.prefill_arithmetic_intensity} ({prof.prefill_regime}) | "
        f"decode AI={prof.decode_arithmetic_intensity} ({prof.decode_regime})"
    )
    print(
        f"  Latency : TTFT={prof.ttft_ms} ms | TPOT={prof.tpot_ms} ms (NVLink TP={prof.tp_allreduce_ms_per_step} ms) | "
        f"per_user={prof.per_user_tok_s} tok/s | agg={prof.aggregate_decode_tok_s} tok/s"
    )
    print(
        f"  Economy : ${prof.cost_per_1m_output_tokens_usd}/1M output tok | "
        f"${prof.cost_per_1m_blended_tokens_usd}/1M blended tok | {prof.watts_per_1k_output_tokens} W/(1k tok/s)"
    )
    return 0


def _cmd_speculate(args: argparse.Namespace) -> int:
    model = get_model(args.model)
    gpu = get_gpu(args.gpu)
    res = simulate_speculative_decoding(
        model,
        gpu,
        tp_degree=args.tp,
        quant_mode=args.quant,
        batch_size=args.batch,
        draft_k=args.draft_k,
        acceptance_alpha=args.alpha,
    )
    crossover = find_speculation_batch_crossover(
        model,
        gpu,
        tp_degree=args.tp,
        quant_mode=args.quant,
        draft_k=args.draft_k,
        acceptance_alpha=args.alpha,
    )
    payload = asdict(res)
    payload["batch_crossover_b_star"] = crossover
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"[EAGLE K={res.draft_k}, alpha={res.acceptance_alpha}] {res.model_name} on {res.tp_degree}x {res.gpu_name} "
            f"(B={res.batch_size}, {res.quant_mode}): E[tau]={res.expected_tokens_per_step} tok/step | "
            f"TPOT {res.baseline_tpot_ms}ms -> {res.speculative_effective_tpot_ms}ms ({res.speedup_x}x) | "
            f"Compute crossover B*={crossover}"
        )
    return 0


def _cmd_disaggregate(args: argparse.Namespace) -> int:
    plan = optimize_disaggregated_fleet(
        get_model(args.model),
        get_gpu(args.gpu),
        tp_degree=args.tp,
        quant_mode=args.quant,
        target_rps=args.rps,
        prompt_len=args.prompt_len,
        output_len=args.output_len,
        ttft_sla_ms=args.ttft_sla,
        tpot_sla_ms=args.tpot_sla,
    )
    if args.json:
        print(json.dumps(asdict(plan), indent=2))
    else:
        print(
            f"[Disaggregation] {plan.model_name} @ {plan.target_rps} RPS (TTFT<={plan.ttft_sla_ms}ms, TPOT<={plan.tpot_sla_ms}ms): "
            f"Co-located={plan.colocated_total_gpus} GPUs (${plan.colocated_cost_per_1m_out_usd}/1M) -> "
            f"Disaggregated={plan.disaggregated_total_gpus} GPUs ({plan.prefill_to_decode_gpu_ratio}, "
            f"${plan.disaggregated_cost_per_1m_out_usd}/1M) | GPU savings={plan.gpu_savings_pct}%"
        )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    report = run_benchmark()
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print("RooflineLLM v1.0.0 — First-Principles GPU Roofline & Serving Economics Benchmark")
    print("=" * 78)
    print("1) Llama-3.1-70B Quantization & Hardware Pareto (B=16, 4096 in / 512 out):")
    for p in report["quantization_pareto_llama70b"]:
        print(
            f"   {p['tp_degree']}x {p['gpu_name']:18s} {p['quant_mode']:5s} | fits={str(p['fits_in_hbm']):5s} | "
            f"TTFT={p['ttft_ms']:6.1f}ms | TPOT={p['tpot_ms']:5.2f}ms | agg={p['aggregate_decode_tok_s']:6.1f} tok/s | "
            f"${p['cost_per_1m_output_tokens_usd']:.4f}/1M out"
        )

    mla = report["mla_vs_gqa_kv_cache"]
    print(
        f"2) KV-Cache Compression (FP8): DeepSeek-V3 MLA={mla['deepseek_v3_kv_kb_per_tok_fp8']} KB/tok vs "
        f"Llama-405B GQA={mla['llama_405b_kv_kb_per_tok_fp8']} KB/tok ({mla['kv_compression_ratio_x']}x smaller) | "
        f"8x H200 decode: {mla['deepseek_v3_8x_h200_decode_tok_s']} vs {mla['llama_405b_8x_h200_decode_tok_s']} tok/s"
    )

    sp = report["speculative_decoding_eagle"]
    b1 = sp["batch_sweep"][0]
    b_last = sp["batch_sweep"][-1]
    print(
        f"3) EAGLE Speculative Decoding (K={sp['draft_k']}, alpha={sp['acceptance_alpha']}, 2x H100 FP8): "
        f"B={b1['batch_size']} speedup={b1['speedup_x']}x ({b1['baseline_tpot_ms']}ms -> {b1['speculative_effective_tpot_ms']}ms) | "
        f"B={b_last['batch_size']} speedup={b_last['speedup_x']}x | Crossover B*={sp['batch_crossover_b_star']}"
    )

    d = report["disaggregated_serving_sla"]
    print(
        f"4) Disaggregated Prefill-Decode (20 RPS, TTFT<={d['ttft_sla_ms']}ms, TPOT<={d['tpot_sla_ms']}ms): "
        f"Co-located {d['colocated_total_gpus']} GPUs (${d['colocated_cost_per_1m_out_usd']}/1M) -> "
        f"Disaggregated {d['disaggregated_total_gpus']} GPUs ({d['prefill_to_decode_gpu_ratio']}, "
        f"${d['disaggregated_cost_per_1m_out_usd']}/1M) | Savings={d['gpu_savings_pct']}%"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roofline-llm",
        description="First-principles GPU roofline, KV-cache, speculative decoding, and disaggregated serving simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("benchmark", help="Run the 4-pillar MLSys serving benchmark suite.")
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_prof = sub.add_parser("profile", help="Simulate a single model + GPU serving configuration.")
    p_prof.add_argument("--model", default="llama-3.1-70b", choices=sorted(MODEL_CATALOG.keys()))
    p_prof.add_argument("--gpu", default="h100-sxm5", choices=sorted(GPU_CATALOG.keys()))
    p_prof.add_argument("--tp", type=int, default=2)
    p_prof.add_argument("--quant", default="FP8")
    p_prof.add_argument("--batch", type=int, default=16)
    p_prof.add_argument("--prompt-len", type=int, default=4096)
    p_prof.add_argument("--output-len", type=int, default=512)
    p_prof.add_argument("--json", action="store_true")
    p_prof.set_defaults(func=_cmd_profile)

    p_spec = sub.add_parser("speculate", help="Simulate EAGLE/speculative decoding & compute crossover B*.")
    p_spec.add_argument("--model", default="llama-3.1-70b", choices=sorted(MODEL_CATALOG.keys()))
    p_spec.add_argument("--gpu", default="h100-sxm5", choices=sorted(GPU_CATALOG.keys()))
    p_spec.add_argument("--tp", type=int, default=2)
    p_spec.add_argument("--quant", default="FP8")
    p_spec.add_argument("--batch", type=int, default=1)
    p_spec.add_argument("--draft-k", type=int, default=5)
    p_spec.add_argument("--alpha", type=float, default=0.78)
    p_spec.add_argument("--json", action="store_true")
    p_spec.set_defaults(func=_cmd_speculate)

    p_dis = sub.add_parser("disaggregate", help="Optimize disaggregated Prefill/Decode fleet ratio under SLAs.")
    p_dis.add_argument("--model", default="llama-3.1-70b", choices=sorted(MODEL_CATALOG.keys()))
    p_dis.add_argument("--gpu", default="h100-sxm5", choices=sorted(GPU_CATALOG.keys()))
    p_dis.add_argument("--tp", type=int, default=2)
    p_dis.add_argument("--quant", default="FP8")
    p_dis.add_argument("--rps", type=float, default=20.0)
    p_dis.add_argument("--prompt-len", type=int, default=4096)
    p_dis.add_argument("--output-len", type=int, default=512)
    p_dis.add_argument("--ttft-sla", type=float, default=600.0)
    p_dis.add_argument("--tpot-sla", type=float, default=40.0)
    p_dis.add_argument("--json", action="store_true")
    p_dis.set_defaults(func=_cmd_disaggregate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
