"""Unit and physics-consistency tests for RooflineLLM."""

from __future__ import annotations

import unittest

from roofline_llm import (
    expected_accepted_tokens,
    find_speculation_batch_crossover,
    get_gpu,
    get_model,
    optimize_disaggregated_fleet,
    run_benchmark,
    simulate_serving,
    simulate_speculative_decoding,
)
from roofline_llm.cli import main as cli_main


class TestRooflineLLM(unittest.TestCase):
    def test_kv_cache_and_mla_compression_physics(self) -> None:
        llama70 = get_model("llama-3.1-70b")
        # 2 * 80 layers * 8 kv_heads * 128 head_dim * 2 bytes = 327,680 bytes/tok (320 KiB)
        self.assertEqual(llama70.kv_bytes_per_token(2.0), 327680.0)

        ds = get_model("deepseek-v3-671b")
        llama405 = get_model("llama-3.1-405b")
        # MLA compressed latent KV cache must be substantially smaller per token than 405B GQA.
        self.assertLess(ds.kv_bytes_per_token(1.0), llama405.kv_bytes_per_token(1.0) / 3.0)

    def test_quantization_reduces_hbm_and_improves_tpot(self) -> None:
        m = get_model("llama-3.1-70b")
        g = get_gpu("h100-sxm5")
        fp16 = simulate_serving(m, g, tp_degree=2, quant_mode="FP16", batch_size=8)
        fp8 = simulate_serving(m, g, tp_degree=2, quant_mode="FP8", batch_size=8)
        self.assertLess(fp8.weights_per_gpu_gb, fp16.weights_per_gpu_gb)
        self.assertLess(fp8.tpot_ms, fp16.tpot_ms)
        self.assertGreater(fp8.max_safe_batch_size, fp16.max_safe_batch_size)
        self.assertEqual(fp8.prefill_regime, "COMPUTE_BOUND")
        self.assertEqual(fp8.decode_regime, "MEMORY_BOUND")

    def test_speculative_decoding_expected_tokens_and_batch_crossover(self) -> None:
        self.assertAlmostEqual(expected_accepted_tokens(0.0, 5), 1.0, places=9)
        self.assertAlmostEqual(expected_accepted_tokens(1.0, 5), 6.0, places=9)
        self.assertAlmostEqual(expected_accepted_tokens(0.5, 3), 1.875, places=9)

        m = get_model("llama-3.1-70b")
        g = get_gpu("h100-sxm5")
        s_b1 = simulate_speculative_decoding(m, g, tp_degree=2, quant_mode="FP8", batch_size=1, draft_k=5, acceptance_alpha=0.78)
        s_b128 = simulate_speculative_decoding(m, g, tp_degree=2, quant_mode="FP8", batch_size=128, draft_k=5, acceptance_alpha=0.78)
        self.assertGreater(s_b1.speedup_x, 2.0)
        self.assertLess(s_b128.speedup_x, s_b1.speedup_x)
        crossover = find_speculation_batch_crossover(m, g, tp_degree=2, quant_mode="FP8", draft_k=5, acceptance_alpha=0.78)
        self.assertIsNotNone(crossover)
        self.assertGreater(crossover, 1)

    def test_disaggregated_fleet_beats_colocated_under_tight_sla(self) -> None:
        plan = optimize_disaggregated_fleet(
            get_model("llama-3.1-70b"),
            get_gpu("h100-sxm5"),
            tp_degree=2,
            quant_mode="FP8",
            target_rps=20.0,
            prompt_len=4096,
            output_len=512,
            ttft_sla_ms=600.0,
            tpot_sla_ms=40.0,
        )
        self.assertLessEqual(plan.disaggregated_total_gpus, plan.colocated_total_gpus)
        self.assertGreaterEqual(plan.gpu_savings_pct, 0.0)

    def test_benchmark_and_cli_commands(self) -> None:
        report = run_benchmark()
        self.assertEqual(len(report["quantization_pareto_llama70b"]), 4)
        self.assertEqual(cli_main(["benchmark", "--json"]), 0)
        self.assertEqual(cli_main(["profile", "--model", "llama-3.1-70b", "--gpu", "h100-sxm5", "--tp", "2", "--quant", "FP8"]), 0)
        self.assertEqual(cli_main(["speculate", "--model", "llama-3.1-70b", "--gpu", "h100-sxm5", "--batch", "1"]), 0)
        self.assertEqual(cli_main(["disaggregate", "--model", "llama-3.1-70b", "--gpu", "h100-sxm5", "--rps", "20"]), 0)


if __name__ == "__main__":
    unittest.main()
