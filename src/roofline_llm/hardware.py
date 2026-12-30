"""Verified GPU hardware catalog for first-principles LLM roofline modeling."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GPUSpec:
    """Physical compute, HBM memory, interconnect, power, and cloud cost specs for a GPU."""

    name: str
    vendor: str
    hbm_gb: float
    hbm_bw_tb_s: float
    fp16_tflops: float  # Dense FP16/BF16 Tensor Core TFLOPS (no 2:4 sparsity inflation)
    fp8_tflops: float   # Dense FP8 Tensor Core TFLOPS
    int4_tflops: float  # Dense INT4 / W4A8 effective compute TFLOPS
    interconnect_bw_gb_s: float  # Bidirectional NVLink or PCIe Gen4/5 bandwidth per GPU
    interconnect_latency_us: float  # Per-AllReduce collective sync floor in microseconds
    tdp_watts: int
    hourly_cost_usd: float  # Typical on-demand cloud GPU hourly rate (USD)

    def peak_tflops(self, precision: str) -> float:
        p = precision.upper()
        if p == "FP16":
            return self.fp16_tflops
        if p in {"FP8", "W4A8"}:
            return self.fp8_tflops
        if p == "W4A16":
            return self.fp16_tflops
        if p == "INT4":
            return self.int4_tflops
        raise ValueError(f"Unsupported compute precision: {precision}")

    def ridge_point(self, precision: str = "FP16", mfu: float = 0.55, mbu: float = 0.72) -> float:
        """Operational intensity (FLOPs/byte) where compute and HBM bandwidth ceilings intersect."""
        eff_tflops = self.peak_tflops(precision) * mfu
        eff_bw_tb_s = self.hbm_bw_tb_s * mbu
        return eff_tflops / eff_bw_tb_s  # (10^12 FLOPs/s) / (10^12 bytes/s) = FLOPs/byte


GPU_CATALOG: dict[str, GPUSpec] = {
    "b200-sxm": GPUSpec(
        name="NVIDIA B200 SXM",
        vendor="NVIDIA",
        hbm_gb=192.0,
        hbm_bw_tb_s=8.0,
        fp16_tflops=2250.0,
        fp8_tflops=4500.0,
        int4_tflops=9000.0,
        interconnect_bw_gb_s=1800.0,
        interconnect_latency_us=12.0,
        tdp_watts=1000,
        hourly_cost_usd=6.50,
    ),
    "h200-sxm": GPUSpec(
        name="NVIDIA H200 SXM",
        vendor="NVIDIA",
        hbm_gb=141.0,
        hbm_bw_tb_s=4.8,
        fp16_tflops=989.0,
        fp8_tflops=1979.0,
        int4_tflops=1979.0,
        interconnect_bw_gb_s=900.0,
        interconnect_latency_us=15.0,
        tdp_watts=700,
        hourly_cost_usd=4.10,
    ),
    "h100-sxm5": GPUSpec(
        name="NVIDIA H100 SXM5",
        vendor="NVIDIA",
        hbm_gb=80.0,
        hbm_bw_tb_s=3.35,
        fp16_tflops=989.0,
        fp8_tflops=1979.0,
        int4_tflops=1979.0,
        interconnect_bw_gb_s=900.0,
        interconnect_latency_us=15.0,
        tdp_watts=700,
        hourly_cost_usd=3.20,
    ),
    "a100-80gb": GPUSpec(
        name="NVIDIA A100 80GB SXM4",
        vendor="NVIDIA",
        hbm_gb=80.0,
        hbm_bw_tb_s=2.039,
        fp16_tflops=312.0,
        fp8_tflops=312.0,  # No native FP8 Tensor Cores on Ampere
        int4_tflops=624.0,
        interconnect_bw_gb_s=600.0,
        interconnect_latency_us=18.0,
        tdp_watts=400,
        hourly_cost_usd=1.90,
    ),
    "l40s": GPUSpec(
        name="NVIDIA L40S 48GB PCIe",
        vendor="NVIDIA",
        hbm_gb=48.0,
        hbm_bw_tb_s=0.864,
        fp16_tflops=362.0,
        fp8_tflops=733.0,
        int4_tflops=733.0,
        interconnect_bw_gb_s=64.0,  # PCIe Gen4 x16 bidirectional
        interconnect_latency_us=35.0,
        tdp_watts=350,
        hourly_cost_usd=1.15,
    ),
    "rtx-4090": GPUSpec(
        name="NVIDIA RTX 4090 24GB",
        vendor="NVIDIA",
        hbm_gb=24.0,
        hbm_bw_tb_s=1.008,
        fp16_tflops=165.0,
        fp8_tflops=330.0,
        int4_tflops=660.0,
        interconnect_bw_gb_s=64.0,
        interconnect_latency_us=40.0,
        tdp_watts=450,
        hourly_cost_usd=0.65,
    ),
    "jetson-orin-64gb": GPUSpec(
        name="NVIDIA Jetson AGX Orin 64GB",
        vendor="NVIDIA",
        hbm_gb=64.0,
        hbm_bw_tb_s=0.2048,
        fp16_tflops=68.0,
        fp8_tflops=68.0,
        int4_tflops=137.0,
        interconnect_bw_gb_s=32.0,
        interconnect_latency_us=50.0,
        tdp_watts=60,
        hourly_cost_usd=0.18,
    ),
}


def get_gpu(key: str) -> GPUSpec:
    norm = key.lower().strip()
    if norm not in GPU_CATALOG:
        choices = ", ".join(sorted(GPU_CATALOG.keys()))
        raise KeyError(f"Unknown GPU '{key}'. Available GPUs: {choices}")
    return GPU_CATALOG[norm]
