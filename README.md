# RooflineLLM

[![CI](https://github.com/Bilwasiva/roofline-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/Bilwasiva/roofline-llm/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20stdlib%20only-0d9488.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

**First-principles GPU roofline, KV-cache memory (GQA + DeepSeek MLA), EAGLE speculative decoding batch-crossover, NVLink Tensor-Parallelism, and disaggregated Prefill–Decode fleet economics simulator for LLM inference.**

Zero third-party dependencies. Pure Python 3.10–3.13 standard library. Ships with verified specs for 7 GPUs (`B200`, `H200`, `H100`, `A100`, `L40S`, `RTX 4090`, `Jetson Orin`) and 7 frontier LLMs (`Llama-3.1 8B/70B/405B`, `DeepSeek-V3 671B`, `Qwen-2.5 32B`, `Gemma-3 27B`, `Mixtral-8x7B`).

---

## Why RooflineLLM?

LLM serving capacity planning fails when teams guess GPU counts or extrapolate `batch=1` benchmarks to production concurrency. RooflineLLM models the exact physical bottlenecks:

- **HBM Capacity & KV-Cache Accounting:** Exact weight sharding (`FP16`, `FP8`, `W4A16`, `W4A8`), GQA KV-head sharding, DeepSeek MLA compressed latent cache (`576 dim/layer`), and exact `max_safe_batch_size` before OOM.
- **Dual-Phase Roofline Physics:** Separates compute-bound Prefill (`TTFT`) from HBM-bandwidth-bound Decode (`TPOT`) plus Ring All-Reduce communication across NVLink / PCIe (`2 collectives/layer`).
- **EAGLE / Speculative Decoding Saturation:** Analytically computes expected accepted tokens $\mathbb{E}[\tau] = (1-\alpha^{K+1})/(1-\alpha)$ and locates the exact batch-size crossover $B^*$ where parallel verification crosses the GPU ridge point and stops accelerating decode.
- **Disaggregated Prefill–Decode Optimizer:** Computes optimal `Prefill : Decode` replica pool ratios (`Splitwise` / `DistServe`) under strict `TTFT` and `TPOT` SLAs vs co-located continuous batching.

---

## Installation

```bash
pip install git+https://github.com/Bilwasiva/roofline-llm.git
```

---

## Executed Benchmark Results

Reproduce directly via `roofline-llm benchmark`:

### 1. Llama-3.1-70B Quantization & Hardware Pareto (`B = 16`, `4096 in / 512 out`)

| Cluster & Precision | Fits HBM? | TTFT | TPOT | Aggregate Decode | Cost / 1M Output Tokens |
|---|---:|---:|---:|---:|---:|
| `2x NVIDIA H100 SXM5` (`FP16`) | No (OOM) | `589.4 ms` | `36.46 ms` | `438.9 tok/s` | `$4.0509` |
| `2x NVIDIA H100 SXM5` (`FP8`) | **Yes** (`max B=84`) | **`295.7 ms`** | **`19.43 ms`** | **`823.5 tok/s`** | **`$2.1588`** (`-46.7%`) |
| `1x NVIDIA H100 SXM5` (`W4A8`) | **Yes** (`max B=36`) | `571.8 ms` | `21.19 ms` | `754.9 tok/s` | **`$1.1775`** (`-70.9%`) |
| `1x NVIDIA B200 SXM` (`FP8`) | **Yes** (`max B=120`) | **`251.4 ms`** | **`14.24 ms`** | **`1,123.8 tok/s`** | `$1.6067` |

### 2. DeepSeek-V3 MLA vs Llama-3.1-405B GQA KV-Cache Compression (`FP8`)

- **KV Footprint per Token:** DeepSeek-V3 MLA = **`34.31 KB/tok`** vs Llama-3.1-405B GQA = **`252.0 KB/tok`** (**`7.34×` smaller KV cache**)
- **8× H200 SXM Decode (`B = 32`, `8192 -> 512`):** **`1,914.1 tok/s`** (`$4.7599 / 1M`) vs `1,504.3 tok/s` (`$6.0568 / 1M`)

### 3. EAGLE Speculative Decoding Speedup & Compute Crossover (`Llama-3.1-70B FP8`, `2x H100`, `K=5`, `alpha=0.78`)

- Expected accepted tokens per verification step: **`3.522 tok/step`** · GPU Ridge Point: **`451.3 FLOPs/byte`**
- **`B = 1`:** **`2.817×` speedup** (`17.12 ms -> 6.08 ms`, verify AI = `12.4`)
- **`B = 32`:** **`2.784×` speedup** (`19.60 ms -> 7.04 ms`, verify AI = `341.8`)
- **`B = 64`:** **`2.255×` speedup** (`verify AI = 596.3 > ridge 451.3` — enters compute-bound decay)
- **`B = 128`:** `1.536×` · **`B = 256`:** `1.116×` · **Exact Crossover `B* = 345`** · **`B = 512`:** `0.887×` (slower than autoregressive)

### 4. Disaggregated Prefill–Decode Optimization (`20 RPS`, `4096 -> 512`, `TTFT <= 600 ms`, `TPOT <= 40 ms`)

- **Co-located Continuous Batching:** `34 GPUs` (`17` replicas × 2 H100s) — **`$2.9514 / 1M output tokens`**
- **Disaggregated Pool (`9P:4D`):** **`26 GPUs`** (`9` Prefill + `4` Decode replicas at `B = 84`) — **`$2.2569 / 1M output tokens`** (**`23.53%` GPU & cost savings**)

---

## CLI Quickstart

```bash
# Run full 4-pillar MLSys benchmark
roofline-llm benchmark

# Profile any model + GPU + TP + quantization deployment
roofline-llm profile --model llama-3.1-70b --gpu h100-sxm5 --tp 2 --quant FP8 --batch 16

# Compute EAGLE speculative decoding speedup and exact crossover batch B*
roofline-llm speculate --model llama-3.1-70b --gpu h100-sxm5 --tp 2 --quant FP8 --batch 1 --draft-k 5 --alpha 0.78

# Optimize disaggregated Prefill:Decode fleet ratio under strict latency SLAs
roofline-llm disaggregate --model llama-3.1-70b --gpu h100-sxm5 --tp 2 --quant FP8 --rps 20 --ttft-sla 600 --tpot-sla 40
```

---

## Architecture & Citation

See [ARCHITECTURE.md](ARCHITECTURE.md) for the roofline equations and disaggregation model, and [CITATION.cff](CITATION.cff) for citation metadata.

**Author:** Bilwasiva Basu Mallick — [Portfolio](https://bilwasiva.github.io/) · [System Architecture Spec](https://bilwasiva.github.io/projects/#spec=roofline-llm-oss) · [GitHub](https://github.com/Bilwasiva)
