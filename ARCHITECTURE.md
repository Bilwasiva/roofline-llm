# RooflineLLM Architecture

RooflineLLM models LLM inference from first-principles hardware physics—replacing guesswork GPU capacity spreadsheets with deterministic roofline equations, KV-cache accounting, NVLink communication models, speculative decoding saturation curves, and SLA-constrained fleet disaggregation.

## Physics & Cost Pipeline

```text
ModelSpec (Dense / GQA / MoE / DeepSeek MLA) + GPUSpec (H100 / H200 / B200 / A100 / L40S / RTX 4090 / Orin)
        │
        ▼
[1] HBM Memory Budget & KV-Cache Sizer (`models.py`, `simulator.py`)
        ├── Exact weight sharding across TP GPUs under FP16 / FP8 / W4A16 / W4A8
        ├── GQA KV sharding (`min(TP, num_kv_heads)`) & DeepSeek MLA compressed latent cache (576 dim/layer)
        └── Computes exact `max_safe_batch_size` before OOM under configurable HBM headroom
        │
        ▼
[2] Dual-Phase Roofline Kernel (`simulator.py`)
        ├── Prefill: FLOPs = 2·P_active·B·L_in + 4·L·B·L_in²·d_model  -> Compute-bound TTFT
        ├── Decode:  Bytes = ActiveWeights(MoE union) + B·L_mid·KV_bytes -> Memory-BW-bound TPOT
        └── Interconnect: Ring All-Reduce (2 collectives/layer) over NVLink / PCIe bandwidth + sync latency
        │
        ▼
[3] Speculative Decoding / EAGLE Saturation (`speculation.py`)
        ├── E[tau] = (1 - alpha^(K+1)) / (1 - alpha) accepted tokens per verification pass
        ├── Verifies K+1 tokens in 1 weight read -> lifts decode arithmetic intensity by ~(K+1)x
        └── Solves exact batch crossover B* where verification crosses the GPU ridge point into compute-bound saturation
        │
        ▼
[4] Disaggregated Prefill-Decode Fleet Optimizer (`simulator.py`)
        └── Separates prefill replicas (TTFT-constrained) from decode replicas (TPOT- & HBM-constrained)
            to output optimal N_P : N_D pool ratios, GPU savings %, and $/1M output tokens
```
