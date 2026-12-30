"""Verified LLM architecture catalog (Dense, GQA, MoE, and DeepSeek MLA latent KV cache)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    """Architectural parameters required for exact FLOPs, weight footprint, and KV-cache sizing."""

    name: str
    total_params_b: float
    active_params_b: float  # Equal to total_params_b for dense models; active routed params for MoE
    num_layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    max_context: int
    is_moe: bool = False
    mla_kv_latent_dim: int | None = None  # If set (DeepSeek MLA), caches compressed latent + RoPE dim per layer

    def kv_elements_per_token(self) -> int:
        """Total scalar elements stored in KV cache per token across all layers."""
        if self.mla_kv_latent_dim is not None:
            return self.num_layers * self.mla_kv_latent_dim
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim

    def kv_bytes_per_token(self, kv_dtype_bytes: float = 2.0) -> float:
        """Memory footprint in bytes for one token across all layers."""
        return self.kv_elements_per_token() * kv_dtype_bytes

    def weight_gb(self, weight_bytes_per_param: float = 2.0) -> float:
        """Total static weight memory in GiB/GB (decimal 1e9 bytes) stored in HBM."""
        return self.total_params_b * weight_bytes_per_param

    def active_weight_bytes(self, weight_bytes_per_param: float = 2.0) -> float:
        """Active weight bytes read from HBM per decode forward pass."""
        return self.active_params_b * 1e9 * weight_bytes_per_param


MODEL_CATALOG: dict[str, ModelSpec] = {
    "llama-3.1-8b": ModelSpec(
        name="Llama-3.1-8B",
        total_params_b=8.03,
        active_params_b=8.03,
        num_layers=32,
        hidden_size=4096,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        max_context=131072,
    ),
    "gemma-3-27b": ModelSpec(
        name="Gemma-3-27B",
        total_params_b=27.4,
        active_params_b=27.4,
        num_layers=62,
        hidden_size=5376,
        num_heads=32,
        num_kv_heads=16,
        head_dim=128,
        max_context=131072,
    ),
    "qwen-2.5-32b": ModelSpec(
        name="Qwen-2.5-32B",
        total_params_b=32.5,
        active_params_b=32.5,
        num_layers=64,
        hidden_size=5120,
        num_heads=40,
        num_kv_heads=8,
        head_dim=128,
        max_context=131072,
    ),
    "mixtral-8x7b": ModelSpec(
        name="Mixtral-8x7B (MoE)",
        total_params_b=46.7,
        active_params_b=12.9,
        num_layers=32,
        hidden_size=4096,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        max_context=32768,
        is_moe=True,
    ),
    "llama-3.1-70b": ModelSpec(
        name="Llama-3.1-70B",
        total_params_b=70.6,
        active_params_b=70.6,
        num_layers=80,
        hidden_size=8192,
        num_heads=64,
        num_kv_heads=8,
        head_dim=128,
        max_context=131072,
    ),
    "llama-3.1-405b": ModelSpec(
        name="Llama-3.1-405B",
        total_params_b=405.0,
        active_params_b=405.0,
        num_layers=126,
        hidden_size=16384,
        num_heads=128,
        num_kv_heads=8,
        head_dim=128,
        max_context=131072,
    ),
    "deepseek-v3-671b": ModelSpec(
        name="DeepSeek-V3-671B (MoE+MLA)",
        total_params_b=671.0,
        active_params_b=37.0,
        num_layers=61,
        hidden_size=7168,
        num_heads=128,
        num_kv_heads=128,
        head_dim=128,
        max_context=131072,
        is_moe=True,
        mla_kv_latent_dim=576,  # 512 compressed KV latent + 64 decoupled RoPE key
    ),
}


def get_model(key: str) -> ModelSpec:
    norm = key.lower().strip()
    if norm not in MODEL_CATALOG:
        choices = ", ".join(sorted(MODEL_CATALOG.keys()))
        raise KeyError(f"Unknown model '{key}'. Available models: {choices}")
    return MODEL_CATALOG[norm]
