"""RooflineLLM: First-principles GPU roofline, KV-cache, speculative decoding, and disaggregated serving simulator."""

from .benchmark import run_benchmark
from .hardware import GPU_CATALOG, GPUSpec, get_gpu
from .models import MODEL_CATALOG, ModelSpec, get_model
from .simulator import (
    DisaggregatedFleetPlan,
    QUANT_PROFILES,
    QuantProfile,
    ServingProfile,
    get_quant,
    optimize_disaggregated_fleet,
    simulate_serving,
)
from .speculation import (
    SpeculativeResult,
    expected_accepted_tokens,
    find_speculation_batch_crossover,
    simulate_speculative_decoding,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "DisaggregatedFleetPlan",
    "GPU_CATALOG",
    "GPUSpec",
    "MODEL_CATALOG",
    "ModelSpec",
    "QUANT_PROFILES",
    "QuantProfile",
    "ServingProfile",
    "SpeculativeResult",
    "expected_accepted_tokens",
    "find_speculation_batch_crossover",
    "get_gpu",
    "get_model",
    "get_quant",
    "optimize_disaggregated_fleet",
    "run_benchmark",
    "simulate_serving",
    "simulate_speculative_decoding",
]
