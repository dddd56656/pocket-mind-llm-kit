"""pocket-mind-llm-kit: Pure-stdlib toolkit for local privacy LLM fine-tuning."""

from .dataset_prep import (
    NormalizedSample,
    PrepConfig,
    PrepReport,
    estimate_tokens,
    prepare_dataset,
    scrub_pii,
)
from .eval_harness import (
    EvalCase,
    EvalReport,
    evaluate_predictions,
    exact_match,
    render_markdown_report,
    rouge_l_f1,
    token_f1,
    validate_json_output,
)
from .ollama_client import (
    LLMClientError,
    LLMResponse,
    MockLLMClient,
    OllamaClient,
    OpenAICompatClient,
)
from .vram_estimator import (
    MODEL_PRESETS,
    VRAMBreakdown,
    compare_methods,
    estimate_inference_vram,
    estimate_training_vram,
    parse_params_b,
    recommend_gpu_tier,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "MODEL_PRESETS",
    "NormalizedSample",
    "PrepConfig",
    "PrepReport",
    "VRAMBreakdown",
    "EvalCase",
    "EvalReport",
    "LLMClientError",
    "LLMResponse",
    "OllamaClient",
    "OpenAICompatClient",
    "MockLLMClient",
    "estimate_tokens",
    "scrub_pii",
    "prepare_dataset",
    "parse_params_b",
    "recommend_gpu_tier",
    "estimate_training_vram",
    "estimate_inference_vram",
    "compare_methods",
    "token_f1",
    "rouge_l_f1",
    "exact_match",
    "validate_json_output",
    "evaluate_predictions",
    "render_markdown_report",
]
