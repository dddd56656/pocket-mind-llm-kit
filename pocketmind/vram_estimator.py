"""First-principles GPU VRAM estimator for LLM fine-tuning and local inference.

Compares Full FP16 (mixed-precision AMP), LoRA FP16, and QLoRA 4-bit (NF4)
across 1B/3B/7B/8B/14B/32B open-weight model presets using GiB (1024**3 bytes)
so numbers align directly with ``nvidia-smi``.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any

GIB = 1024**3


@dataclass(frozen=True)
class ModelSpec:
    """Simplified Transformer architecture specs for VRAM estimation."""

    key: str
    reference_name: str
    params_b: float
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    intermediate_size: int
    vocab_size: int = 128256


MODEL_PRESETS: dict[str, ModelSpec] = {
    "1B": ModelSpec(
        key="1B",
        reference_name="Llama-3.2-1B-Instruct",
        params_b=1.24,
        num_layers=16,
        hidden_size=2048,
        num_attention_heads=32,
        num_kv_heads=8,
        intermediate_size=8192,
        vocab_size=128256,
    ),
    "3B": ModelSpec(
        key="3B",
        reference_name="Llama-3.2-3B-Instruct",
        params_b=3.21,
        num_layers=28,
        hidden_size=3072,
        num_attention_heads=24,
        num_kv_heads=8,
        intermediate_size=8192,
        vocab_size=128256,
    ),
    "7B": ModelSpec(
        key="7B",
        reference_name="Qwen2.5-7B-Instruct",
        params_b=7.62,
        num_layers=28,
        hidden_size=3584,
        num_attention_heads=28,
        num_kv_heads=4,
        intermediate_size=18944,
        vocab_size=152064,
    ),
    "8B": ModelSpec(
        key="8B",
        reference_name="Llama-3.1-8B / DeepSeek-R1-Distill-8B",
        params_b=8.03,
        num_layers=32,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        intermediate_size=14336,
        vocab_size=128256,
    ),
    "14B": ModelSpec(
        key="14B",
        reference_name="Qwen2.5-14B-Instruct",
        params_b=14.77,
        num_layers=48,
        hidden_size=5120,
        num_attention_heads=40,
        num_kv_heads=8,
        intermediate_size=13824,
        vocab_size=152064,
    ),
    "32B": ModelSpec(
        key="32B",
        reference_name="Qwen2.5-32B-Instruct",
        params_b=32.76,
        num_layers=64,
        hidden_size=5120,
        num_attention_heads=40,
        num_kv_heads=8,
        intermediate_size=27648,
        vocab_size=152064,
    ),
}

GPU_TIERS: tuple[tuple[str, float], ...] = (
    ("消费级 6GB (RTX 3060 Laptop / 4050)", 6.0),
    ("消费级 8GB (RTX 4060 / 3070)", 8.0),
    ("RTX 3060 12GB", 12.0),
    ("T4 16GB / RTX 4060 Ti 16GB", 16.0),
    ("RTX 4090 24GB / A10G 24GB", 24.0),
    ("A100 40GB", 40.0),
    ("A100 / H100 80GB", 80.0),
    ("2×80GB 多卡 (160GB)", 160.0),
    ("4×80GB+ 多卡集群 (320GB+)", 320.0),
)

VALID_METHODS = ("full_fp16", "lora_fp16", "qlora_4bit")
VALID_OPTIMIZERS = ("adamw", "paged_8bit")


@dataclass(frozen=True)
class VRAMBreakdown:
    """Detailed GPU memory estimate in GiB."""

    model_key: str
    reference_name: str
    params_b: float
    method: str
    optimizer: str
    context_len: int
    batch_size: int
    lora_rank: int
    grad_checkpointing: bool
    double_quant: bool
    trainable_params_m: float
    base_weights_gb: float
    adapter_weights_gb: float
    gradients_gb: float
    optimizer_states_gb: float
    activations_gb: float
    cuda_overhead_gb: float
    total_gb: float
    recommended_gpu: str
    fits_3060_12g: bool
    fits_t4_16g: bool
    fits_4090_24g: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_params_b(model: str | float | int) -> ModelSpec:
    """Resolve a preset key (e.g. ``'3B'``) or custom size (e.g. ``'7.5B'`` / ``3.2``)."""
    if isinstance(model, (int, float)):
        params_b = float(model)
        if params_b <= 0:
            raise ValueError("Model parameter size must be > 0")
        return _interpolate_spec(params_b)

    raw = str(model).strip().upper()
    if raw in MODEL_PRESETS:
        return MODEL_PRESETS[raw]
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*B?", raw)
    if not match:
        choices = ", ".join(MODEL_PRESETS)
        raise ValueError(f"Unknown model {model!r}; expected preset ({choices}) or e.g. '7.5B'")
    params_b = float(match.group(1))
    if params_b <= 0:
        raise ValueError("Model parameter size must be > 0")
    return _interpolate_spec(params_b)


def _interpolate_spec(params_b: float) -> ModelSpec:
    nearest = min(MODEL_PRESETS.values(), key=lambda s: abs(s.params_b - params_b))
    scale = (params_b / nearest.params_b) ** (1.0 / 3.0)
    hidden = max(512, int(round((nearest.hidden_size * scale) / 128)) * 128)
    layers = max(8, int(round(nearest.num_layers * scale)))
    inter = max(hidden * 2, int(round((nearest.intermediate_size * scale) / 128)) * 128)
    heads = max(8, hidden // 128)
    kv_heads = max(2, min(heads, nearest.num_kv_heads))
    label = f"{params_b:g}B"
    return ModelSpec(
        key=label,
        reference_name=f"Custom-{label} (scaled from {nearest.key})",
        params_b=params_b,
        num_layers=layers,
        hidden_size=hidden,
        num_attention_heads=heads,
        num_kv_heads=kv_heads,
        intermediate_size=inter,
        vocab_size=nearest.vocab_size,
    )


def recommend_gpu_tier(total_gb: float, headroom_ratio: float = 0.90) -> str:
    """Recommend the smallest practical GPU tier keeping >=10% safety headroom."""
    for label, capacity_gb in GPU_TIERS:
        if total_gb <= capacity_gb * headroom_ratio:
            return label
    return f"多卡集群（预计需求 {total_gb:.1f} GiB）"


def _compute_lora_params(spec: ModelSpec, rank: int, target_all_linear: bool = True) -> int:
    if rank <= 0:
        raise ValueError("lora_rank must be > 0")
    d = spec.hidden_size
    head_dim = d // spec.num_attention_heads
    d_kv = spec.num_kv_heads * head_dim
    # q, k, v, o projections per layer
    per_layer = rank * (d + d) + rank * (d + d_kv) + rank * (d + d_kv) + rank * (d + d)
    if target_all_linear:
        # gate, up, down SwiGLU MLP projections per layer
        per_layer += rank * (d + spec.intermediate_size) * 3
    return spec.num_layers * per_layer


def _bytes_per_nf4_param(double_quant: bool) -> float:
    # 4-bit weights (0.5 byte/param) + blocksize-64 quantization metadata.
    # Single quant: FP16 absmax -> 2 / 64 = 0.03125 bytes/param.
    # Double quant: 8-bit absmax + FP32 scale per 256 blocks -> ~0.01587 bytes/param.
    if double_quant:
        return 0.5 + (1.0 / 64.0) + (4.0 / (64.0 * 256.0))
    return 0.5 + (2.0 / 64.0)


def estimate_training_vram(
    model: str | float | int = "3B",
    method: str = "qlora_4bit",
    context_len: int = 2048,
    batch_size: int = 2,
    lora_rank: int = 16,
    optimizer: str = "paged_8bit",
    grad_checkpointing: bool = True,
    double_quant: bool = True,
    target_all_linear: bool = True,
) -> VRAMBreakdown:
    """Estimate training VRAM (GiB) from first-principles memory accounting."""
    if method not in VALID_METHODS:
        raise ValueError(f"method must be one of {VALID_METHODS}, got {method!r}")
    if optimizer not in VALID_OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {VALID_OPTIMIZERS}, got {optimizer!r}")
    if context_len <= 0:
        raise ValueError("context_len must be > 0")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    spec = parse_params_b(model)
    total_params = spec.params_b * 1e9

    if method == "full_fp16":
        trainable_params = total_params
        base_bytes = total_params * 2.0
        adapter_bytes = 0.0
        grad_bytes = trainable_params * 2.0  # FP16 gradients under AMP
        # Standard AMP AdamW keeps FP32 master weights (4B) + m (4B) + v (4B) = 12B/param.
        # 8-bit AdamW keeps FP32 master weights (4B) + 8-bit m/v (2B) = 6B/param.
        opt_bytes_per_param = 12.0 if optimizer == "adamw" else 6.0
        opt_bytes = trainable_params * opt_bytes_per_param
        effective_rank = 0
    elif method == "lora_fp16":
        trainable_params = float(_compute_lora_params(spec, lora_rank, target_all_linear))
        base_bytes = total_params * 2.0
        adapter_bytes = trainable_params * 2.0
        grad_bytes = trainable_params * 2.0
        opt_bytes_per_param = 8.0 if optimizer == "adamw" else 2.0
        opt_bytes = trainable_params * opt_bytes_per_param
        effective_rank = lora_rank
    else:  # qlora_4bit
        trainable_params = float(_compute_lora_params(spec, lora_rank, target_all_linear))
        # Norms/embeddings remain ~1.5-2% unquantized in practice; account slightly higher
        # via quantization overhead + small FP16 norm reserve while staying strictly monotonic.
        base_bytes = total_params * _bytes_per_nf4_param(double_quant=double_quant)
        adapter_bytes = trainable_params * 2.0
        grad_bytes = trainable_params * 2.0
        opt_bytes_per_param = 8.0 if optimizer == "adamw" else 2.0
        opt_bytes = trainable_params * opt_bytes_per_param
        effective_rank = lora_rank

    # Activations (SDPA/FlashAttention-aware: avoids materializing full s^2 matrix).
    # Without checkpointing: store attention + SwiGLU MLP intermediates in FP16.
    # With checkpointing: keep only layer input hidden states + one recomputed layer buffer.
    d = spec.hidden_size
    d_ff = spec.intermediate_size
    per_layer_full_act = batch_size * context_len * (16 * d + 6 * d_ff) * 2.0
    if grad_checkpointing:
        ckpt_saved = batch_size * context_len * d * 2.0 * spec.num_layers
        act_bytes = ckpt_saved + per_layer_full_act
    else:
        act_bytes = per_layer_full_act * spec.num_layers

    # Logits memory for the active chunk (kept modest via standard fused CE assumption)
    logits_bytes = batch_size * min(context_len, 512) * spec.vocab_size * 2.0 * 0.25
    act_bytes += logits_bytes

    # CUDA context + PyTorch caching allocator baseline (scales gently with model size).
    cuda_overhead_gb = 0.85 + 0.015 * spec.params_b
    subtotal_gb = (base_bytes + adapter_bytes + grad_bytes + opt_bytes + act_bytes) / GIB
    total_gb = subtotal_gb + cuda_overhead_gb

    return VRAMBreakdown(
        model_key=spec.key,
        reference_name=spec.reference_name,
        params_b=round(spec.params_b, 2),
        method=method,
        optimizer=optimizer,
        context_len=context_len,
        batch_size=batch_size,
        lora_rank=effective_rank,
        grad_checkpointing=grad_checkpointing,
        double_quant=double_quant if method == "qlora_4bit" else False,
        trainable_params_m=round(trainable_params / 1e6, 2),
        base_weights_gb=round(base_bytes / GIB, 3),
        adapter_weights_gb=round(adapter_bytes / GIB, 3),
        gradients_gb=round(grad_bytes / GIB, 3),
        optimizer_states_gb=round(opt_bytes / GIB, 3),
        activations_gb=round(act_bytes / GIB, 3),
        cuda_overhead_gb=round(cuda_overhead_gb, 3),
        total_gb=round(total_gb, 2),
        recommended_gpu=recommend_gpu_tier(total_gb),
        fits_3060_12g=total_gb <= math.floor(12.0 * 0.90 * 100) / 100,
        fits_t4_16g=total_gb <= math.floor(16.0 * 0.90 * 100) / 100,
        fits_4090_24g=total_gb <= math.floor(24.0 * 0.90 * 100) / 100,
    )


def estimate_inference_vram(
    model: str | float | int = "3B",
    quant: str = "q4_k_m",
    context_len: int = 4096,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Estimate local Ollama/llama.cpp inference VRAM (weights + KV cache)."""
    bytes_per_param_map = {
        "fp16": 2.0,
        "q8_0": 1.06,
        "q5_k_m": 0.72,
        "q4_k_m": 0.59,
    }
    key = quant.lower()
    if key not in bytes_per_param_map:
        raise ValueError(f"Unsupported quant {quant!r}; choose {list(bytes_per_param_map)}")
    spec = parse_params_b(model)
    weights_gb = (spec.params_b * 1e9 * bytes_per_param_map[key]) / GIB
    head_dim = spec.hidden_size // spec.num_attention_heads
    # KV cache (K + V) in FP16 across all layers
    kv_bytes = 2 * spec.num_layers * spec.num_kv_heads * head_dim * context_len * batch_size * 2
    kv_gb = kv_bytes / GIB
    overhead_gb = 0.45
    total_gb = weights_gb + kv_gb + overhead_gb
    return {
        "model_key": spec.key,
        "quant": key,
        "context_len": context_len,
        "batch_size": batch_size,
        "weights_gb": round(weights_gb, 2),
        "kv_cache_gb": round(kv_gb, 2),
        "overhead_gb": overhead_gb,
        "total_gb": round(total_gb, 2),
        "recommended_gpu": recommend_gpu_tier(total_gb),
    }


def compare_methods(
    models: list[str] | None = None,
    context_len: int = 2048,
    batch_size: int = 2,
    lora_rank: int = 16,
    optimizer: str = "paged_8bit",
    grad_checkpointing: bool = True,
) -> list[VRAMBreakdown]:
    """Compare Full FP16, LoRA FP16, and QLoRA 4-bit across model sizes."""
    targets = models or list(MODEL_PRESETS.keys())
    results: list[VRAMBreakdown] = []
    for model_key in targets:
        for method in VALID_METHODS:
            results.append(
                estimate_training_vram(
                    model=model_key,
                    method=method,
                    context_len=context_len,
                    batch_size=batch_size,
                    lora_rank=lora_rank,
                    optimizer=optimizer,
                    grad_checkpointing=grad_checkpointing,
                )
            )
    return results


def format_comparison_markdown(rows: list[VRAMBreakdown]) -> str:
    """Render a compact Markdown comparison table."""
    lines = [
        "| 模型 | 方法 | 优化器 | 权重 (GiB) | 梯度+适配器 (GiB) | 优化器 (GiB) | 激活 (GiB) | 总计 (GiB) | 推荐显卡 |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.model_key} | `{r.method}` | `{r.optimizer}` | {r.base_weights_gb:.2f} "
            f"| {r.gradients_gb + r.adapter_weights_gb:.2f} | {r.optimizer_states_gb:.2f} "
            f"| {r.activations_gb:.2f} | **{r.total_gb:.2f}** | {r.recommended_gpu} |"
        )
    return "\n".join(lines)
