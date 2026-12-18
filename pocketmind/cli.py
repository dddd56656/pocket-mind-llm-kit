"""Command-line interface for pocket-mind-llm-kit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .dataset_prep import PrepConfig, prepare_dataset
from .eval_harness import (
    evaluate_predictions,
    load_eval_cases,
    load_predictions,
    render_markdown_report,
    run_backend_predictions,
)
from .ollama_client import MockLLMClient, OllamaClient, OpenAICompatClient
from .vram_estimator import (
    MODEL_PRESETS,
    compare_methods,
    estimate_inference_vram,
    estimate_training_vram,
    format_comparison_markdown,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _build_client(backend: str, base_url: str | None, model: str | None, api_key: str):
    if backend == "mock":
        return MockLLMClient(model=model or "mock-pocket-mind-3b")
    if backend == "ollama":
        return OllamaClient(
            base_url=base_url or "http://127.0.0.1:11434",
            model=model or "pocket-mind:3b-q4",
        )
    if backend == "openai":
        return OpenAICompatClient(
            base_url=base_url or "http://127.0.0.1:8000/v1",
            model=model or "pocket-mind-3b",
            api_key=api_key,
        )
    raise ValueError(f"Unknown backend: {backend!r}")


def _cmd_prep(args: argparse.Namespace) -> int:
    cfg = PrepConfig(
        input_format=args.format,
        scrub_pii=not args.no_scrub_pii,
        dedup_exact=not args.no_dedup,
        dedup_near=not args.no_dedup,
        near_dup_threshold=args.near_dup_threshold,
        max_tokens=args.max_tokens,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    train, val, report = prepare_dataset(
        input_path=args.input,
        out_dir=args.out_dir,
        config=cfg,
        output_format=args.output_format,
    )
    del train, val
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _cmd_vram(args: argparse.Namespace) -> int:
    if args.compare:
        models = [m.strip() for m in args.models.split(",")] if args.models else list(MODEL_PRESETS)
        rows = compare_methods(
            models=models,
            context_len=args.context,
            batch_size=args.batch_size,
            lora_rank=args.rank,
            optimizer=args.optimizer,
            grad_checkpointing=not args.no_grad_ckpt,
        )
        if args.json:
            print(json.dumps([r.to_dict() for r in rows], ensure_ascii=False, indent=2))
        else:
            print(format_comparison_markdown(rows))
        return 0

    breakdown = estimate_training_vram(
        model=args.model,
        method=args.method,
        context_len=args.context,
        batch_size=args.batch_size,
        lora_rank=args.rank,
        optimizer=args.optimizer,
        grad_checkpointing=not args.no_grad_ckpt,
        double_quant=not args.no_double_quant,
    )
    if args.json:
        payload = breakdown.to_dict()
        if args.with_inference:
            payload["inference_q4_k_m"] = estimate_inference_vram(
                model=args.model, quant="q4_k_m", context_len=max(args.context, 4096)
            )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(
        f"# 显存预算：{breakdown.model_key} ({breakdown.reference_name}) "
        f"| `{breakdown.method}` | `{breakdown.optimizer}`"
    )
    print(
        f"- 配置: seq={breakdown.context_len}, bs={breakdown.batch_size}, "
        f"r={breakdown.lora_rank}, grad_ckpt={breakdown.grad_checkpointing}, "
        f"double_quant={breakdown.double_quant}"
    )
    print(f"- 可训练参数: {breakdown.trainable_params_m:.2f} M")
    print(f"- 底座权重: {breakdown.base_weights_gb:.3f} GiB")
    print(f"- 适配器权重: {breakdown.adapter_weights_gb:.3f} GiB")
    print(f"- 梯度: {breakdown.gradients_gb:.3f} GiB")
    print(f"- 优化器状态: {breakdown.optimizer_states_gb:.3f} GiB")
    print(f"- 激活值: {breakdown.activations_gb:.3f} GiB")
    print(f"- CUDA/分配器开销: {breakdown.cuda_overhead_gb:.3f} GiB")
    print(f"- 预计峰值总显存: {breakdown.total_gb:.2f} GiB")
    print(f"- 推荐显卡档位: {breakdown.recommended_gpu}")
    if args.with_inference:
        inf = estimate_inference_vram(
            model=args.model, quant="q4_k_m", context_len=max(args.context, 4096)
        )
        print(
            f"- Ollama Q4_K_M 推理参考 (ctx={inf['context_len']}): "
            f"{inf['total_gb']:.2f} GiB (权重 {inf['weights_gb']:.2f} + KV {inf['kv_cache_gb']:.2f}) "
            f"-> {inf['recommended_gpu']}"
        )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    cases = load_eval_cases(args.dataset)
    if args.predictions:
        preds = load_predictions(args.predictions)
        backend_label = "offline-jsonl"
        model_label = args.model or "saved-predictions"
    else:
        client = _build_client(args.backend, args.base_url, args.model, args.api_key)
        preds = run_backend_predictions(cases, client, temperature=0.0, max_tokens=args.max_tokens)
        backend_label = args.backend
        model_label = client.model

    report = evaluate_predictions(cases, preds, model_name=model_label, backend=backend_label)
    md = render_markdown_report(report)
    if args.report_out:
        out_path = Path(args.report_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
    print(md)
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    client = _build_client(args.backend, args.base_url, args.model, args.api_key)
    if args.prompt:
        resp = client.generate(
            prompt=args.prompt,
            system=args.system,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        print(resp.text)
        print(f"\n[backend={resp.backend} model={resp.model} latency={resp.latency_ms:.1f}ms]")
        return 0

    print(f"Pocket-Mind Chat ({args.backend} / {client.model}). 输入 'exit' 或 'quit' 退出。")
    history: list[dict[str, str]] = []
    if args.system:
        history.append({"role": "system", "content": args.system})
    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        history.append({"role": "user", "content": user_input})
        resp = client.chat(history, temperature=args.temperature, max_tokens=args.max_tokens)
        history.append({"role": "assistant", "content": resp.text})
        print(f"Bot> {resp.text} ({resp.latency_ms:.1f}ms)")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    root = _repo_root()
    data_dir = root / "data"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== [1/4] 数据清洗、PII 脱敏、去重与分层切分 ===")
    _, _, prep_report = prepare_dataset(
        input_path=data_dir / "sample_train.jsonl",
        out_dir=out_dir / "prep",
        config=PrepConfig(input_format="auto", val_ratio=0.25, seed=42),
    )
    print(
        f"原始行: {prep_report.raw_lines} | JSON损坏: {prep_report.invalid_json} | "
        f"Schema异常: {prep_report.invalid_schema} | 空样本: {prep_report.empty_dropped} | "
        f"精确去重: {prep_report.exact_duplicates} | 近似去重: {prep_report.near_duplicates}"
    )
    print(
        f"保留: {prep_report.kept_samples} (train={prep_report.train_count}, val={prep_report.val_count}) | "
        f"Token(min/avg/p95/max): {prep_report.token_min}/{prep_report.token_avg}/"
        f"{prep_report.token_p95}/{prep_report.token_max}"
    )
    print(f"PII 脱敏统计: {json.dumps(prep_report.pii_redactions, ensure_ascii=False)}")

    _, _, sg_report = prepare_dataset(
        input_path=data_dir / "sample_sharegpt.jsonl",
        out_dir=out_dir / "prep_sharegpt",
        config=PrepConfig(input_format="sharegpt", val_ratio=0.25, seed=42),
    )
    print(
        f"ShareGPT 样本验证: 原始 {sg_report.raw_lines} -> 保留 {sg_report.kept_samples} "
        f"| PII: {json.dumps(sg_report.pii_redactions, ensure_ascii=False)}"
    )

    print("\n=== [2/4] 显存预算对比 (seq=2048, bs=2, r=16, paged_8bit, grad_ckpt=True) ===")
    rows = compare_methods(
        models=["1B", "3B", "7B", "8B", "14B", "32B"],
        context_len=2048,
        batch_size=2,
        lora_rank=16,
        optimizer="paged_8bit",
        grad_checkpointing=True,
    )
    print(format_comparison_markdown(rows))

    inf_3b = estimate_inference_vram("3B", quant="q4_k_m", context_len=4096)
    inf_8b = estimate_inference_vram("8B", quant="q4_k_m", context_len=4096)
    print(
        f"Ollama 推理参考 (Q4_K_M, ctx=4096): 3B={inf_3b['total_gb']:.2f} GiB ({inf_3b['recommended_gpu']}) | "
        f"8B={inf_8b['total_gb']:.2f} GiB ({inf_8b['recommended_gpu']})"
    )

    print("\n=== [3/4] 离线评测 Harness (Mock 后端，零外部依赖) ===")
    cases = load_eval_cases(data_dir / "sample_eval.jsonl")
    mock = MockLLMClient(model="mock-pocket-mind-3b")
    preds = run_backend_predictions(cases, mock)
    eval_report = evaluate_predictions(cases, preds, model_name=mock.model, backend="mock")
    report_md = render_markdown_report(eval_report)
    report_path = out_dir / "eval_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(report_md)

    print("=== [4/4] 离线对话客户端自检 (Mock -> 实机可切 --backend ollama) ===")
    resp = mock.chat(
        [
            {"role": "system", "content": "你是本地隐私助手"},
            {"role": "user", "content": "简述 QLoRA 为什么省显存？"},
        ]
    )
    print(f"Bot> {resp.text} [backend={resp.backend}, latency={resp.latency_ms:.1f}ms]")
    print(f"\nDemo 产物已写入: {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pocketmind",
        description="Pocket-Mind: 本地化隐私小模型数据清洗、显存预算、评测与推理工具包",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prep", help="校验、脱敏、去重并切分 Alpaca/ShareGPT JSONL")
    p_prep.add_argument("--input", required=True, help="输入 JSONL 路径")
    p_prep.add_argument("--format", default="auto", choices=["auto", "alpaca", "sharegpt"])
    p_prep.add_argument("--output-format", default="alpaca", choices=["alpaca", "sharegpt"])
    p_prep.add_argument("--out-dir", default="outputs/prep", help="输出目录")
    p_prep.add_argument("--val-ratio", type=float, default=0.2)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--max-tokens", type=int, default=2048)
    p_prep.add_argument("--near-dup-threshold", type=float, default=0.85)
    p_prep.add_argument("--no-scrub-pii", action="store_true")
    p_prep.add_argument("--no-dedup", action="store_true")
    p_prep.set_defaults(func=_cmd_prep)

    p_vram = sub.add_parser("vram", help="计算 Full/LoRA/QLoRA 训练与推理显存预算")
    p_vram.add_argument("--model", default="3B", help="预设(1B/3B/7B/8B/14B/32B)或自定义如 7.5B")
    p_vram.add_argument("--models", default="", help="--compare 模式下逗号分隔模型列表")
    p_vram.add_argument("--compare", action="store_true", help="对比全部三种训练方式")
    p_vram.add_argument(
        "--method", default="qlora_4bit", choices=["full_fp16", "lora_fp16", "qlora_4bit"]
    )
    p_vram.add_argument("--optimizer", default="paged_8bit", choices=["adamw", "paged_8bit"])
    p_vram.add_argument("--context", type=int, default=2048)
    p_vram.add_argument("--batch-size", type=int, default=2)
    p_vram.add_argument("--rank", type=int, default=16)
    p_vram.add_argument("--no-grad-ckpt", action="store_true")
    p_vram.add_argument("--no-double-quant", action="store_true")
    p_vram.add_argument("--with-inference", action="store_true")
    p_vram.add_argument("--json", action="store_true")
    p_vram.set_defaults(func=_cmd_vram)

    p_eval = sub.add_parser("eval", help="运行离线评测并生成 Markdown 报告")
    p_eval.add_argument("--dataset", required=True, help="参考集 JSONL 路径")
    p_eval.add_argument("--predictions", default="", help="已保存模型输出 JSONL（留空则调用后端）")
    p_eval.add_argument("--backend", default="mock", choices=["mock", "ollama", "openai"])
    p_eval.add_argument("--base-url", default=None)
    p_eval.add_argument("--model", default=None)
    p_eval.add_argument("--api-key", default="EMPTY")
    p_eval.add_argument("--max-tokens", type=int, default=512)
    p_eval.add_argument("--report-out", default="")
    p_eval.set_defaults(func=_cmd_eval)

    p_chat = sub.add_parser("chat", help="调用本地 Ollama / OpenAI 兼容端点或离线 Mock 对话")
    p_chat.add_argument("--backend", default="mock", choices=["mock", "ollama", "openai"])
    p_chat.add_argument("--base-url", default=None)
    p_chat.add_argument("--model", default=None)
    p_chat.add_argument("--api-key", default="EMPTY")
    p_chat.add_argument("--system", default="你是运行在本地设备上的隐私优先中文助手。")
    p_chat.add_argument("--prompt", default="", help="单轮提问（留空进入交互模式）")
    p_chat.add_argument("--temperature", type=float, default=0.2)
    p_chat.add_argument("--max-tokens", type=int, default=512)
    p_chat.set_defaults(func=_cmd_chat)

    p_demo = sub.add_parser("demo", help="一键运行端到端离线演示（零外部依赖）")
    p_demo.add_argument("--out-dir", default=".demo_out")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
