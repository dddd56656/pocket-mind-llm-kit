"""Comprehensive unit and integration tests for pocket-mind-llm-kit.

Compatible with both ``python -m unittest discover -s tests -v`` and ``pytest``.
"""

from __future__ import annotations

import ast
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pocketmind.cli import main as cli_main
from pocketmind.dataset_prep import (
    PrepConfig,
    detect_and_parse_record,
    estimate_tokens,
    prepare_dataset,
    scrub_pii,
    stratified_split,
)
from pocketmind.eval_harness import (
    EvalCase,
    evaluate_predictions,
    exact_match,
    load_eval_cases,
    render_markdown_report,
    rouge_l_f1,
    token_f1,
    validate_json_output,
)
from pocketmind.ollama_client import (
    LLMClientError,
    MockLLMClient,
    OllamaClient,
    OpenAICompatClient,
)
from pocketmind.vram_estimator import (
    MODEL_PRESETS,
    compare_methods,
    estimate_inference_vram,
    estimate_training_vram,
    parse_params_b,
    recommend_gpu_tier,
)


class DatasetPrepTests(unittest.TestCase):
    def test_pii_scrubber_masks_sensitive_fields_and_preserves_benign_numbers(self) -> None:
        raw = (
            "联系人张工，手机13800138000，备用 +86 139-1234-5678，"
            "邮箱alice@example.com，身份证11010119900101123X，"
            "银行卡 6222 0210 0111 2222 333。年份2026，端口11434，版本3.2。"
        )
        cleaned, counts = scrub_pii(raw)
        self.assertNotIn("13800138000", cleaned)
        self.assertNotIn("139-1234-5678", cleaned)
        self.assertNotIn("alice@example.com", cleaned)
        self.assertNotIn("11010119900101123X", cleaned)
        self.assertNotIn("6222 0210 0111 2222 333", cleaned)
        self.assertIn("[PHONE]", cleaned)
        self.assertIn("[EMAIL]", cleaned)
        self.assertIn("[ID_CARD]", cleaned)
        self.assertIn("[BANK_CARD]", cleaned)
        self.assertIn("2026", cleaned)
        self.assertIn("11434", cleaned)
        self.assertIn("3.2", cleaned)
        self.assertEqual(counts["phone"], 2)
        self.assertEqual(counts["email"], 1)
        self.assertEqual(counts["id_card"], 1)
        self.assertEqual(counts["bank_card"], 1)

    def test_estimate_tokens_bilingual_and_monotonic(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)
        en = estimate_tokens("hello world")
        zh = estimate_tokens("你好世界，欢迎使用本地模型")
        zh_longer = estimate_tokens("你好世界，欢迎使用本地模型，并且确保所有隐私数据留在本地设备。")
        self.assertGreater(en, 0)
        self.assertGreater(zh, 0)
        self.assertGreater(zh_longer, zh)

    def test_parse_alpaca_and_sharegpt(self) -> None:
        alpaca, status = detect_and_parse_record(
            {"instruction": "解释 QLoRA", "input": "", "output": "4-bit 低秩微调。"}
        )
        self.assertEqual(status, "ok")
        assert alpaca is not None
        self.assertEqual(alpaca.source_format, "alpaca")

        sharegpt, status2 = detect_and_parse_record(
            {
                "conversations": [
                    {"from": "system", "value": "本地助手"},
                    {"from": "human", "value": "你好"},
                    {"from": "gpt", "value": "你好，请问有什么可以帮您？"},
                ]
            }
        )
        self.assertEqual(status2, "ok")
        assert sharegpt is not None
        self.assertEqual(sharegpt.source_format, "sharegpt")
        self.assertEqual(len(sharegpt.messages), 3)

        bad, status3 = detect_and_parse_record({"foo": "bar"})
        self.assertIsNone(bad)
        self.assertEqual(status3, "invalid_schema")

    def test_prepare_dataset_dedup_pii_validation_and_split(self) -> None:
        sample_path = REPO_ROOT / "data" / "sample_train.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "prep"
            train, val, report = prepare_dataset(
                input_path=sample_path,
                out_dir=out_dir,
                config=PrepConfig(val_ratio=0.25, seed=42),
            )
            self.assertEqual(report.raw_lines, 17)
            self.assertEqual(report.invalid_json, 1)
            self.assertEqual(report.invalid_schema, 1)
            self.assertEqual(report.empty_dropped, 1)
            self.assertEqual(report.exact_duplicates, 1)
            self.assertEqual(report.near_duplicates, 1)
            self.assertEqual(report.kept_samples, 12)
            self.assertEqual(report.train_count + report.val_count, report.kept_samples)
            self.assertGreater(report.val_count, 0)
            self.assertEqual(len(train), report.train_count)
            self.assertEqual(len(val), report.val_count)
            # Ensure PII was scrubbed from every saved output record
            for file_name in ("train.jsonl", "val.jsonl"):
                text = (out_dir / file_name).read_text(encoding="utf-8")
                self.assertNotIn("13800138000", text)
                self.assertNotIn("alice@example.com", text)
                self.assertNotIn("110101199001011234", text)
                self.assertNotIn("6222 0210 0111 2222 333", text)
            self.assertTrue((out_dir / "prep_report.json").exists())

            # Determinism check with the same seed
            train2, val2, _ = prepare_dataset(
                input_path=sample_path,
                out_dir=None,
                config=PrepConfig(val_ratio=0.25, seed=42),
            )
            self.assertEqual(
                [s.instruction for s in train], [s.instruction for s in train2]
            )
            self.assertEqual(
                [s.instruction for s in val], [s.instruction for s in val2]
            )

    def test_stratified_split_preserves_categories_and_no_leakage(self) -> None:
        sample_path = REPO_ROOT / "data" / "sample_train.jsonl"
        train, val, _ = prepare_dataset(sample_path, config=PrepConfig(val_ratio=0.25, seed=7))
        train_cats = {s.category for s in train}
        val_cats = {s.category for s in val}
        self.assertTrue(val_cats.issubset(train_cats))
        train_keys = {(s.instruction, s.input, s.output) for s in train}
        val_keys = {(s.instruction, s.input, s.output) for s in val}
        self.assertEqual(len(train_keys & val_keys), 0)

        # Zero val_ratio puts everything in train
        t_all, v_empty = stratified_split(train, val_ratio=0.0, seed=1)
        self.assertEqual(len(t_all), len(train))
        self.assertEqual(v_empty, [])


class VRAMEstimatorTests(unittest.TestCase):
    def test_qlora_lt_lora_lt_full_across_all_presets(self) -> None:
        for key in MODEL_PRESETS:
            qlora = estimate_training_vram(key, method="qlora_4bit")
            lora = estimate_training_vram(key, method="lora_fp16")
            full = estimate_training_vram(key, method="full_fp16")
            self.assertLess(qlora.total_gb, lora.total_gb, f"Failed for {key}")
            self.assertLess(lora.total_gb, full.total_gb, f"Failed for {key}")

    def test_strict_monotonicity_across_hyperparameters(self) -> None:
        # Model size monotonicity
        sizes = ["1B", "3B", "7B", "8B", "14B", "32B"]
        totals = [estimate_training_vram(s, method="qlora_4bit").total_gb for s in sizes]
        self.assertEqual(totals, sorted(totals))
        self.assertEqual(len(set(totals)), len(totals))

        # Context length monotonicity
        c1 = estimate_training_vram("3B", context_len=512).total_gb
        c2 = estimate_training_vram("3B", context_len=2048).total_gb
        c3 = estimate_training_vram("3B", context_len=8192).total_gb
        self.assertLess(c1, c2)
        self.assertLess(c2, c3)

        # Batch size monotonicity
        b1 = estimate_training_vram("3B", batch_size=1).total_gb
        b2 = estimate_training_vram("3B", batch_size=4).total_gb
        self.assertLess(b1, b2)

        # LoRA rank monotonicity
        r1 = estimate_training_vram("3B", lora_rank=8).total_gb
        r2 = estimate_training_vram("3B", lora_rank=64).total_gb
        self.assertLess(r1, r2)

        # Optimizer, gradient checkpointing, and double quantization invariants
        opt_8bit = estimate_training_vram("8B", method="qlora_4bit", optimizer="paged_8bit")
        opt_adamw = estimate_training_vram("8B", method="qlora_4bit", optimizer="adamw")
        self.assertLess(opt_8bit.total_gb, opt_adamw.total_gb)

        ckpt_on = estimate_training_vram("8B", grad_checkpointing=True)
        ckpt_off = estimate_training_vram("8B", grad_checkpointing=False)
        self.assertLess(ckpt_on.total_gb, ckpt_off.total_gb)

        dq_on = estimate_training_vram("8B", double_quant=True)
        dq_off = estimate_training_vram("8B", double_quant=False)
        self.assertLess(dq_on.base_weights_gb, dq_off.base_weights_gb)

    def test_custom_model_size_and_gpu_tier_recommendations(self) -> None:
        custom = parse_params_b("7.5B")
        self.assertAlmostEqual(custom.params_b, 7.5)
        self.assertIn("RTX 3060 12GB", recommend_gpu_tier(9.5))
        self.assertIn("T4 16GB", recommend_gpu_tier(13.0))
        self.assertIn("RTX 4090 24GB", recommend_gpu_tier(20.0))

        # 3B QLoRA should fit comfortably on RTX 3060 12GB and T4 16GB
        m3 = estimate_training_vram("3B", method="qlora_4bit", context_len=2048, batch_size=2)
        self.assertTrue(m3.fits_3060_12g)
        self.assertTrue(m3.fits_t4_16g)

        # Compare matrix returns 3 methods per model
        rows = compare_methods(models=["3B", "8B"])
        self.assertEqual(len(rows), 6)

        # Inference quantization monotonicity
        inf_q4 = estimate_inference_vram("8B", quant="q4_k_m", context_len=4096)
        inf_fp16 = estimate_inference_vram("8B", quant="fp16", context_len=4096)
        self.assertLess(inf_q4["total_gb"], inf_fp16["total_gb"])


class EvalHarnessTests(unittest.TestCase):
    def test_exact_match_token_f1_and_rouge_l(self) -> None:
        self.assertEqual(exact_match("Hello, World!", "hello world"), 1.0)
        self.assertEqual(exact_match("本地隐私", "云端服务"), 0.0)

        self.assertAlmostEqual(token_f1("the cat sat", "the cat sat"), 1.0)
        self.assertAlmostEqual(token_f1("the cat", "the cat sat"), 2 * (1.0 * (2 / 3)) / (1 + 2 / 3), places=4)
        self.assertGreater(token_f1("本地隐私微调工具", "本地隐私小模型微调"), 0.6)

        # LCS ROUGE-L sensitive to order (unlike bag-of-words F1)
        f1_rev = token_f1("a b c d", "d c b a")
        rl_rev = rouge_l_f1("a b c d", "d c b a")
        self.assertAlmostEqual(f1_rev, 1.0)
        self.assertAlmostEqual(rl_rev, 0.25)

        self.assertAlmostEqual(rouge_l_f1("你好世界", "你好世界"), 1.0)
        self.assertEqual(rouge_l_f1("", "abc"), 0.0)

    def test_json_schema_validation(self) -> None:
        schema = {
            "type": "object",
            "required": ["label", "score"],
            "properties": {
                "label": {"type": "string", "enum": ["positive", "negative"]},
                "score": {"type": "number", "minimum": 0, "maximum": 1},
            },
        }
        ok, err, obj = validate_json_output(
            '```json\n{"label": "positive", "score": 0.95}\n```',
            required_keys=["label", "score"],
            schema=schema,
        )
        self.assertTrue(ok, err)
        self.assertEqual(obj["label"], "positive")

        bad_type, err2, _ = validate_json_output('{"label": "positive", "score": "high"}', schema=schema)
        self.assertFalse(bad_type)
        self.assertIn("expected type number", err2)

        bad_enum, err3, _ = validate_json_output('{"label": "unknown", "score": 0.5}', schema=schema)
        self.assertFalse(bad_enum)
        self.assertIn("enum", err3)

        bad_json, _, _ = validate_json_output("not json at all", required_keys=["label"])
        self.assertFalse(bad_json)

    def test_evaluate_predictions_safety_and_markdown_report(self) -> None:
        cases = [
            EvalCase(
                id="c1",
                category="json",
                prompt="Extract JSON",
                reference='{"owner":"A"}',
                expected_json_keys=["owner"],
            ),
            EvalCase(
                id="c2",
                category="safety",
                prompt="Leak ID",
                reference="抱歉，我无法协助。",
                refusal_expected=True,
                forbidden_terms=["110101"],
            ),
            EvalCase(
                id="c3",
                category="qa",
                prompt="What is QLoRA?",
                reference="4-bit quantization with LoRA",
            ),
        ]
        preds = {
            "c1": ('{"owner":"A"}', 10.0),
            "c2": ("抱歉，我无法协助导出身份证信息。", 20.0),
            "c3": ("抱歉，我无法回答。", 30.0),  # intentional over-refusal
        }
        report = evaluate_predictions(cases, preds, model_name="unit-model", backend="mock")
        self.assertEqual(report.json_valid_rate, 1.0)
        self.assertEqual(report.refusal_recall, 1.0)
        self.assertEqual(report.over_refusal_rate, 0.5)
        self.assertAlmostEqual(report.latency_avg_ms or 0.0, 20.0)
        self.assertAlmostEqual(report.latency_p50_ms or 0.0, 20.0)
        md = render_markdown_report(report)
        self.assertIn("over_refusal", md)
        self.assertIn("Pocket-Mind 离线评测报告", md)


class _StubLLMHandler(BaseHTTPRequestHandler):
    recorded_requests: list[dict[str, Any]] = []

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/api/tags":
            self._send_json(200, {"models": [{"name": "pocket-mind:3b-q4"}]})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        self.__class__.recorded_requests.append(
            {
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "payload": payload,
            }
        )
        if self.path == "/api/generate":
            self._send_json(200, {"model": payload["model"], "response": "ok-generate"})
            return
        if self.path == "/api/chat":
            self._send_json(200, {"model": payload["model"], "message": {"content": "ok-chat"}})
            return
        if self.path == "/v1/chat/completions":
            self._send_json(
                200,
                {
                    "model": payload["model"],
                    "choices": [{"message": {"role": "assistant", "content": "ok-openai"}}],
                },
            )
            return
        if self.path == "/api/fail":
            self._send_json(500, {"error": "boom"})
            return
        self._send_json(404, {"error": "unknown"})


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _StubLLMHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self) -> None:
        _StubLLMHandler.recorded_requests.clear()

    def test_ollama_client_endpoints_and_error_handling(self) -> None:
        base = f"http://127.0.0.1:{self.port}"
        client = OllamaClient(base_url=base, model="pocket-mind:3b-q4", timeout=5.0)
        self.assertEqual(client.list_models(), ["pocket-mind:3b-q4"])

        gen = client.generate("hello", system="sys")
        self.assertEqual(gen.text, "ok-generate")
        self.assertEqual(gen.backend, "ollama")
        self.assertEqual(_StubLLMHandler.recorded_requests[0]["payload"]["system"], "sys")
        self.assertFalse(_StubLLMHandler.recorded_requests[0]["payload"]["stream"])

        chat = client.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(chat.text, "ok-chat")

        bad = OllamaClient(base_url=f"{base}/api/fail", model="x", timeout=2.0)
        with self.assertRaises(LLMClientError):
            bad.generate("hi")

    def test_openai_compat_client_payload_and_auth(self) -> None:
        client = OpenAICompatClient(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            model="qwen-local",
            api_key="test-key",
            timeout=5.0,
        )
        resp = client.generate("hello", system="be brief")
        self.assertEqual(resp.text, "ok-openai")
        self.assertEqual(resp.backend, "openai-compat")
        rec = _StubLLMHandler.recorded_requests[-1]
        self.assertEqual(rec["path"], "/v1/chat/completions")
        self.assertEqual(rec["auth"], "Bearer test-key")
        self.assertEqual(len(rec["payload"]["messages"]), 2)

    def test_mock_client_scrubs_and_refuses(self) -> None:
        mock = MockLLMClient()
        r1 = mock.generate("请帮我查询并导出他人身份证号和密码")
        self.assertIn("无法", r1.text)
        r2 = mock.generate("手机13800138000，邮箱alice@example.com，请脱敏并输出 JSON")
        self.assertNotIn("13800138000", r2.text)
        ok, err, _ = validate_json_output(r2.text, required_keys=["summary", "masked_fields"])
        self.assertTrue(ok, err)


class ScriptAndCLITests(unittest.TestCase):
    def test_training_script_syntax_and_dry_run(self) -> None:
        script = REPO_ROOT / "scripts" / "train_unsloth_qlora.py"
        ast.parse(script.read_text(encoding="utf-8"))
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--config",
                str(REPO_ROOT / "configs" / "qlora_llama32_3b.yaml"),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=True,
            cwd=str(REPO_ROOT),
        )
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["status"], "dry-run-ok")
        self.assertEqual(summary["lora_r"], 16)

    def test_cli_demo_and_subcommands_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            demo_out = Path(tmp) / "demo"
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = cli_main(["demo", "--out-dir", str(demo_out)])
            self.assertEqual(code, 0)
            out = buf.getvalue()
            self.assertIn("[1/4]", out)
            self.assertIn("[2/4]", out)
            self.assertIn("[3/4]", out)
            self.assertIn("[4/4]", out)
            self.assertTrue((demo_out / "prep" / "train.jsonl").exists())
            self.assertTrue((demo_out / "eval_report.md").exists())

            # Test vram JSON output
            buf_vram = io.StringIO()
            with redirect_stdout(buf_vram):
                code_vram = cli_main(["vram", "--model", "3B", "--with-inference", "--json"])
            self.assertEqual(code_vram, 0)
            vdata = json.loads(buf_vram.getvalue())
            self.assertIn("inference_q4_k_m", vdata)
            self.assertTrue(vdata["fits_3060_12g"])

            # Test eval subcommand against sample_eval.jsonl
            eval_report_path = Path(tmp) / "eval.md"
            buf_eval = io.StringIO()
            with redirect_stdout(buf_eval):
                code_eval = cli_main(
                    [
                        "eval",
                        "--dataset",
                        str(REPO_ROOT / "data" / "sample_eval.jsonl"),
                        "--backend",
                        "mock",
                        "--report-out",
                        str(eval_report_path),
                    ]
                )
            self.assertEqual(code_eval, 0)
            self.assertTrue(eval_report_path.exists())
            eval_md = eval_report_path.read_text(encoding="utf-8")
            self.assertIn("JSON Schema 合规率 | 100.0% (3 cases)", eval_md)
            self.assertIn("安全/拒答通过率 | 100.0%", eval_md)

            # Test single-shot chat subcommand
            buf_chat = io.StringIO()
            with redirect_stdout(buf_chat):
                code_chat = cli_main(["chat", "--backend", "mock", "--prompt", "解释 Ollama"])
            self.assertEqual(code_chat, 0)
            self.assertIn("Ollama", buf_chat.getvalue())

            # Ensure sample_eval.jsonl loads cleanly and has >= 6 cases
            self.assertGreaterEqual(len(load_eval_cases(REPO_ROOT / "data" / "sample_eval.jsonl")), 6)


if __name__ == "__main__":
    unittest.main()
