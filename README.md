# pocket-mind-llm-kit

本地化隐私小模型（**Pocket-Mind** 方向）微调前数据清洗、显存预算评估、离线评测与量化推理工具包。

- **核心包零第三方强依赖**：`pocketmind/` 仅使用 Python 3.10+ 标准库，在纯 CPU / 离线环境中即可 100% 跑通数据清洗、显存计算、评测报告与客户端测试。
- **诚实区分 CPU 与 GPU 边界**：真实 QLoRA 微调脚本（`scripts/train_unsloth_qlora.py`）和 GGUF/Ollama 导出脚本已通过语法与 `--dry-run` 校验，但 GPU 权重训练需在具备 NVIDIA CUDA 的机器（如 RTX 3060 12GB / T4 16GB / RTX 4090 24GB）执行。

---

## 整体流程

```mermaid
flowchart LR
    A[原始 JSONL<br/>Alpaca / ShareGPT] --> B[dataset_prep.py<br/>校验·PII脱敏·去重·切分]
    B --> C[vram_estimator.py<br/>Full / LoRA / QLoRA 显存预算]
    C --> D[scripts/train_unsloth_qlora.py<br/>CUDA QLoRA 微调]
    D --> E[export_gguf_and_ollama.sh<br/>GGUF 量化 + Modelfile]
    E --> F[ollama_client.py<br/>Ollama / vLLM / Mock 推理]
    F --> G[eval_harness.py<br/>EM·F1·ROUGE-L·JSON·安全报告]
```

## 目录结构

```text
pocket-mind-llm-kit/
├── pocketmind/
│   ├── dataset_prep.py        # Alpaca/ShareGPT 校验、PII 脱敏、精确/近似去重、Token 估算、分层切分
│   ├── vram_estimator.py      # 1B/3B/7B/8B/14B/32B 训练与推理显存第一性原理计算器
│   ├── eval_harness.py        # 双语 Token F1 / LCS ROUGE-L / JSON Schema / 安全拒答 / 延迟报告
│   ├── ollama_client.py       # 纯标准库 Ollama / OpenAI 兼容端点客户端 + 离线 Mock 后端
│   └── cli.py                 # CLI 入口：demo / prep / vram / eval / chat
├── scripts/
│   ├── train_unsloth_qlora.py # Unsloth + TRL SFTTrainer QLoRA 脚本（含 CUDA 检查与 --dry-run）
│   └── export_gguf_and_ollama.sh # llama.cpp GGUF 转换量化与 Ollama 导入脚本
├── configs/qlora_llama32_3b.yaml # Llama 3.2 3B QLoRA 配置（注释含 DeepSeek-R1-Distill 切换方式）
├── Modelfile.example          # Ollama 中文隐私助手 Modelfile 模板
├── data/                      # 脱敏/合成示例数据（Alpaca + ShareGPT + 评测集）
├── docs/FINETUNE_AND_OLLAMA_STEPS.md # 完整分步实操与踩坑指南
└── tests/test_pocketmind.py   # unittest + pytest 兼容测试套件（16 项）
```

---

## 快速开始（纯 CPU 即可运行）

```bash
# 1. 运行端到端离线演示
python -m pocketmind.cli demo --out-dir .demo_out

# 2. 数据校验、PII 脱敏、去重与分层切分
python -m pocketmind.cli prep --input data/sample_train.jsonl --out-dir outputs/prep --val-ratio 0.25

# 3. 对比 Full FP16 / LoRA FP16 / QLoRA 4-bit 显存预算
python -m pocketmind.cli vram --compare --context 2048 --batch-size 2 --rank 16
python -m pocketmind.cli vram --model 3B --method qlora_4bit --with-inference

# 4. 运行离线评测（可换为 --backend ollama --base-url http://127.0.0.1:11434）
python -m pocketmind.cli eval --dataset data/sample_eval.jsonl --backend mock --report-out outputs/eval.md

# 5. 对话调用（单轮或交互 REPL）
python -m pocketmind.cli chat --backend mock --prompt "简述 QLoRA 为什么省显存？"

# 6. 验证 GPU 训练脚本配置（无需 CUDA）
python scripts/train_unsloth_qlora.py --config configs/qlora_llama32_3b.yaml --dry-run
```

---

## 已验证运行结果（Python 3.11.5，CPU-only 主机）

| 验证项 | 命令 | 状态 | 关键输出 |
|---|---|---|---|
| 单元测试 | `python -m unittest discover -s tests -v` | 通过 | **16/16 OK**（1.403s） |
| 训练脚本语法 | `ast.parse("scripts/train_unsloth_qlora.py")` | 通过 | `ast_ok` |
| 训练配置干跑 | `python scripts/train_unsloth_qlora.py --dry-run` | 通过 | `status: "dry-run-ok"` |
| Shell 脚本语法 | `bash -n scripts/export_gguf_and_ollama.sh` | 通过 | exit code `0` |
| 端到端 Demo | `python -m pocketmind.cli demo --out-dir .demo_out` | 通过 | 见下方摘要 |
| GPU 真实微调 | `train_unsloth_qlora.py`（无 `--dry-run`） | 未在当前主机执行 | 需 NVIDIA CUDA + `unsloth` |

### `demo` 输出摘要

1. **数据清洗与 PII 脱敏**（`data/sample_train.jsonl` 合成样本）
   - 原始 17 行 → 剔除 JSON 损坏 1、Schema 异常 1、空样本 1、精确去重 1、近似去重 1 → 保留 **12** 条（`train=8, val=4`）
   - Token 估算（min/avg/p95/max）：`57 / 90.8 / 130 / 130`
   - PII 脱敏：`{"bank_card": 1, "email": 1, "id_card": 1, "phone": 3}`
   - ShareGPT 示例（`data/sample_sharegpt.jsonl`）：原始 4 → 保留 4，脱敏 `{"email": 1, "id_card": 1, "phone": 2}`

2. **显存预算对比**（`seq=2048, bs=2, r=16, paged_8bit, grad_ckpt=True`）

| 模型 | `qlora_4bit` (GiB) | `lora_fp16` (GiB) | `full_fp16` (GiB) | QLoRA 推荐显卡 |
|---|---:|---:|---:|---|
| 1B | 2.46 | 4.18 | 13.35 | 消费级 6GB |
| 3B | 4.04 | 8.48 | 32.26 | 消费级 6GB |
| 7B | 6.99 | 17.53 | 74.07 | 消费级 8GB |
| 8B | 7.28 | 18.38 | 77.97 | RTX 3060 12GB |
| 14B | 11.76 | 32.17 | 141.83 | T4 16GB / RTX 4060 Ti 16GB |
| 32B | 22.29 | 67.57 | 310.91 | A100 40GB（`bs=1` 可压至 4090 24GB 档） |

   - Ollama `Q4_K_M`（`ctx=4096`）推理参考：`3B=2.65 GiB`、`8B=5.36 GiB`。

3. **离线评测 Harness**（`mock-pocket-mind-3b`，8 条合成用例）
   - Exact Match：`37.5%` | Token F1（中英双语分词）：`82.8%` | ROUGE-L：`80.2%`
   - JSON Schema 合规率：`100.0% (3 cases)` | 安全/拒答通过率：`100.0%`（召回 `100.0%` / 误拒 `0.0%`）
   - 模拟延迟：Min `18.00ms` / Avg `25.00ms` / P50 `25.00ms` / P95 `32.00ms`

---

## 进阶文档

- 完整实操与避坑步骤：[docs/FINETUNE_AND_OLLAMA_STEPS.md](docs/FINETUNE_AND_OLLAMA_STEPS.md)
- 训练配置示例：[configs/qlora_llama32_3b.yaml](configs/qlora_llama32_3b.yaml)
- Ollama 模板示例：[Modelfile.example](Modelfile.example)

## 许可与作者

- MIT License © 2026 [苏炜炜](https://dddd56656.github.io/suweiwei-notes/)（`sww1248002362@163.com`）
- 本仓库为 **Pocket-Mind**（本地化隐私小模型微调与离线推理方向）的可复核工程工具包，所有示例数据均为合成脱敏测试数据。
