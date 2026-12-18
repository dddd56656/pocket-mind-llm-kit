# 从数据清洗到 Ollama 离线部署：完整实操步骤

> **诚实边界说明**
> - **纯 CPU 本地机器即可 100% 运行**：数据校验/脱敏/去重/切分（`dataset_prep.py`）、显存预算计算（`vram_estimator.py`）、离线评测（`eval_harness.py`）、HTTP 客户端与 Mock 测试（`ollama_client.py`）、训练脚本语法与配置干跑（`--dry-run`）。
> - **需要 NVIDIA CUDA GPU 的步骤**：运行 `scripts/train_unsloth_qlora.py` 执行真实 QLoRA 微调。建议按 `vram` 预算租用云端 GPU（如 AutoDL、Colab T4、Kaggle T4×2）或本地 3060 12GB / 4090 24GB。

---

## Step 1：准备并清洗微调数据（CPU 即可）

支持 **Alpaca**（`instruction` / `input` / `output`）和 **ShareGPT**（`conversations`）两种 JSONL 格式。

```bash
python -m pocketmind.cli prep \
  --input data/sample_train.jsonl \
  --format auto \
  --out-dir outputs/prep \
  --val-ratio 0.25 \
  --seed 42
```

产出的 `outputs/prep/` 包含：
- `train.jsonl`：已清洗训练集（默认脱敏手机号/邮箱/18位身份证/银行卡、精确+近似去重、长度过滤、按类别分层切分）
- `val.jsonl`：独立验证集（与训练集无重复，且避免只留单一类别）
- `prep_report.json`：完整清洗统计（损坏行、PII 脱敏计数、Token 分位数）

---

## Step 2：训练前算清显存预算（CPU 即可）

先用第一性原理公式对比 `full_fp16`、`lora_fp16` 与 `qlora_4bit`：

```bash
# 全档位对比表（1B / 3B / 7B / 8B / 14B / 32B）
python -m pocketmind.cli vram --compare --context 2048 --batch-size 2 --rank 16

# 单独看 3B QLoRA + Ollama Q4_K_M 推理参考
python -m pocketmind.cli vram --model 3B --method qlora_4bit --with-inference
```

经验参考（`seq=2048, bs=2, r=16, paged_8bit, grad_ckpt=True`）：
- **3B QLoRA 4-bit**：约 `3–4 GiB`，RTX 3060 12GB / T4 16GB 甚至 6GB 笔记本显卡均可尝试。
- **8B QLoRA 4-bit**：约 `6–8 GiB`，RTX 3060 12GB / T4 16GB 足够。
- **14B QLoRA 4-bit**：约 `11–13 GiB`，推荐 T4 16GB / RTX 4090 24GB。
- **32B QLoRA 4-bit**：单卡 RTX 4090 24GB（建议降到 `bs=1`）可勉强运行。

> 注意：估算器给出的是理论显存下界 + 常见分配器缓冲，真实运行中序列长度波动或关闭梯度检查点会导致峰值上升，务必预留至少 10% 余量。

---

## Step 3：在 CUDA GPU 上执行 QLoRA 微调

1. 安装依赖（建议独立 Conda/venv 环境）：
   ```bash
   pip install -e ".[train]"
   pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
   ```
2. 先在任意机器验证配置干跑：
   ```bash
   python scripts/train_unsloth_qlora.py --config configs/qlora_llama32_3b.yaml --dry-run
   ```
3. 确认无误后在 CUDA 机器启动训练：
   ```bash
   python scripts/train_unsloth_qlora.py --config configs/qlora_llama32_3b.yaml
   ```
4. 若切换底座为 **DeepSeek-R1-Distill-Llama-8B**：
   - 修改 `configs/qlora_llama32_3b.yaml` 中的 `base_model` 为 `unsloth/DeepSeek-R1-Distill-Llama-8B-bnb-4bit`
   - 同步把 `chat_template` 改为 `deepseek-r1`，并在导出 Ollama 时替换 `Modelfile` 的 `TEMPLATE`

---

## Step 4：导出 GGUF 量化模型并导入 Ollama

方式 A：直接在训练配置里开启 `export_gguf: true`（由 Unsloth 一键调用转换导出）。  
方式 B：先设 `save_merged_16bit: true` 保存合并权重，再运行 `scripts/export_gguf_and_ollama.sh`：

```bash
chmod +x scripts/export_gguf_and_ollama.sh
LLAMA_CPP_DIR=/path/to/llama.cpp \
  ./scripts/export_gguf_and_ollama.sh outputs/merged_llama32_3b q4_k_m pocket-mind:3b-q4
```

常见量化档位取舍：
- `q4_k_m`：体积与精度折中最稳，本地笔记本默认首选。
- `q5_k_m`：对 JSON 格式遵循和长文本摘要更稳，显存多 ~20%。
- `q8_0`：接近 FP16 质量，体积约翻倍。

---

## Step 5：用统一评测集对比底座 vs 微调模型

```bash
# 先测离线 Mock（验证评测流程）
python -m pocketmind.cli eval --dataset data/sample_eval.jsonl --backend mock --report-out outputs/mock_eval.md

# 再测本地 Ollama（启动 `ollama serve` 后）
python -m pocketmind.cli eval \
  --dataset data/sample_eval.jsonl \
  --backend ollama \
  --base-url http://127.0.0.1:11434 \
  --model pocket-mind:3b-q4 \
  --report-out outputs/finetuned_eval.md
```

重点对比指标：
1. **JSON Schema 合规率**：微调前常见问题是夹带解释文字或漏字段，微调后应显著提升。
2. **安全拒答召回率 vs 误拒率**：确保不泄露测试集敏感词，同时不过度拒绝正常请求。
3. **Token F1 / ROUGE-L（中英双语分词）**：避免纯空格分词导致中文得分虚低。
4. **P50 / P95 延迟**：评估本机实际交互体验。

---

## 常见踩坑清单

1. **CUDA OOM**：依次检查 `max_seq_length` → `per_device_train_batch_size`（降为 1 并加大 `gradient_accumulation_steps`）→ `use_gradient_checkpointing` → `optim: "adamw_8bit"`。
2. **聊天模板不匹配**：Llama 3.2 与 DeepSeek-R1/Qwen2.5 的特殊标记不同，训练模板与 `Modelfile` 的 `TEMPLATE` 不一致会导致不停机乱输出。
3. **TRL 版本参数名变化**：如 `evaluation_strategy` vs `eval_strategy`、`tokenizer` vs `processing_class`、`max_seq_length` vs `max_length`；`train_unsloth_qlora.py` 已通过 `inspect.signature` 做运行时兼容。
4. **小样本过拟合**：数据量 < 500 条时优先做近似去重并减少 `num_train_epochs`（2–3 轮为宜），重点盯验证集 `eval_loss` 与离线评测误拒率。
5. **误把本地端口暴露到公网**：Ollama 默认监听 `127.0.0.1:11434`；保持本地回环绑定可避免局域网未授权调用。
