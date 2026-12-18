#!/usr/bin/env bash
# 将合并后的 HF 16-bit 模型转换为 GGUF、执行量化并导入本地 Ollama。
# 注意：本脚本依赖 llama.cpp（convert_hf_to_gguf.py / llama-quantize）与已安装的 ollama CLI；
# 仅在 Linux/macOS/WSL2 或已配置好工具链的环境中运行。
set -euo pipefail

MERGED_MODEL_DIR="${1:-outputs/merged_llama32_3b}"
QUANT_TYPE="${2:-q4_k_m}"
OLLAMA_MODEL_NAME="${3:-pocket-mind:3b-q4}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-../llama.cpp}"
OUT_DIR="${OUT_DIR:-models}"
MODELFILE_TEMPLATE="${MODELFILE_TEMPLATE:-Modelfile.example}"

FP16_GGUF="${OUT_DIR}/pocket-mind-f16.gguf"
QUANT_GGUF="${OUT_DIR}/pocket-mind-3b-${QUANT_TYPE}.gguf"
TMP_MODELFILE="${OUT_DIR}/Modelfile.${QUANT_TYPE}"

mkdir -p "${OUT_DIR}"

if [[ ! -d "${MERGED_MODEL_DIR}" ]]; then
  echo "ERROR: Merged model directory not found: ${MERGED_MODEL_DIR}" >&2
  echo "Please run scripts/train_unsloth_qlora.py with save_merged_16bit: true first." >&2
  exit 1
fi

if [[ ! -f "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" ]]; then
  echo "ERROR: convert_hf_to_gguf.py not found in LLAMA_CPP_DIR=${LLAMA_CPP_DIR}" >&2
  echo "Clone and build llama.cpp, or pass LLAMA_CPP_DIR=/path/to/llama.cpp." >&2
  exit 1
fi

echo "[1/4] Converting HF merged model -> FP16 GGUF: ${FP16_GGUF}"
python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" \
  "${MERGED_MODEL_DIR}" \
  --outfile "${FP16_GGUF}" \
  --outtype f16

QUANT_BIN="$(command -v llama-quantize || true)"
if [[ -z "${QUANT_BIN}" ]]; then
  QUANT_BIN="${LLAMA_CPP_DIR}/build/bin/llama-quantize"
fi
if [[ ! -x "${QUANT_BIN}" ]]; then
  echo "ERROR: llama-quantize executable not found." >&2
  exit 1
fi

echo "[2/4] Quantizing ${FP16_GGUF} -> ${QUANT_GGUF} (${QUANT_TYPE})"
"${QUANT_BIN}" "${FP16_GGUF}" "${QUANT_GGUF}" "${QUANT_TYPE}"

if ! command -v ollama >/dev/null 2>&1; then
  echo "WARN: ollama CLI not found. GGUF saved at ${QUANT_GGUF}; install Ollama to register it." >&2
  exit 0
fi

echo "[3/4] Registering Ollama model '${OLLAMA_MODEL_NAME}' using ${MODELFILE_TEMPLATE}"
sed "s|^FROM .*|FROM ./${QUANT_GGUF}|" "${MODELFILE_TEMPLATE}" > "${TMP_MODELFILE}"
ollama create "${OLLAMA_MODEL_NAME}" -f "${TMP_MODELFILE}"

echo "[4/4] Running smoke test..."
ollama run "${OLLAMA_MODEL_NAME}" "请用一句话解释什么是 QLoRA。"
echo "Done. Test with: python3 -m pocketmind.cli chat --backend ollama --model ${OLLAMA_MODEL_NAME}"
