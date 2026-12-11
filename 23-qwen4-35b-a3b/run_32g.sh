#!/usr/bin/env bash
# LCPP-23：32 GB 单卡（RTX 5090）启动 Qwen4-35B-A3B（unsloth UD-Q4_K_M + --lazy-mode auto + q8_0 KV）。
# 要求 llama.cpp >= b12969（建议 v1.1.1 / b13171+）。先跑 llama-fit-params -fitp on 核对实际显存。
set -euo pipefail
LLAMA_BIN=${LLAMA_BIN:-../../llama.cpp/build/bin}
MODEL=${1:?用法：./run_32g.sh <Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf> [mmproj.gguf] [mtp-Q4_0.gguf]}
MMPROJ=${2:-}
MTP=${3:-}

ARGS=(
  -m "$MODEL"
  -ngl 99
  --lazy-mode auto
  -fa on
  -ctk q8_0 -ctv q8_0
  -c "${CTX:-65536}"
  -np "${NP:-1}"
  --port "${PORT:-8080}"
  --host 0.0.0.0
)
if [[ -n "$MMPROJ" ]]; then
  ARGS+=(--mmproj "$MMPROJ")
fi
if [[ -n "$MTP" ]]; then
  ARGS+=(-md "$MTP" --draft-max 3)
fi

exec "$LLAMA_BIN/llama-server" "${ARGS[@]}"
