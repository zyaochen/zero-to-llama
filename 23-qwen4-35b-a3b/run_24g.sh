#!/usr/bin/env bash
# LCPP-23：24 GB 单卡（RTX 4090 / 3090）跑 Qwen4-35B-A3B：UD-Q4_K_M 固定项 23.10 GiB 超出 23 GiB 预算，
# 通过 --lazy-mode auto 把 10.73 GiB PLE 留磁盘 mmap，并用 -ot 把后半层路由专家留 CPU。
# 上机前先用 llama-fit-params -fitp on 实测精确的卸载层范围。
set -euo pipefail
LLAMA_BIN=${LLAMA_BIN:-../../llama.cpp/build/bin}
MODEL=${1:?用法：./run_24g.sh <Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf>}

exec "$LLAMA_BIN/llama-server" \
  -m "$MODEL" \
  -ngl 99 \
  --lazy-mode auto \
  -ot "blk\.(2[4-9]|3[0-9])\.ffn_.*_exps\.weight=CPU" \
  -fa on \
  -ctk q4_0 -ctv q4_0 \
  -c "${CTX:-32768}" \
  -np 1 \
  --port "${PORT:-8080}" \
  --host 0.0.0.0
