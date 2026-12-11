#!/usr/bin/env bash
# Patched Gufo (I4R128 + On-Policy DFlash2) · Qwen4-35B-A3B · 512K · AMD Strix Halo (gfx1151)
set -uo pipefail

GUFO_BIN="${GUFO_BIN:-$HOME/gufo-qwen4/gufo/build/strix-halo/gufo}"
MODEL_PATH="${MODEL_PATH:-$HOME/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-I4R128.gguf}"
DFLASH_MODEL="${DFLASH_MODEL:-$HOME/models/qwen4-35b-a3b/gufo-dflash2-onpolicy/Qwen4-35B-A3B-DFlash2-OnPolicy-Q4_K_M.gguf}"
CACHE_DIR="${CACHE_DIR:-$HOME/gufo-bin/cache-i4r}"
PLAN_CACHE="${PLAN_CACHE:-$HOME/gufo-bin/hipblaslt-plan-i4r.cache}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"

mkdir -p "$CACHE_DIR"

export LD_LIBRARY_PATH="/opt/rocm/core-10.1/lib:/opt/rocm/lib:${GUFO_EXTRA_LIB:-$HOME/gufo-bin/root/usr/lib/gufo}:${LD_LIBRARY_PATH:-}"
export GUFO_DFLASH2_BASE_SCALE="${GUFO_DFLASH2_BASE_SCALE:-0.95}"
export GUFO_DFLASH2_ROW_SCALE="${GUFO_DFLASH2_ROW_SCALE:-0.65}"
export GUFO_HIPBLASLT_PLAN_CACHE="$PLAN_CACHE"

exec "$GUFO_BIN" serve \
  --host "$HOST" \
  --port "$PORT" \
  --sessions "${SESSIONS:-2}" \
  llm \
  --model "$MODEL_PATH" \
  --served-model-name "${SERVED_MODEL_NAME:-qwen4-35b-a3b-ud-q4_k_xl}" \
  --context "${CONTEXT:-524288}" \
  --speculative dflash2 \
  --dflash-model "$DFLASH_MODEL" \
  --cache-disk "$CACHE_DIR" \
  --cache-disk-bytes "${CACHE_DISK_BYTES:-17179869184}"
