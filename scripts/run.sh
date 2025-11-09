#!/usr/bin/env bash
set -e

# 默认参数
MODE="train"
SEED=42
EPOCHS=50
BATCH_SIZE=512
LR=3e-4
CKPT=""
DEBUG=false
MAX_LEN=100

while [[ $# -gt 0 ]]; do
  key="$1"
  case $key in
    --mode) MODE="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    --epochs) EPOCHS="$2"; shift 2;;
    --batch_size) BATCH_SIZE="$2"; shift 2;;
    --lr) LR="$2"; shift 2;;
    --ckpt) CKPT="$2"; shift 2;;
    --debug) DEBUG=true; shift;;
    --max_len) MAX_LEN="$2"; shift 2;;
    *) echo "Unknown argument: $1"; exit 1;;
  esac
done

echo "Mode: $MODE"
echo "Seed: $SEED"
echo "Epochs: $EPOCHS"
echo "Batch size: $BATCH_SIZE"
echo "LR: $LR"
echo "CKPT: $CKPT"
echo "Debug: $DEBUG"
echo "Max decode length: $MAX_LEN"

chmod +x src/main.py || true

python3 -m src.main \
  --mode "$MODE" \
  --seed "$SEED" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --lr "$LR" \
  --max_len "$MAX_LEN" \
  ${CKPT:+--ckpt "$CKPT"} \
  $( [ "$DEBUG" = true ] && echo "--debug" )
