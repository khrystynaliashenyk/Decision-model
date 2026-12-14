#!/usr/bin/env bash
# Увесь пайплайн: дані -> тренування -> метрики -> baseline -> укр. тест -> звіт -> приклад.
#   bash run.sh
# Будь-який параметр можна перевизначити змінною середовища, наприклад:
#   BATCH=16 GRAD_ACCUM=2 bash run.sh
#   USE_SYNTH=1 OPENAI_API_KEY=... bash run.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1

MODEL=${MODEL:-jhu-clsp/mmBERT-base}   # ModernBERT-архітектура, багатомовна
PER_SOURCE=${PER_SOURCE:-4000}         # тренувальних прикладів з кожного з 5 датасетів (~20k)
EVAL_PER_SOURCE=${EVAL_PER_SOURCE:-300}
EPOCHS=${EPOCHS:-3}
PATIENCE=${PATIENCE:-1}
LR=${LR:-5e-5}
BATCH=${BATCH:-32}                     # CUDA out of memory -> BATCH=16 GRAD_ACCUM=2
GRAD_ACCUM=${GRAD_ACCUM:-1}
MAX_LEN=${MAX_LEN:-192}
OUT=${OUT:-out/model}
USE_SYNTH=${USE_SYNTH:-0}
SYNTH_N=${SYNTH_N:-1000}
BASELINE=${BASELINE:-MoritzLaurer/ModernBERT-base-zeroshot-v2.0}

echo "== 1. дані"
if [ ! -f data/train.jsonl ]; then
  python prepare_data.py --out data --per_source "$PER_SOURCE" --eval_per_source "$EVAL_PER_SOURCE"
else
  echo "data/train.jsonl вже є, пропускаю (видаліть data/train.jsonl, щоб зібрати заново)"
fi

if [ "$USE_SYNTH" = "1" ] && [ ! -f data/synth_uk.jsonl ]; then
  echo "== 1б. синтетичні українські дані"
  python synth_data.py --n "$SYNTH_N" --out data/synth_uk.jsonl
  python split_synth.py data/synth_uk.jsonl
fi

echo "== 2. тренування"
python train.py --model "$MODEL" --train data/train.jsonl --val data/val.jsonl --test data/test.jsonl \
  --epochs "$EPOCHS" --patience "$PATIENCE" --lr "$LR" --bs "$BATCH" --grad_accum "$GRAD_ACCUM" \
  --max_len "$MAX_LEN" --out "$OUT"

echo "== 3. zero-shot baseline"
python baseline.py "$BASELINE" data/test.jsonl "$OUT/baseline_metrics.json"

echo "== 4. ручний український тест"
python baseline.py "$BASELINE" data/test_uk_manual.jsonl "$OUT/baseline_uk.json"
python evaluate.py --model "$OUT" --data data/test_uk_manual.jsonl \
  --plot "$OUT/reliability_uk_manual.png" --json_out "$OUT/uk_metrics.json" > /dev/null
if [ -f data/test_uk.jsonl ]; then
  python evaluate.py --model "$OUT" --data data/test_uk.jsonl --plot "$OUT/reliability_uk.png"
fi

echo "== 5. звіт"
python report.py --model "$OUT"

echo "== 6. приклад запиту"
python predict.py --model "$OUT" --request example_request.json
