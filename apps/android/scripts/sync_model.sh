#!/usr/bin/env bash
# Manual equivalent of the Gradle `syncModel` task (which runs automatically before every build).
# Copies into app/src/main/assets/ (git-ignored), skipping anything missing:
#   model/gujarati_hw.int8.onnx (or fp32 with MODEL=fp32), model/labels.json, model/meta.json,
#   shared/charset.json, top-40k data/wordlist/gu_freq.tsv, top-40k in-vocab gu_bigrams.tsv.
# Without a model the app falls back to the MockRecognizer.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
DEST="$HERE/app/src/main/assets"
MODEL="${MODEL:-int8}"
MAX_WORDS=40000
MAX_BIGRAMS=40000
mkdir -p "$DEST"

if [[ "$MODEL" == "fp32" ]]; then MODEL_FILE=gujarati_hw.onnx; else MODEL_FILE=gujarati_hw.int8.onnx; fi
rm -f "$DEST/gujarati_hw.onnx" "$DEST/gujarati_hw.int8.onnx"

for f in "$REPO/model/$MODEL_FILE" "$REPO/model/labels.json" "$REPO/model/meta.json" "$REPO/shared/charset.json"; do
  if [[ -f "$f" ]]; then cp "$f" "$DEST/"; echo "copied $(basename "$f")"; else echo "missing $f (skipped)"; fi
done

FREQ="$REPO/data/wordlist/gu_freq.tsv"
BI="$REPO/data/wordlist/gu_bigrams.tsv"
if [[ -f "$FREQ" ]]; then
  grep -v '^[[:space:]]*$' "$FREQ" | head -n "$MAX_WORDS" > "$DEST/gu_freq.tsv"
  echo "wrote gu_freq.tsv ($MAX_WORDS words)"
  if [[ -f "$BI" ]]; then
    awk -F'\t' -v max="$MAX_BIGRAMS" 'NR==FNR { v[$1]=1; next } ($1 in v) && ($2 in v) && NF>=3 { print; if (++n >= max) exit }' \
      "$DEST/gu_freq.tsv" "$BI" > "$DEST/gu_bigrams.tsv"
    echo "wrote gu_bigrams.tsv"
  fi
fi
