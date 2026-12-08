#!/bin/bash
# Build phase: compiles model/GujaratiHW.mlpackage → GujaratiHW.mlmodelc and copies labels.json / meta.json
# (and the optional word list) into the target's resources. If the model is missing, the target still
# builds and the app/keyboard fall back to MockRecognizer.
#
# Can also be run by hand to validate artifacts:  apps/ios/scripts/embed_model.sh --check
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
MODEL_DIR="${GUJHW_MODEL_DIR:-$REPO_ROOT/model}"
PKG="$MODEL_DIR/GujaratiHW.mlpackage"
LABELS="$MODEL_DIR/labels.json"
META="$MODEL_DIR/meta.json"
WORDLIST="$REPO_ROOT/data/wordlist/gu_freq.tsv"
BIGRAMS="$REPO_ROOT/data/wordlist/gu_bigrams.tsv"
MAX_WORDS="${GUJHW_MAX_WORDS:-40000}"     # top-N words bundled (≈1 MB, memory-mapped)
MAX_BIGRAMS="${GUJHW_MAX_BIGRAMS:-40000}" # top-N bigrams whose both words are bundled

if [[ "${1:-}" == "--check" ]]; then
  ok=1
  for f in "$PKG" "$LABELS" "$META"; do
    if [[ -e "$f" ]]; then echo "found   $f"; else echo "MISSING $f"; ok=0; fi
  done
  if [[ $ok == 1 ]]; then
    tmp="$(mktemp -d)"
    xcrun coremlcompiler compile "$PKG" "$tmp" >/dev/null && echo "compiled OK"
    python3 - "$LABELS" "$META" <<'EOF'
import json, sys
labels = json.load(open(sys.argv[1])); meta = json.load(open(sys.argv[2]))
print(f"labels: {len(labels)}  meta.num_classes: {meta.get('num_classes')}  contract: {meta.get('contract_version')}")
assert meta.get("contract_version") == 1, "contract_version must be 1"
assert meta.get("num_classes") in (None, len(labels)), "num_classes != len(labels)"
EOF
    rm -rf "$tmp"
  fi
  exit 0
fi

DEST="${TARGET_BUILD_DIR:?run from Xcode}/${UNLOCALIZED_RESOURCES_FOLDER_PATH:?}"
mkdir -p "$DEST"

if [[ -d "$PKG" && -f "$LABELS" ]]; then
  # Recompile only when the package changed.
  if [[ ! -d "$DEST/GujaratiHW.mlmodelc" || -n "$(find "$PKG" -newer "$DEST/GujaratiHW.mlmodelc" -print -quit)" ]]; then
    rm -rf "$DEST/GujaratiHW.mlmodelc"
    echo "Compiling $PKG"
    xcrun coremlcompiler compile "$PKG" "$DEST"
    touch "$DEST/GujaratiHW.mlmodelc"
  fi
  cp "$LABELS" "$DEST/labels.json"
  if [[ -f "$META" ]]; then cp "$META" "$DEST/meta.json"; else rm -f "$DEST/meta.json"; fi
else
  echo "warning: $PKG and/or labels.json not found – building with the mock recognizer."
  rm -rf "$DEST/GujaratiHW.mlmodelc" "$DEST/labels.json" "$DEST/meta.json"
fi

# Word lists: trim and sort bytewise (LC_ALL=C) so the app can binary-search a memory-mapped file.
if [[ -f "$WORDLIST" ]]; then
  if [[ ! -f "$DEST/gu_words.tsv" || "$WORDLIST" -nt "$DEST/gu_words.tsv" || "$BIGRAMS" -nt "$DEST/gu_words.tsv" || "$0" -nt "$DEST/gu_words.tsv" ]]; then
    echo "Trimming word list to $MAX_WORDS words"
    awk -F'\t' -v n="$MAX_WORDS" 'NF>=2 && $1!="" && c<n {print $1"\t"$2; c++}' "$WORDLIST" \
      | LC_ALL=C sort -t$'\t' -k1,1 -u > "$DEST/gu_words.tsv"
    if [[ -f "$BIGRAMS" ]]; then
      awk -F'\t' -v n="$MAX_BIGRAMS" 'NR==FNR {w[$1]=1; next} NF>=3 && ($1 in w) && ($2 in w) && c<n {print; c++}' \
        "$DEST/gu_words.tsv" "$BIGRAMS" | LC_ALL=C sort > "$DEST/gu_bigrams.tsv"
    else
      rm -f "$DEST/gu_bigrams.tsv"
    fi
  fi
else
  rm -f "$DEST/gu_words.tsv" "$DEST/gu_bigrams.tsv"
fi
rm -f "$DEST/gu_freq.tsv"
