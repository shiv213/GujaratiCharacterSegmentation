# Gujarati handwritten character recognizer — ML pipeline

Draw one character at a time → 64×64 raster → small CNN → top-k labels.
The input/output spec is in [`shared/MODEL_CONTRACT.md`](../shared/MODEL_CONTRACT.md); labels come from
[`shared/charset.json`](../shared/charset.json): tier 1 has 81 standalone glyphs, tier 2 adds 418 barakhadi, for 499 in all.

## Setup

```bash
uv venv --python 3.12 ml/.venv
VIRTUAL_ENV=ml/.venv uv pip install -r ml/pyproject.toml
ml/.venv/bin/python -m pytest -q ml/tests
```

The pipeline uses PyTorch on MPS (Apple silicon), with CPU as the fallback. Everything is run from the repo root.

## Layout

| path | what |
|---|---|
| `gujhw/raster.py` | **Reference rasterizer** (strokes → 64×64, see the exact algorithm in the docstring) and `image_to_input()` for scanned/offline images (Otsu, debris/ruling-line cleanup, crop, skeletonize → redraw at 3 px, fit 52 px box, center). |
| `shared/raster_fixtures.json` | Golden stroke → image fixtures for verifying the iOS/Android ports (`scripts/make_raster_fixtures.py`). |
| `gujhw/fonts.py` | Finds Gujarati fonts (macOS system fonts + `data/fonts/*.ttf`) and renders labels with HarfBuzz shaping (uharfbuzz → outlines → FreeType). Bare dependent signs are rendered without the dotted circle. |
| `gujhw/strokes.py` | Glyph image → skeleton → traced pen strokes (spur pruning, junction merging, dots → taps). |
| `gujhw/synth.py` | Stroke cache builder, stroke-level augmentation (jitter, smooth warps, per-stroke offset/rotation/scale, slant, aspect, end trim/extension, fragment drop, dot→scribble), image-level elastic/affine, and the on-the-fly `SynthDataset`. |
| `gujhw/datasets.py` | Generic loader for `data/raw/<dataset>/<folder>/*.png` plus `labels.json`/`split.json`. It converts images via `image_to_input()` and caches them as `cache_v1.npz` (uint8). |
| `gujhw/model.py` | ResNet-style CNN (Conv/BN/ReLU, global average pooling). The `base` arch has 2.0M params. |
| `train.py` | Training: AdamW + OneCycle, label smoothing, EMA weights, batches mixing synthetic and real data, top-1/top-5 on held-out fonts and writer-held-out real data, and a confusion report. |
| `export.py` | Core ML `.mlpackage` (fp16), ONNX (opset 17), `labels.json`, `meta.json`, with a PyTorch/ORT/Core ML parity check. |
| `predict.py` | Top-k for an image or a strokes JSON (ONNX / Core ML / torch backends). |
| `scripts/download_data.py` | Downloads the permissively licensed real datasets and writes the layout and manifests. |
| `scripts/contact_sheet.py`, `scripts/stroke_sheet.py` | Visual checks of shaping and stroke tracing (`ml/runs/*.png`). |

## Data

**Fonts** (`data/fonts/`, gitignored, all OFL from github.com/google/fonts): Noto Sans/Serif Gujarati, Hind Vadodara,
Mukta Vaani, Baloo Bhai 2, Rasa, Farsan, Anek Gujarati and Mogra. Shrikhand and Kumar One were downloaded but are
excluded because they are too heavy to skeletonize well. The macOS system fonts used are Gujarati Sangam MN,
Gujarati MT, Kohinoor Gujarati, SF Gujarati, Sama Gujarati, Mukta Vaani, Baloo Bhai, October/November India and
Arial Unicode. That makes 17 families and 41 weight instances. They are used locally to generate training data
only; no font files ship in the model.

```bash
# fonts (once)
mkdir -p data/fonts && cd data/fonts && \
  for f in notosansgujarati notoserifgujarati hindvadodara baloobhai2 rasa farsan anekgujarati mogra; do \
    curl -s "https://api.github.com/repos/google/fonts/contents/ofl/$f" | python3 -c \
    "import json,sys;[print(e['download_url']) for e in json.load(sys.stdin) if e['name'].endswith('.ttf')]"; \
  done | xargs -n1 curl -sLO; cd -
ml/.venv/bin/python ml/scripts/contact_sheet.py      # verify shaping -> ml/runs/contact_sheet.png
cd ml && ../ml/.venv/bin/python -m gujhw.synth build # trace strokes -> data/synth/strokes_v1.pkl.gz (2.5 MB, ~1 min)
../ml/.venv/bin/python -m gujhw.synth preview        # -> ml/runs/synth_preview.png
```

**Real offline data** (`ml/scripts/download_data.py` → `data/raw/<id>/`, each with a `manifest.json` giving URL and licence):

| id | content | licence | split |
|---|---|---|---|
| `mkp_gujarati_hcr` | 432 barakhadi classes, 3,330 images, about 8 writers | Apache-2.0 (Kaggle listing) | writers 7–8 = val (842) |
| `gujarat_hwd` | digits, 2,338 unique images after md5 dedupe (the zip has many duplicates, and the NINE folder also contains the ONE files, so labels come from the filename codepoint) | CC BY 4.0 | 15% by hash (no writer ids) |
| `jaymistry_digits` | digits, 19,894 unique images from 16 writers | MIT | 15% by hash (no writer ids) |

## Train / export

```bash
cd ml
../ml/.venv/bin/python scripts/download_data.py && ../ml/.venv/bin/python -m gujhw.datasets
../ml/.venv/bin/python train.py --tier 2 --batch 512 --lr 4e-3 --steps 14000 --name t2_heldout
../ml/.venv/bin/python export.py --ckpt runs/t2_heldout/last.pt --out ../model
../ml/.venv/bin/python predict.py some_char.png                 # or strokes.json
```

`--holdout none` trains on every font family. The synthetic validation set is then contaminated, so rely on the
real-data metric. `--tier 1` trains only the 81 tier-1 classes.

Each run writes `ml/runs/<name>/{log.txt,metrics.json,confusions.md,confusions.json,last.pt}`.

## Evaluation sets

- `synth_heldout_aug` / `synth_heldout_clean`: font families **never seen in training** (Hind Vadodara,
  Noto Serif Gujarati, Kohinoor Gujarati), with and without augmentation.
- `real_mkp_gujarati_hcr`: writers 7–8 of the MKP set. This is the most realistic number, but it covers scanned
  pen-on-paper images, not finger drawings.
- `real_gujarat_hwd`, `real_jaymistry_digits`: digits only. These splits are not writer-disjoint, so they are
  optimistic.

In-app collected data (`data/raw/collected/`, with an `index.csv` that has a `split` column): only rows marked `train`/`val`
are used. Rows marked `test` (or any other value), and files that are not listed, get split `test` and are never trained
on. `tests/test_synth_model.py::test_test_samples_never_in_train` checks this.

## Current shipped model (`model/`, from `runs/t2_heldout`, 14k steps × 512, 53 min on M4 Max MPS)

| eval set | top-1 | top-5 |
|---|---|---|
| synthetic, held-out font families (augmented) | 96.8% | 99.9% |
| synthetic, held-out font families (clean) | 98.5% | 99.98% |
| MKP real, held-out writers 7–8 (842) | 82.1% | 94.2% |
| Gujarat-HWD digits (362) | 96.1% | 99.7% |
| jaymistry digits (3,007) | 97.4% | 99.8% |

The all-fonts run (`runs/t2_allfonts`) reached 81.4% top-1 / 95.0% top-5 on MKP, a tie within noise. The model with the
honest held-out-font metric was kept. Top-20 confusions are in `runs/confusions_top20*.md`.

Artifact sizes:

| file | size |
|---|---|
| Core ML (fp16) | 4.1 MB |
| ONNX fp32 | 8.1 MB |
| ONNX int8 QDQ | 2.1 MB (no top-1 change on synth val) |

Parity: ONNX vs PyTorch relative diff is 7e-7, and Core ML vs PyTorch is 3e-3. TFLite is not produced; Android should use ONNX Runtime.

## Known gaps

- There is no online (stroke-captured) Gujarati data. The synthetic strokes are font skeletons, so real
  finger-drawn input will differ, especially in stroke order, loops and how matras attach. Collecting a few
  hundred real in-app samples per class would help most.
- Standalone signs (`ા િ ં ઃ ્ ...`) are drawn alone and normalized to the 52 px box, so their relative size and
  position are lost. A dot (`ં`) and a tiny scribble look very different after normalization.
- Tier-1 glyphs absent from real data (signs, `ઙ`, `ઞ`, `ઍ`, `ઑ`, `ઋ` variants, `ૐ`, `૱`) are learned from synthetic data only.
