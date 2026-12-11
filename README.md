# Gujarati Handwriting

An open, on-device **Gujarati handwriting keyboard** for iOS and Android. You draw a character and pick it from a candidate bar, like the iPhone Chinese handwriting keyboard. The repo also holds the recognition model and the crowdsourced data behind it.

### ✍️ Help build it → **[contribute.shivvtrivedi.com](https://contribute.shivvtrivedi.com)**

Write a few Gujarati letters with your finger or pen. Each one trains the model. No login, and samples are anonymous. You can also **[try the latest model](https://contribute.shivvtrivedi.com/try)** in your browser.

<p>
  <img src="apps/collect/docs/iphone-13-write.png" width="200" alt="Contribute: write the prompted letter">
  <img src="apps/collect/docs/iphone-13-try.png" width="200" alt="Try the model in the browser">
  <img src="apps/ios/docs/keyboard-simulator-2.png" width="200" alt="iOS handwriting keyboard">
</p>

## Why
- iOS has no Gujarati handwriting input. Apple's handwriting keyboard is Chinese/Cantonese only, and Gboard on iOS has no handwriting mode.
- No public Gujarati *stroke* dataset exists. Public data is a few small sets of scanned digits and characters. This project builds one, openly.

## Status

| Part | Path | State |
|---|---|---|
| Data collection + "try the model" site | [`apps/collect`](apps/collect) | Live at [contribute.shivvtrivedi.com](https://contribute.shivvtrivedi.com) |
| Recognition model (499 classes, ~2M params) | [`ml`](ml), [`model`](model) | v0, trained on synthetic + public data |
| iOS app + keyboard extension | [`apps/ios`](apps/ios) | Simulator build + tests pass; not yet on a device |
| Android app + IME | [`apps/android`](apps/android) | Build + unit tests pass; not yet on a device |
| Dataset discovery crawler | [`tools/scout`](tools/scout) | Working |
| Word frequency list for suggestions | [`data/wordlist`](data/wordlist) | 100k words + 200k bigrams |

**Model v0 accuracy** on real handwriting from writers not seen in training (MKP barakhadi set): **82% top-1, 94% top-5**. Digits: 96–97% top-1. All of its stroke training data is synthetic (font glyphs → skeleton strokes → augmentation). Accuracy on finger-drawn input will improve as contributions come in. Known confusions: ચ/ય and ર/૨.

## How it works
```
strokes ─► rasterize (64×64, shared contract) ─► small CNN (Core ML / ONNX) ─► top-k candidates
                                                                    └─► + word completions
```
- [`shared/charset.json`](shared/charset.json) has 499 labels:
  - vowels, consonants, ક્ષ/જ્ઞ/શ્ર/ત્ર, digits and signs (tier 1)
  - barakhadi (tier 2)
- [`shared/MODEL_CONTRACT.md`](shared/MODEL_CONTRACT.md) defines the model input. The rasterizer is ported identically to Python, Swift, Kotlin and JS, verified against [`shared/raster_fixtures.json`](shared/raster_fixtures.json).
- [`shared/STROKE_FORMAT.md`](shared/STROKE_FORMAT.md) is the sample schema shared by the site and the apps.

## Repo layout
```
apps/collect     contribution + try-the-model website (Node/TS, Postgres, Railway)
apps/ios         SwiftUI app + keyboard extension (XcodeGen)
apps/android     Kotlin app + InputMethodService (ONNX Runtime)
ml               training, synthetic data, export (PyTorch → Core ML / ONNX)
model            current exported model, labels, metadata
shared           charset, model contract, stroke format, golden fixtures
tools/scout      dataset discovery + safe harvester
tools/wordlist   builds data/wordlist from Leipzig (CC BY) + IndicCorp v2 (CC0)
tools/collect_export  pulls contributed samples into training format
docs             plan and research (literature review, dataset catalog)
src/gujarati_seg  word-gap segmentation for scanned pages (OpenCV library + CLI)
```

## Quick start
```sh
# Train / export (Apple Silicon, uv)
uv venv --python 3.12 ml/.venv && VIRTUAL_ENV=ml/.venv uv pip install -r ml/pyproject.toml
ml/.venv/bin/python ml/train.py --tier 2      # see ml/README.md
ml/.venv/bin/python ml/export.py

# Publish a new model to the website
node apps/collect/scripts/publish_model.ts

# Apps
cd apps/ios && xcodegen generate && open GujaratiHW.xcodeproj
cd apps/android && ./gradlew assembleDebug
```
Each component's README has details.

## Docs
- [Plan & roadmap](docs/PLAN.md)
- [Literature review](docs/research/literature_review.md)
- [Dataset catalog](docs/research/datasets.md)

## Data & licenses
- **Code:** MIT ([LICENSE](LICENSE)).
- **Public training data:**
  - [MKP Gujarati Handwritten Characters](https://huggingface.co/datasets/Meet1265/Gujarati-Handwritten-Characters-Dataset) (Apache-2.0)
  - Gujarat-HWD digits (CC BY 4.0)
  - jaymistry456 digits (MIT)
- **Fonts for synthetic data:** Google Fonts (OFL) and system fonts. Fonts are not redistributed.
- **Word list:** derived from the Leipzig Corpora Collection (CC BY 4.0) and IndicCorp v2 (CC0). See [`data/wordlist/SOURCES.md`](data/wordlist/SOURCES.md).

## Word segmentation (offline pages)
The original 2022 experiment is now a small package, `gujarati_seg`. It splits a photographed
handwritten page into word boxes using the gaps between words. It does not recognize characters
and is independent of the keyboard.

```sh
pip install -e ".[dev]"            # repo root; numpy + opencv-python-headless
python -m gujarati_seg input/neat.jpg --out out_dir   # overlay.png, crops/, boxes.json
pytest tests
```
