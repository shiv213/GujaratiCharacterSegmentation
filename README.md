# Gujarati word segmentation

Handwritten Gujarati pages, split into word boxes by the gaps between them.

This repository started as a short OpenCV script that drew vertical lines through whitespace on one photo. It is now a small library plus a command line. It still only does **word-gap segmentation**. It does not recognize characters, akshars, or digits.

## What it does

`segment_words` takes an image and returns boxes `(x, y, width, height)`:

1. Threshold the page (dark ink on a light background).
2. Group rows into text lines.
3. Inside each line, split on vertical runs that are wider than 20 columns and contain fewer than 5 ink pixels. That gap test is the one from the original script.
4. Tighten each span to the ink inside it.

Ruled notebook lines and touching letters can merge or split a word. The boxes are a layout step, not a transcription.

```python
import cv2
from gujarati_seg import segment_words

page = cv2.imread("input/neat.jpg")
boxes = segment_words(page)
```

From a shell, write one crop per box and a page with the boxes drawn on it:

```bash
python -m gujarati_seg input/neat.jpg --out out_dir
```

That creates `out_dir/overlay.png`, `out_dir/crops/000.png`, …, and `out_dir/boxes.json`.

## Install

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

Runtime dependencies are `opencv-python-headless` and `numpy`. The library never opens a window and never reads a hardcoded sample path.

## Samples

`input/neat_one_line.jpg` is one line. `input/neat.jpg` is the same hand on three lines. Tests check that each page yields at least one box, that every box stays inside the image, and that the box count is stable across calls.

## Recognition baselines

Word boxes are not a recognizer. Two small CNNs sit beside the segmenter. They are optional (`pip install -e ".[hcr]"`) and run on CUDA, Apple MPS, or CPU.

Measured numbers from one CPU run are in [BASELINE_RESULTS.md](BASELINE_RESULTS.md). Licenses, hashes, and the sets that are **not** downloaded are in [DATASETS.md](DATASETS.md).

```bash
python scripts/fetch_meet1265.py --dest data/meet1265
python scripts/fetch_goel_digits.py --dest data/goel
python -m gujarati_hcr.digits --data data/goel/repo --out data/runs/digits
python -m gujarati_hcr.akshar --data data/meet1265/preprocessed_images --out data/runs/akshar
python -m gujarati_hcr.pretrain --workers 4
```

`data/` and `*.pt` / `*.pth` are gitignored. CI trains on a handful of synthetic images, not on these downloads.

1. **Word boxes** from this package, so a later model can see one word at a time.
2. **Meet1265 akshars** (Apache-2.0 on the Kaggle page, 432 classes). The Hugging Face viewer says 8,230 rows; the zips we hash contain 3,330. Baseline B is a 432-way CNN with light affine augmentation and reports overall accuracy plus per-class support.
3. **Goel digits** (0–9, published train/test split). Citation required. No SPDX license. Baseline A is a small CNN on that split.
4. **Not scripted:** [IIIT-INDIC-HW-WORDS Gujarati](https://ilocr.iiit.ac.in/dataset/16/) (license not stated on the download page) and the IEEE DataPort sets [PHDIndic_11](https://ieee-dataport.org/open-access/phdindic11-page-level-handwritten-document-image-dataset-11-official-indic-scripts) and [GHD](https://ieee-dataport.org/documents/gujarati-handwritten-digit-ghd-dataset), which require a login.

A synthetic renderer can draw one akshar with OFL Noto Sans Gujarati (`python -m gujarati_hcr.synthetic --text ક --out data/synthetic/ka.png --download-font`). Those glyphs are printed type, not handwriting.
