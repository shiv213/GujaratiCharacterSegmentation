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

## Roadmap

Recognition is not in this package yet. The intended path, limited to datasets whose terms are clear enough to script:

1. **Word boxes** (this package), so a later model can see one word at a time.
2. **Isolated-character data.** [Meet1265 Gujarati Handwritten Characters](https://huggingface.co/datasets/Meet1265/Gujarati-Handwritten-Characters-Dataset) is 432 akshar classes (about 8,230 images) and is published on Kaggle as Apache-2.0. [Goel’s Gujarati handwritten digits](https://github.com/Parth-Goel/gujarati-handwritten-digit-dataset) is a 0–9 set that requires citation and has no SPDX license.
3. **Tiny classifiers** on those two sets (a digit CNN, then a 432-way akshar CNN), before any full-page recognizer.
4. **Word-level sets that are not scripted here** until the license is actually known: [IIIT-INDIC-HW-WORDS Gujarati](https://ilocr.iiit.ac.in/dataset/16/) (license not stated on the download page) and the IEEE DataPort Gujarati sets (GHD, PHDIndic_11), which sit behind a login.

A follow-up adds fetch scripts, `DATASETS.md`, and those baselines. This README will point at that note once it exists. Dataset images and trained weights stay out of git.
