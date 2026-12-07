# Datasets

Scripts in this repository download only the two sets below into `data/`, which is gitignored. They check a hash or a commit, then check class counts. They do not download the sets in the last section.

Nothing under `data/` belongs in git. Model weights do not either.

## Meet1265 Gujarati Handwritten Characters

Isolated handwritten akshars.

| | |
| --- | --- |
| Hugging Face | https://huggingface.co/datasets/Meet1265/Gujarati-Handwritten-Characters-Dataset |
| Kaggle | https://www.kaggle.com/datasets/meet1265/gujarati-handwritten-characters-dataset |
| GitHub | https://github.com/MKPTechnicals/Gujarati-Handwritten-Characters-Dataset |
| Classes | 432, folders `box_0` … `box_431` |
| License | **Apache-2.0**, stated on the Kaggle dataset page |

The Kaggle page is the place that names the license. The Hugging Face dataset card has no license field, and the GitHub repository has no `LICENSE` file. This repo treats the Kaggle Apache-2.0 statement as the license for these images.

Fetch and check both crop archives:

```bash
python scripts/fetch_meet1265.py --dest data/meet1265
```

Pinned sha256:

| Archive | sha256 | What it is |
| --- | --- | --- |
| `preprocessed_images.zip` | `23f9836b2a6a07ebf424f579074b5ab27857531de1f779adbc242594304d0fd4` | 128×128 grayscale crops. Baseline B trains on these. |
| `output_boxes.zip` | `a293cca067a1ecc5120690d6dca4bdf12f66ba46f7396e45081b14a1af03aecb` | The same crops before that resize, in color and at the original box size. |

Each archive unpacks to **3,330 images** and **432 classes**. Per class the count is 4, 5, 6, 7, or 8 (350 classes have 8). Class indices 0 through 431 are all present.

The Hugging Face viewer says **8,230 rows**. That number is not in either zip, and those two zips plus the 16 sheet scans are the whole dataset repository. The scripts verify the archives, not the viewer count. Baseline B reports per-class support so the small counts stay visible.

Labels follow the card: index 0 is અ, indices 12–23 are ક through કઃ, index 431 is જ્ઞઃ. See `gujarati_hcr.catalog.akshar_labels`.

## Goel Gujarati handwritten digits

Digits 0–9, 256×256, 800 images each.

| | |
| --- | --- |
| Repository | https://github.com/Parth-Goel/gujarati-handwritten-digit-dataset |
| Pinned commit | `df5aebb89a88d53519acfe0c5f5111b6ce59095d` |
| Split | `Train Set/<digit>` has 560 images, `Test Set/<digit>` has 240, for each of `0_zero` … `9_nine` |
| License | **No SPDX license.** The repository has no `LICENSE` file. |

The README asks for this citation whenever the set is used:

> P. Goel and A. Ganatra, "Handwritten Gujarati Numerals Classification Based on Deep Convolution Neural Networks Using Transfer Learning Scenarios," IEEE Access, vol. 11, pp. 20202–20215, 2023, doi: [10.1109/ACCESS.2023.3249787](https://doi.org/10.1109/ACCESS.2023.3249787).

Absence of a license file is not a grant to relicense or redistribute the images. They stay in `data/` and are not committed. `scripts/fetch_goel_digits.py` prints the citation after a successful check.

```bash
python scripts/fetch_goel_digits.py --dest data/goel
```

The script refuses a checkout whose `HEAD` is not the pinned commit.

## Not fetched

These are documented so the roadmap is explicit. No script downloads them.

### IIIT-INDIC-HW-WORDS, Gujarati

- Page: https://ilocr.iiit.ac.in/dataset/16/
- About 116,696 handwritten word images (82,563 train / 17,643 val / 16,490 test) and transcriptions, from the IIIT Indic handwritten-words collection.
- **License: not stated on the download page.** Do not treat the public page as permission to mirror the files.
- Citation on the page: Gongidi and Jawahar, *iiit-indic-hw-words: A Dataset for Indic Handwritten Text Recognition*, ICDAR 2021.

### PHDIndic_11 (IEEE DataPort)

- Page: https://ieee-dataport.org/open-access/phdindic11-page-level-handwritten-document-image-dataset-11-official-indic-scripts
- DOI: [10.21227/p2p9-er60](https://doi.org/10.21227/p2p9-er60)
- 1,458 pages in 11 scripts, including Gujarati, for script identification.
- The DataPort page says **Creative Commons Attribution**. The files themselves are behind an IEEE account login (`LOGIN TO ACCESS DATASET FILES`). This repo does not automate that login.

### GHD, Gujarati Handwritten Digit (IEEE DataPort)

- Page: https://ieee-dataport.org/documents/gujarati-handwritten-digit-ghd-dataset
- DOI: [10.21227/m1ay-tc41](https://doi.org/10.21227/m1ay-tc41)
- Handwritten Gujarati digits. The page text disagrees with itself about the count (11,150 in the abstract, 11,500 in the instructions).
- The DataPort page says **Creative Commons Attribution**. Download requires an IEEE account login. This repo does not automate that login.

## Synthetic akshars

`python -m gujarati_hcr.pretrain` downloads these OFL families from the Google Fonts `ofl/` tree, draws all 432 Meet1265 labels, and distorts each glyph (elastic warp, erode/dilate, rotation and shear, blur, noise, crop/pad). The TTFs and their `OFL.txt` files land in `data/fonts/`. Generated images land in `data/synthetic_akshar/`. Neither is committed.

| Family | File |
| --- | --- |
| Noto Sans Gujarati | `NotoSansGujarati[wdth,wght].ttf` |
| Noto Serif Gujarati | `NotoSerifGujarati[wght].ttf` |
| Mukta Vaani | `MuktaVaani-Regular.ttf` |
| Hind Vadodara | `HindVadodara-Regular.ttf` |
| Rasa | `Rasa[wght].ttf` |
| Shrikhand | `Shrikhand-Regular.ttf` |
| Farsan | `Farsan-Regular.ttf` |

[Kumar One](https://fonts.google.com/specimen/Kumar+One) is also OFL, but this FreeType build raises `execution context too long` for every size tried, so the pretrain run does not use it.

A single glyph is still available: `python -m gujarati_hcr.synthetic --text ક --out data/synthetic/ka.png --download-font --augment`. Printed glyphs are not handwriting until that distortion step.
