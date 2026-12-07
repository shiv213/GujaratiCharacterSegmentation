# Baseline results

One CPU run of the small CNN in `gujarati_hcr.model`. PyTorch 2.15.0+cpu, seed 0, Adam at learning rate `1e-3` and weight decay `1e-4`, batch size 64. No weights are committed. The JSON files next to this note are the run that produced the percentages.

`final_train_accuracy` in those files is the accuracy of the training loop itself, so dropout is on. For akshars, augmentation is on too. It is not a second pass over clean training images.

## Baseline A — Goel digits

Published split: 5,600 train and 2,400 test images, 560 and 240 of each digit. Inputs are 48×48 grayscale, not inverted, not augmented. Dropout 0.3. Eight epochs.

**Test accuracy: 99.29% (2,383 / 2,400).** Macro accuracy is the same, because every digit has 240 test images. Best epoch is the last epoch.

| Digit | Correct | Support | Accuracy |
| --- | ---: | ---: | ---: |
| 0 | 240 | 240 | 100% |
| 1 | 239 | 240 | 99.58% |
| 2 | 237 | 240 | 98.75% |
| 3 | 237 | 240 | 98.75% |
| 4 | 239 | 240 | 99.58% |
| 5 | 238 | 240 | 99.17% |
| 6 | 236 | 240 | 98.33% |
| 7 | 238 | 240 | 99.17% |
| 8 | 239 | 240 | 99.58% |
| 9 | 240 | 240 | 100% |

The Goel images have no SPDX license. Citation: Goel and Ganatra, IEEE Access, 2023, doi:10.1109/ACCESS.2023.3249787.

## Baseline B — Meet1265 akshars

Preprocessed 128×128 crops, resized to 96×96 and inverted so the black stroke is the bright pixel. Training uses a random affine (12 degrees, 8% translation, scale 0.85–1.15). Dropout 0.2. Thirty epochs.

Stratified split, seed 0, about 20% held out: **2,548 train, 782 test, 432 classes.** Every class has test support. 82 classes have one test image and 350 have two.

**Test accuracy: 6.78% (53 / 782).** Macro accuracy, the unweighted mean over the 432 classes, is **6.71%**. The best epoch was 23, at **7.16%** test accuracy. A uniform guess over 432 classes is about 0.23%. Training loss moved from about 6.07, which is `ln(432)`, to about 4.40 at that best epoch.

Per-class support and accuracy are in [results/meet1265_per_class.csv](results/meet1265_per_class.csv). With one or two test images, a class is usually all right or all wrong: 9 classes are perfect, 40 are partial, and 383 have no correct test image.

These are the 3,330 archived images, not the 8,230 rows the Hugging Face viewer reports. Most classes are a consonant plus a matra, and those variants are easy to confuse when a class has only a handful of writers. See [DATASETS.md](DATASETS.md).

## Synthetic pretraining, then the same Meet1265 test

Same `SmallCNN`, same image size (96), same inversion, same Meet1265 split (seed 0: 2,548 train / 782 test). The only change is initialization: 20 epochs on synthetic glyphs, then 15 epochs of fine-tuning. CPU, PyTorch 2.15.0+cpu, batch 64, dropout 0.2. No weights are committed.

Synthetic data: 7 OFL fonts, 2 distorted copies each, **6,048 images**, generation seed 0. Fonts are Noto Sans Gujarati, Noto Serif Gujarati, Mukta Vaani, Hind Vadodara, Rasa, Shrikhand, and Farsan, downloaded at runtime. Kumar One is OFL but FreeType raises `execution context too long`, so it is not in this run. Each glyph gets elastic distortion, erode or dilate, rotation and shear, blur, noise, and a random crop or pad. Pretraining does not add a second affine. It uses learning rate `1e-3`.

Fine-tuning uses the real training crops, the same affine as baseline B, learning rate `3e-4`, and data-order seed 1.

**Synthetic zero-shot: 2.69% (21 / 782).** Macro accuracy is 2.55%. The best pretrain epoch was 19, at **3.71% (29 / 782)**. The headline is the last epoch, same rule as baseline B. Chance is about 0.23%.

**After fine-tuning: 7.80% (61 / 782).** Macro accuracy is 7.64%. The best epoch is the last one. Baseline B, trained from scratch for 30 epochs, was **6.78% (53 / 782)** on this same test split.

The summary of seeds and settings is [results/synthetic_pretrain.json](results/synthetic_pretrain.json).

## Reproduce

```bash
python scripts/fetch_goel_digits.py --dest data/goel
python scripts/fetch_meet1265.py --dest data/meet1265
python -m gujarati_hcr.digits --data data/goel/repo --epochs 8 --image-size 48 --out data/runs/digits
python -m gujarati_hcr.akshar --data data/meet1265/preprocessed_images --epochs 30 --image-size 96 --out data/runs/akshar
python -m gujarati_hcr.pretrain --workers 4
```

Augmentation is random, so a second machine will not match these percentages digit for digit. CI does not run this training. It only fits the same loop for one epoch on images the test creates, and it checks the handwriting distortion on a drawn stroke.
