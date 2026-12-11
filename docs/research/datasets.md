# Gujarati handwriting datasets: catalog

Survey date: 2026-12-07. The machine-readable version is `data/catalog.json` (46 entries).
"Verified" means the URL or API was checked that day (HTTP 200/206 or API metadata). Sample images were checked under
the scratchpad `ds_samples/` directory. No large downloads were made.

## TL;DR

- **No public dataset of Gujarati online (stroke) handwriting exists.** Nothing turned up on HF, Kaggle, GitHub, Zenodo, Mendeley or IIIT/CVIT.
  Stroke data will have to come from in-app collection or from synthesis (skeletonized glyphs, or offline images converted to polylines).
- The isolated-character sets are **small and come from few writers**. The only full-barakhadi set (MKP, 432 classes) has about 8 samples per class.
- **Digits are well covered.** Gujarat-HWD has 350+ writers and 11k images under CC BY 4.0.
- The **largest real Gujarati handwriting source is IIIT-INDIC-HW-WORDS-Gujarati**: 116,696 word images from 17 writers, with direct zip downloads and no login.
  Akshara or character crops can be cut from it with a CTC/forced-alignment model.
- For pretraining, **DHCD (Devanagari, 92k, CC BY 4.0, UCI)** is the best match, plus the Mendeley Devanagari vowel/numeral set.
- **Kaggle public datasets download without a login** through `https://www.kaggle.com/api/v1/datasets/download/<owner>/<slug>` (verified).
  Mendeley downloads work through `https://data.mendeley.com/public-api/zip/<id>/download/<version>` (redirects to S3).

## Ranked catalog (most useful first)

| # | Dataset | Kind | Classes | Samples | Format | License | Auth | Direct download |
|---|---|---|---|---|---|---|---|---|
| 1 | **IIIT-INDIC-HW-WORDS-Gujarati** (CVIT IIIT-H, ICDAR'21) [page](https://ilocr.iiit.ac.in/dataset/16/) | word | 10,963 train vocab | 116,696 (82,563/17,643/16,490), 17 writers | 600 DPI color JPEG + tab GT | research use (terms doc on page) | none | [train.zip 2.8 GB](https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/gujarati/IIIT-INDIC-HW-WORDS-Gujarati/train.zip), val.zip 603 MB, test.zip 563 MB ✅ |
| 2 | **MKP Gujarati-Handwritten-Characters** ([HF](https://huggingface.co/datasets/Meet1265/Gujarati-Handwritten-Characters-Dataset) / [GH](https://github.com/MKPTechnicals/Gujarati-Handwritten-Characters-Dataset) / [Kaggle](https://www.kaggle.com/datasets/meet1265/gujarati-handwritten-characters-dataset)) | char + barakhadi + conjunct | 432 | about 3,330 (about 8 per class) | 128×128 gray (preprocessed); RGB about 147×123 (raw boxes) | Apache-2.0 (Kaggle) | none | [preprocessed_images.zip 3.6 MB](https://huggingface.co/datasets/Meet1265/Gujarati-Handwritten-Characters-Dataset/resolve/main/preprocessed_images.zip), [output_boxes.zip 52 MB](https://huggingface.co/datasets/Meet1265/Gujarati-Handwritten-Characters-Dataset/resolve/main/output_boxes.zip) ✅ |
| 3 | **Gujarat-HWD** (Mendeley, Rajyagor) [page](https://data.mendeley.com/datasets/44std32rxb) | digits | 10 | 11,000, 350+ writers | PNG/JPG named by codepoint (0AE6_n) | CC BY 4.0 | none | [zip v2, 69 MB](https://data.mendeley.com/public-api/zip/44std32rxb/download/2) ✅ |
| 4 | **jaymistry456 Gujarati digits** ([GH](https://github.com/jaymistry456/gujarati-handwritten-numeral-recognition), [Kaggle](https://www.kaggle.com/datasets/jaymistry456/gujarati-handwritten-digits-dataset)) | digits | 10 | 20,458, 16 writers | 28×28 gray PNG | MIT | none | [repo zip](https://github.com/jaymistry456/gujarati-handwritten-numeral-recognition/archive/refs/heads/main.zip) ✅ |
| 5 | **Goel & Ganatra digits** (IEEE Access 2023) [GH](https://github.com/Parth-Goel/gujarati-handwritten-digit-dataset) | digits | 10 | 8,000 (560/240 split per class) | 256×256 gray JPG | none stated, cite the paper | none | [repo zip 76 MB](https://github.com/Parth-Goel/gujarati-handwritten-digit-dataset/archive/refs/heads/master.zip) ✅ |
| 6 | **DharaviSorathiya barakhadi** [GH](https://github.com/DharaviSorathiya/Gujarati-Handwritten-Charcaters) | consonant × 11 matras | 374 | 29,172 train (78 per class, augmented) + raw photos | 312×312 gray JPG (phone photos, ruling lines) | **none** | none | [repo zip 1.2 GB](https://github.com/DharaviSorathiya/Gujarati-Handwritten-Charcaters/archive/refs/heads/main.zip) ✅ |
| 7 | **Handwritten Gujarati Text Images** (Kaggle, mehulkumardalwadi) [page](https://www.kaggle.com/datasets/mehulkumardalwadi/handwritten-gujarati-text-images) | word/line | ? | ? | images + Google-annotated .txt | CC0 | none | [2.75 GB](https://www.kaggle.com/api/v1/datasets/download/mehulkumardalwadi/handwritten-gujarati-text-images) ✅ |
| 8 | **DHCD** (Devanagari, UCI #389) [page](https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset) | transfer | 46 | 92,000 | 32×32 gray PNG | CC BY 4.0 | none | [zip 80 MB](https://archive.ics.uci.edu/static/public/389/devanagari+handwritten+character+dataset.zip) ✅ |
| 9 | Devanagari Vowels & Numerals (Mendeley) [page](https://data.mendeley.com/datasets/pxrnvp4yy8) | transfer | 23 | 47,950 | PNG + CSV | CC BY 4.0 | none | [zip 46 MB](https://data.mendeley.com/public-api/zip/pxrnvp4yy8/download/4) ✅ |
| 10 | yashpatel85 GHDD v3.1 [Kaggle](https://www.kaggle.com/datasets/yashpatel85/gujarati-handwritten) | digits | 10 | few k incl. augments, 5+ writers | 32×32 gray | CC BY-SA 4.0 but described as "academic only" | none | [2.6 MB](https://www.kaggle.com/api/v1/datasets/download/yashpatel85/gujarati-handwritten) ✅ |
| 11 | kishanjesalpura digits [GH](https://github.com/kishanjesalpura/Gujarati-digits-dataset) | digits | 10 | 1,100 | 28×28 1-bit PNG | MIT | none | [repo zip](https://github.com/kishanjesalpura/Gujarati-digits-dataset/archive/refs/heads/main.zip) ✅ |
| 12 | ranjitparmar gujarati-digits-mnist [GH](https://github.com/ranjitparmar/gujarati-digits-mnist) | digits | 10 | 8,000 | 28×28 gray | CC BY 4.0 (images "from internet") | none | repo zip ✅. **Probably a resized copy of #5**, so don't double-count it. |
| 13 | amaansurti Gujarati Numerals Augmented [Kaggle](https://www.kaggle.com/datasets/amaansurti/gujarati-numerals-augmented-0-9) | digits | 10 | ? | PNG | CC0 | none | [25 MB](https://www.kaggle.com/api/v1/datasets/download/amaansurti/gujarati-numerals-augmented-0-9) ✅ |
| 14 | Mozhi-Gujarati (**printed**) [page](https://ilocr.iiit.ac.in/dataset/5/) | printed word | 21,005 vocab | 100,016 | 600 DPI crops | research use | none | [train.zip 250 MB](https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/gujarati/akshara/train.zip) ✅; also HF `darknight054/indic-mozhi-ocr` |
| 15 | IndicSTR12-Gujarati (scene text) [page](https://ilocr.iiit.ac.in/dataset/28/) | scene word | 977 vocab | 1,957 | crops | research use | none | [train.zip 7.6 MB](https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/gujarati/IndicSTR12/train.zip) ✅; synthetic 600k on HF `karam1533/guj_ocr` (MIT) |
| 16 | Typed Gujarati Characters (Shruti font) [Kaggle](https://www.kaggle.com/datasets/ananddd/gujarati-ocr-typed-gujarati-characters) | printed char | 385 | ? | RGB JPG | CC BY-NC-SA 4.0 | none | 117 MB ✅ |
| 17 | Sapta Lipi HCR / HSC-IndicDB (Mendeley) | transfer (**no Gujarati**) | 426 / ? | 42,600 / 36,152 | 28×28 / PNG | CC BY 4.0 | none | [zip](https://data.mendeley.com/public-api/zip/r5vjyykm3x/download/2) / [zip](https://data.mendeley.com/public-api/zip/dkmxgd8n79/download/1) ✅ |
| 18 | Devanagari Large / Marathi Devanagari (Kaggle) | transfer | | | | CC BY-NC-SA 4.0 | none | NC license, research only |

### Minor or unusable

- **v0hra27/Gujarati-Handwriting-Recognition**: 3,428 images in the same 432-box scheme. It looks derived from MKP, so treat it as a duplicate.
- **mani24singh/...-using-CNN**: 405 images in about 45 classes. Too small to train on.
- **kirtanc25/...**: only a 55 KB sample is public.
- **Mendeley "test" h8crhcysvf**: the description promises 75,000 Gujarati characters at 28×28 (34 consonants, 12 vowels, 12 matras, 5 signs), but only 7 sample PNGs were uploaded. Contacting the uploader might get the full set.
- **BRIJESHKUMARPANCHAL/Brijesh-Panchal-Gujarati-Dataset**: the repo contains only a README.
- **SamVaniya/Gujarati-HCR-numpy-arrays**: empty.
- **HF Swapnik/Gujarati_Images** (192 pairs), **AlphJain/gujarati-text-dataset** (96), **Yourgotoguy/Gujarati_ocr_data** (76) and **satuiro/gujarati-ocr** (77 MB zip, no card): tiny, or unclear whether handwritten.
- Many GitHub "Gujarati HCR" repos (Tirthraj98, SamVaniya/GHCR, Snehal-Shukla, Bhavi15, helidesai8, Sanath710, curiousona, kevinsoni2511, IntwalaRiya, hetvi4700, pratham414) ship models or code but **no data**.
- Zenodo has only papers (for example 21733921 "PCA+SVM Gujarati handwritten numeral", 21547436 "OCR of conjunct Gujarati") and no datasets.
  Figshare returned nothing relevant. IEEE DataPort and data.gov.in were not searchable from here (web search was unavailable), and no links to them turned up elsewhere.

## Online / stroke data

| Dataset | Notes | Status |
|---|---|---|
| **Gujarati online**: none public | Collect it in-app, or synthesize it (skeletonize font glyphs or offline images, then order strokes heuristically) | n/a |
| HP Labs India isolated online chars/words (Devanagari, Tamil, Telugu) [index](https://lipitk.sourceforge.net/hpl-datasets.htm) | UNIPEN format, research license click-through. Devanagari is the closest script for pretraining a stroke encoder | index live; **download host mile.ee.iisc.ac.in returned 502** |
| Google Quick, Draw! [repo](https://github.com/googlecreativelab/quickdraw-dataset) | Reference ndjson stroke format, 345 categories, 50M drawings. CC BY 4.0 | ✅ (`storage.googleapis.com/quickdraw_dataset/full/simplified/<cat>.ndjson`) |

## Fonts for synthetic data (Google Fonts, OFL-1.1, already in `data/fonts/`)

Google Fonts lists 13 families with the `gujarati` subset: Noto Sans Gujarati, Noto Serif Gujarati, Hind Vadodara (5 weights),
Mukta Vaani (7 weights), Baloo Bhai 2, Anek Gujarati, Rasa (+ italic), Farsan, Shrikhand, Kumar One (+ Outline), Mogra
and Google Sans (not on GitHub). Raw URLs follow the pattern
`https://raw.githubusercontent.com/google/fonts/main/ofl/<family>/<file>.ttf` (verified).
Farsan is the most handwriting-like. The rest are print styles, so they need elastic distortion, stroke-width jitter and skeleton re-stroking.

## Text corpora and word frequency (for keyboard predictions)

| Source | Size | License | Download | Notes |
|---|---|---|---|---|
| Leipzig Corpora: Gujarati | 100K-sentence tarballs (about 20 MB); a 1M newscrawl 2014 corpus is also listed | CC BY 4.0 | [guj_wikipedia_2021_100K](https://downloads.wortschatz-leipzig.de/corpora/guj_wikipedia_2021_100K.tar.gz), [guj_newscrawl_2011_100K](https://downloads.wortschatz-leipzig.de/corpora/guj_newscrawl_2011_100K.tar.gz) ✅ | Each tarball includes a ready-made `*-words.txt` frequency list. The 1M filename I guessed returned 404, so take the exact link from [the download page](https://wortschatz.uni-leipzig.de/en/download/Gujarati) |
| IndicCorp v2 `gu.txt` (AI4Bharat) | 14.1 GB | see card (CC0 per release) | [HF resolve](https://huggingface.co/datasets/ai4bharat/IndicCorpV2/resolve/main/data/gu.txt) ✅, not gated | Best source for a large-scale unigram/bigram list. Stream it, don't store it (disk is nearly full) |
| Sangraha `verified/guj` | large | CC BY 4.0 | HF `ai4bharat/sangraha` | Cleaner web text |
| Gujarati Wikipedia | 36 MB bz2 | CC BY-SA | [dump](https://dumps.wikimedia.org/guwiki/latest/guwiki-latest-pages-articles.xml.bz2) ✅ | Also HF `wikimedia/wikipedia` `20231101.gu` |
| FineWeb-2 `guj_Gujr` | large | ODC-BY | HF `HuggingFaceFW/fineweb-2` | |
| hermitdave/FrequencyWords | — | — | **No Gujarati** (`gu` folder absent) | |
| Mendeley "Additional Gujarati Words for IndoWordNet" | 887 words | CC BY 4.0 | [page](https://data.mendeley.com/datasets/3jtm7htsyt) | Small lexicon addition |

## Recommended plan

1. **Pretrain** a small CNN on DHCD plus the Devanagari vowels/numerals set (CC BY).
2. **Gujarati base set**: MKP (432 barakhadi classes) + DharaviSorathiya (374, license pending) + all digit sets
   (dedupe ranjitparmar against Goel), plus heavy font-synthesized data from the 13 OFL families.
3. **Scale real writer diversity** by mining akshara crops from IIIT-INDIC-HW-WORDS-Gujarati
   (116k words, 17 writers) with a CTC model trained on the word set and then forced alignment.
4. **Online/stroke**: nothing public exists. Plan in-app opt-in collection, and in the meantime render synthetic strokes from font skeletons.
5. **Licensing caveats**: DharaviSorathiya, Goel, v0hra27 and mani24singh have no license. IIIT data is research-use.
   The Kaggle NC sets are non-commercial. Clean commercial options are MKP (Apache-2.0), Gujarat-HWD (CC BY), jaymistry (MIT), kishan (MIT), DHCD (CC BY) and the OFL fonts.
