# Gujarati Handwritten Character Recognition and an On‑Device Handwriting Keyboard: Literature and Prior‑Art Review

*Compiled December 2026. Scope: (a) a Gujarati handwritten character recognition (HCR) model; (b) an on‑device iOS/Android keyboard where the user draws one character at a time and picks from a candidate bar.*

> **About the sources.** The general web search API was unavailable while this was compiled. Sources were found through the arXiv API, the OpenAlex scholarly index, the GitHub and Hugging Face APIs, the iTunes Search API, and direct fetches of vendor pages (Apple, Google ML Kit, Google Research, UCI, HP Labs/LipiTk). Many Springer and IEEE abstracts could not be fetched because those sites block scripted access. Where a paper's accuracy or class count could **not** be confirmed from its abstract, the table says *"n/v"* (not verified). Don't quote those figures without reading the paper.

---

## 0. Executive summary (TL;DR)

1. **Gujarati HCR research is plentiful but fragmented and hard to compare.** There are about 60 papers from 2005–2026, almost all on **small, private, offline (scanned) datasets**. Typical scope: numerals (10 classes, about 95–98%), basic characters (about 34–59 classes, about 90–98%), and a few with barakhadi or conjuncts (186 to about 450 classes). No widely used public benchmark like DHCD exists for Gujarati. Reported accuracies are mostly writer‑dependent random splits and are inflated.
2. **Online (stroke) Gujarati data is almost nonexistent publicly.** Only a handful of small academic online datasets exist (Gohel et al. 2015: 4,500 samples, 45 classes; Naik & Desai 2017/2018: 2–3k samples). None appears to be released. **Plan to collect your own stroke data**, and bootstrap with offline images and synthetic data.
3. **Big‑tech prior art:**
   - **Google** supports Gujarati online handwriting. Gujarati is listed in the 102‑language LSTM system (Carbune et al. 2020) that powers Gboard on Android.
   - Google also exposes Gujarati (`gu`) through **ML Kit Digital Ink Recognition**: free, on‑device, **iOS and Android**, with downloadable language packs. That is both a strong baseline and a direct competitor for any third‑party keyboard.
   - **Apple has no Gujarati handwriting keyboard.** iOS offers handwriting keyboards only for Chinese Simplified/Traditional and Cantonese. Gujarati gets Alphabetic, InScript and Transliteration layouts, and Scribble doesn't support Gujarati.
   - **Gboard for iOS has no handwriting mode.** So on iPhone, a Gujarati handwriting keyboard is a real gap. It is only partly filled by small third‑party apps: "Handwriting Keyboard ™" (100+ languages, offline, probably built on ML Kit) and "Indicon" (launched Oct 2026, 14 Indic languages; its *keyboard* recognition needs internet).
4. **Recommended architecture for single‑character input:** a **compact CNN on rasterized ink** (48–64 px, optionally with direction/time channels). This is the approach Apple described for real‑time Chinese handwriting: a **1 MB** CNN on 48×48 input reached **87.4% top‑1 / 94.5% top‑4** on 3,755 CASIA classes.
   - A raster CNN is stroke‑order‑ and stroke‑count‑independent. It can also be trained on offline scans, font renders and rendered online ink together.
   - With about 500–1,500 output classes (barakhadi plus common conjuncts), expect **0.5–3 MB int8** and **<5 ms** latency on a phone.
   - Use a stroke‑sequence model (BiLSTM/Transformer on Bézier or resampled points, as Google does) only as an optional second model to ensemble.
5. **Data strategy:**
   - Synthesize from many Gujarati fonts by rendering, skeletonizing to pseudo‑strokes, then applying affine, elastic and sigma‑lognormal style jitter. Fonts‑2‑Handwriting (Prabhu et al. 2019) showed font‑only training transfers to real Gujarati digits.
   - Pretrain on **Devanagari (DHCD, 92k images, 46 classes)** and other Indic sets, then fine‑tune on real Gujarati.
   - Combine existing offline Gujarati sets with a purpose‑built stroke collection app.
   - Evaluate **top‑1 and top‑k (k = size of the candidate bar) on writer‑independent splits**.

---

## 1. Academic work on Gujarati handwriting recognition

### 1.1 Timeline and methods overview

| Era | Dominant methods | Typical scope |
|---|---|---|
| 2005–2012 | Zoning, profiles, chain codes, moments + kNN/MLP/SVM; zone identification; segmentation | Printed OCR, numerals, line and word segmentation |
| 2013–2018 | Hybrid hand‑crafted features (structural decomposition, HOG, GLCM, low‑level strokes) + SVM/kNN; first online (stroke) work | Numerals, ~34–45 base characters, first online datasets |
| 2018–2022 | CNNs (custom, VGG/ResNet/MobileNet transfer), LSTM on images, augmentation | Numerals and base characters, a few with modifiers |
| 2023–2026 | Transfer learning (EfficientNetV2, MobileNet), ViT ("GujFormer"), hierarchical multi‑branch CNNs, CRNN/BiLSTM‑CTC for words and lines, hybrid CNN‑LSTM‑Transformer + LM post‑correction | Barakhadi, conjuncts (186–446 classes), words and lines |

### 1.2 Offline (image) character and numeral recognition

| Year | Authors / title | Method | Classes / data | Reported result | Link |
|---|---|---|---|---|---|
| 2010 | A. A. Desai, *Gujarati handwritten numeral optical character reorganization through neural network*, Pattern Recognition 43(7) | Profile features + feed‑forward NN | 10 digits | n/v (widely cited at ~82%) | https://doi.org/10.1016/j.patcog.2010.01.008 |
| 2010 | A. A. Desai, *Handwritten Gujarati Numeral OCR using Hybrid Feature Extraction*, IPCV | Hybrid features | 10 digits | n/v | (IPCV'10 proceedings) |
| 2011 | M. Baheti, K. V. Kale et al., *Comparison of classifiers for Gujarati numeral recognition*, IJMI | PCA/affine moments + kNN/SVM/PCA | 10 digits | n/v | https://doi.org/10.9735/0975-2927.3.3.160-163 |
| 2013 | C. Patel, A. A. Desai, *Gujarati Handwritten Character Recognition Using Hybrid Method Based on Binary Tree‑Classifier and kNN*, IJERT | Structural binary tree + kNN | Base characters | n/v (~63% commonly cited) | — |
| 2013 | C. Patel, A. A. Desai, *Extraction of Characters and Modifiers from Handwritten Gujarati Words*, IJCA | Zone‑based segmentation of matras | Words → char + modifier | — | https://doi.org/10.5120/12719-9541 |
| 2015 | M. M. Goswami, S. K. Mitra, *Offline handwritten Gujarati numeral recognition using low‑level strokes*, IJAPR | Block histograms of endpoints, junctions, line and curve segments + kNN/SVM‑RBF | 10 digits; **14,000 samples, 140 writers** | **98.46%** (Gujarati), 98.65% (Devanagari) | https://doi.org/10.1504/ijapr.2015.075955 |
| 2015 | A. Vyas, M. Goswami, *Classification of handwritten Gujarati numerals*, ICACCI | Features + classifiers | 10 | n/v | https://doi.org/10.1109/icacci.2015.7275781 |
| 2015/17 | A. K. Sharma, D. Adhyaru, T. Zaveri et al., zoning and feature‑fusion numerals | Zoning, chain code, fusion + ML | 10 | n/v | https://doi.org/10.1109/nuicone.2015.7449632 ; https://doi.org/10.1504/ijcsyse.2017.083144 |
| 2017 | V. A. Naik, A. A. Desai (see online §1.3) | | | | |
| 2018 | D. S. Joshi, Y. R. Risodkar, *Deep Learning Based Gujarati Handwritten Character Recognition*, ICACCT | CNN | Base characters | n/v | https://doi.org/10.1109/icacct.2018.8529410 |
| 2019 | A. K. Sharma, P. Thakkar, D. Adhyaru, T. Zaveri, *Handwritten Gujarati Character Recognition Using Structural Decomposition Technique*, PRIA 29 | Structural decomposition, zone pattern matching, normalized cross‑correlation + SVM/NB | **20,500 samples** | Improvement over prior state of the art (exact % n/v) | https://doi.org/10.1134/s1054661819010061 |
| 2020 | J. Pareek, D. Singhania, R. R. Kumari, S. Purohit, *Gujarati Handwritten Character Recognition from Text Images*, Procedia CS 171 | MLP and CNN | Base characters + digits (self‑collected) | n/v (most‑cited recent Gujarati HCR paper, 71 cites) | https://doi.org/10.1016/j.procs.2020.04.055 |
| 2020 | P. J. Borad, P. J. Dethaliya, A. Mehta, *Augmentation based CNN for recognition of Handwritten Gujarati Characters*, INOCON | CNN + dropout + augmentation; data from primary‑school children | Base characters | 98.6% train / **94.8% test** | https://doi.org/10.1109/inocon50539.2020.9298192 |
| 2021 | B. Rajyagor, R. Rakholia, *Isolated Gujarati HCR using Deep Learning (LSTM)*, ICECCT | LSTM on images | "Complete set of Gujarati characters in Unicode", **~58,000 images** | **~97%** per class | https://doi.org/10.1109/icecct52121.2021.9616652 |
| 2021 | D. Shukla, A. A. Desai, *Extraction and Recognition of Handwritten Gujarati Characters and Numerals from Images Using Deep Learning*, AISC | CNN | Chars + digits | n/v | https://doi.org/10.1007/978-981-16-2123-9_51 |
| 2021 | P. D. Doshi, P. A. Vanjara, *A Comprehensive Survey on Handwritten Gujarati Character and Its Modifier Recognition Methods*, LNNS | Survey | — | — | https://doi.org/10.1007/978-981-16-0739-4_79 |
| 2022 | S. B. Suthar, A. R. Thakkar, *CNN‑Based OCR for Isolated Printed Gujarati Characters and Handwritten Numerals*, IJMEMS 7(5) | CNN‑PGC / CNN‑HGC | 36 consonants + 13 vowels (printed), 10 handwritten digits | 98.08% printed, **95.24% handwritten digits** | https://doi.org/10.33889/ijmems.2022.7.5.042 |
| 2022 | P. Goel, A. Ganatra, *Pre‑trained CNN framework for Handwritten Gujarati Digit Classification using Transfer Learning*, ICSSIT | ImageNet transfer | 10 | n/v | https://doi.org/10.1109/icssit53264.2022.9716483 |
| 2022 | P. J. Patel et al., *Offline HCR of Gujarati Characters Using CNN*, LNNS | CNN | Base characters | n/v | https://doi.org/10.1007/978-981-19-1122-4_44 |
| 2022 | P. D. Doshi, P. A. Vanjara, *Image Set Quality Optimization for Handwritten Gujarati Character and Its Modifier Recognition*, INDIACom | Data quality for char + modifier | — | n/v | https://doi.org/10.23919/indiacom54597.2022.9763144 |
| 2023 | P. Goel, A. Ganatra, *Handwritten Gujarati Numerals Classification Based on Deep CNNs Using Transfer Learning Scenarios*, IEEE Access 11 | 10 ImageNet backbones, three freeze/fine‑tune scenarios | 10 digits, **8,000 images (public on GitHub)** | EfficientNetV2S **97.92% test** | https://doi.org/10.1109/access.2023.3249787 |
| 2023 | Y. Zala, K. Limbachiya, A. K. Sharma, P. Shah, *Handwritten Gujarati Character Recognition Using ML and DL* | MobileNet/DenseNet/NASNetMobile features + XGBoost/RF/LR/… | ~14,000 numeral images | n/v | https://doi.org/10.2991/978-94-6463-136-4_76 |
| 2023 | K. Limbachiya, A. K. Sharma, P. Thakkar, D. Adhyaru, *Performance optimization for handwritten Gujarati alphanumeric script identification*, Sādhanā 48 | — | Alphanumeric | n/v | https://doi.org/10.1007/s12046-023-02307-9 |
| 2024 | D. Kothadiya, C. Bhatt et al., *GujFormer: A Vision Transformer‑Based Architecture for Gujarati HCR*, LNNS | ViT | n/v | n/v | https://doi.org/10.1007/978-981-99-9524-0_8 |
| 2024 | P. D. Doshi, P. A. Vanjara, *Gujarati handwritten character and modifiers recognition using deep hybrid classifier*, Proc. INSA | Hybrid DL (char + modifier) | Barakhadi‑style | n/v (related 2024 KUEY paper reports ~97%) | https://doi.org/10.1007/s43538-024-00309-7 |
| 2024 | S. B. Suthar, A. R. Thakkar, *Dataset Generation for Gujarati Language Using Handwritten Character Images*, Wireless Pers. Commun. | Dataset pipeline + CNN | n/v | κ = 0.981 | https://doi.org/10.1007/s11277-024-11369-9 |
| 2025 | J. B. Upadhyay, *Built a dataset of Gujarati isolated handwritten characters and recognition through deep learning*, IJARCS 16(1) | CNN | **46 classes (34 consonants + 12 vowels), 63,664 samples, 692 writers** (1,384 per class) | **89.51% test** | https://doi.org/10.26483/ijarcs.v16i1.7182 |
| 2025 | K. Limbachiya, A. K. Sharma, *A Two‑Level Multi‑Branch CNN Framework for Handwritten Gujarati Character Recognition*, IEEE Access | Hierarchical: coarse branch (consonant / vowel / numeral / conjunct), then fine classes; MobileNet / VGG16 / NASNet backbones | **186 classes × 600 samples** (incl. conjuncts) | **98.32%** (MobileNet) | https://doi.org/10.1109/access.2025.3639638 |
| 2025 | S. Shukla, P. Tanna, *Supervised ML for Recognition of Gujarati Handwritten Characters with Modifiers*, AIS | ML | Chars + modifiers | n/v | https://doi.org/10.1007/978-981-97-8669-5_8 |
| 2025 | M. Dalwadi, A. R. Mehta, *GujaratiHCR: A Hybrid DL Approach* (preprint) | U‑Net segmentation + CNN‑LSTM‑Transformer + BERT correction | Text | Qualitative claims | https://doi.org/10.21203/rs.3.rs-7338523/v1 |
| 2026 | J. B. Upadhyay, J. Nasriwala, *IOHGCRNet: An Efficient CNN for Isolated Offline Handwritten Gujarati Character Recognition*, LNNS | Efficient CNN | Probably the 46‑class set above | n/v | https://doi.org/10.1007/978-3-032-32476-4_23 |

**Surveys worth reading first:** Kathiriya & Goswami 2019 (i‑PACT) https://doi.org/10.1109/i-pact44901.2019.8960022 ; Doshi & Vanjara 2021 (above); Dalwadi 2025, *Detection of Gujarati Handwritten Characters using AI: Challenges, Opportunities, and Future Directions*, https://doi.org/10.52783/jisem.v10i24s.3913 ; Dholakia, Negi & Rama Mohan 2009, *Progress in Gujarati Document Processing and Character Recognition* (book chapter) https://doi.org/10.1007/978-1-84800-330-9_4.

### 1.3 Online (stroke‑based) Gujarati recognition (most relevant to the keyboard)

| Year | Paper | Method | Data | Result | Link |
|---|---|---|---|---|---|
| 2015 | C. C. Gohel, M. M. Goswami, V. Prajapati, *On‑line handwritten Gujarati character recognition using low level stroke*, ICIIP | Hierarchical histograms of 12 low‑level stroke features + 8 directional features, kNN | **"First" online Gujarati DB: 4,500 samples, 45 classes (37 chars + 8 numerals)** | 95% numerals, 93% chars, 90% combined | https://doi.org/10.1109/iciip.2015.7414753 |
| 2017 | V. A. Naik, A. A. Desai, *Online handwritten Gujarati character recognition using SVM, MLP, and k‑NN*, ICCCNT | Hybrid stroke features, SVM‑RBF best | 3,000 training samples; tested by 100 writers | **91.63%** (SVM‑RBF); 0.056 s/stroke | https://doi.org/10.1109/icccnt.2017.8203926 |
| 2018 | V. A. Naik, A. A. Desai, *Multi‑layer Classification Approach for Online Handwritten Gujarati Character Recognition*, AISC | Two‑layer (coarse, then fine) classification | n/v | n/v | https://doi.org/10.1007/978-981-13-1135-2_45 |
| 2018 | V. Naik, A. A. Desai, *Online Handwritten Gujarati Numeral Recognition Using SVM*, IJCSE | Zoning + chain‑code directional features per stroke | 2,000 samples, 200 writers; tested by 50 writers | 92.6 / **95.0** / 93.8% (linear / poly / RBF) | https://doi.org/10.26438/ijcse/v6i9.416421 |
| 2019 | V. A. Naik, A. A. Desai, *Online Handwritten Gujarati Character Recognition: Two‑Layer Classification Approach*, IJRAT | Two‑layer | n/v | n/v | https://doi.org/10.32622/ijrat.762019128 |
| 2019 | V. A. Naik, A. A. Desai, *Online Handwritten Gujarati Word Recognition*, IJCVIP 9(1) | Stroke‑based word recognition | n/v | n/v | https://doi.org/10.4018/ijcvip.2019010103 |

**Takeaway:** academic online Gujarati work stops at classical features with SVM/kNN on a few thousand samples. No published deep stroke model for Gujarati was found, and no public online Gujarati dataset. The only large production systems are Google's (§3.4).

### 1.4 Word / line recognition (offline)

- Paneri, Narang, Goswami 2017, *Offline handwritten Gujarati word recognition* (HOG + SVM/kNN on city names, holistic): https://doi.org/10.1109/iciip.2017.8313708
- Patel & Desai 2010/2011: line‑to‑word segmentation and zone identification: https://doi.org/10.1109/icsip.2010.5697455 , https://doi.org/10.1109/eait.2011.47
- Rajyagor & Rakholia 2021, *Tri‑level handwritten text segmentation for Gujarati*: https://doi.org/10.17485/ijst/v14i7.2146
- Parikh & Desai 2019, segmentation of frequent handwritten Gujarati conjuncts: https://doi.org/10.1109/iccubea47591.2019.9128510
- D. Patel, H. Maniar, J. M. Patel 2026, *CRNN with BiLSTM‑CTC for Robust Recognition of Gujarati Handwritten Words and Lines*, CCIS: https://doi.org/10.1007/978-3-032-22065-3_23
- **IIIT‑INDIC‑HW‑WORDS** (Gongidi & Jawahar, ICDAR 2021) has a **Gujarati split of 82,563 train / 17,643 val / 16,490 test word images**, with CRNN baselines: https://doi.org/10.1007/978-3-030-86337-1_30 . Mirrors on Hugging Face (`prthm29/Gujarati-Handwritten-Dataset`, `zarvin114/...`) are tagged Apache‑2.0, but the original CVIT release is research‑use. **Check the license before commercial use.**
- PLATTER (Kasuba et al. 2025) benchmarks six HTR models (CRNN, SAR, MASTER, PARSeq, …) on IIIT‑INDIC‑HW‑WORDS across 10 languages including Gujarati, and releases CHIPS (page level): https://arxiv.org/abs/2502.06172

### 1.5 Font and synthetic‑data work touching Gujarati

- Prabhu et al. 2019, **Fonts‑2‑Handwriting: Seed‑Augment‑Train** (ICLR workshop). Trained a CNN **only on font renders plus augmentation** and tested on real handwritten digits in Kannada, Tamil, **Gujarati**, Malayalam and Devanagari: https://arxiv.org/abs/1905.08633
- Bhatt, Nasriwala, Savant 2024, **Stroke‑based handwritten Gujarati font generation**. Rules for composing glyphs from strokes, with 84% OCR acceptance of synthesized glyphs: https://arxiv.org/abs/2404.03277 . Directly useful for designing a stroke‑level synthesizer.
- Bhuva & Mishra 2025, Gujarati OCR features on 23,100 font‑generated samples with shift and rotation augmentation; maatra handling is the main failure mode: https://doi.org/10.31449/inf.v49i28.8341

### 1.6 Publicly downloadable Gujarati handwriting data (found)

| Dataset | Type | Size / classes | Where | Notes |
|---|---|---|---|---|
| Gujarati handwritten digits (Goel & Ganatra) | Offline | 8,000 imgs, 10 classes, 256×256 | https://github.com/Parth-Goel/gujarati-handwritten-digit-dataset | Cite the repo |
| gujarati‑digits‑mnist | Offline | 8,000, 28×28 | https://github.com/ranjitparmar/gujarati-digits-mnist | |
| **Gujarati‑Handwritten‑Characters‑Dataset** (MKPTechnicals / Meet1265) | Offline (scanned forms + cropped boxes) | **432 classes**: 12 vowels (incl. અં) + 35 consonant bases (32 consonants without ઙ/ઞ, plus ક્ષ, ત્ર, જ્ઞ) × 12 barakhadi forms | https://github.com/MKPTechnicals/Gujarati-Handwritten-Characters-Dataset ; https://huggingface.co/datasets/Meet1265/Gujarati-Handwritten-Characters-Dataset ; Kaggle `meet1265/gujarati-handwritten-characters-dataset` | Probably few writers (HF tag 1K–10K). Good class taxonomy template. License unclear. |
| Bhavi15 project | Offline | 31,735 imgs, "446 characters" + digits | https://github.com/Bhavi15/Gujarati_Handwritten_Character_Recognition_System | 93.4% CNN; data availability unclear |
| IIIT‑INDIC‑HW‑WORDS (Gujarati) | Offline words | ~117k word images | CVIT / HF mirrors | Research license |
| Upadhyay 2025 | Offline | 63,664 samples, 46 classes, 692 writers | Not confirmed public | Ask the authors |
| Limbachiya & Sharma 2025 | Offline | 186 classes × 600 | Not confirmed public | Ask the authors |
| Online Gujarati (Gohel 2015; Naik & Desai 2017–19) | **Online** | 2k–4.5k | Not public | Ask the authors |

---

## 2. Gujarati script specifics relevant to recognition

### 2.1 Inventory (Unicode block U+0A80–U+0AFF)

- **Block:** 128 code points, **91 assigned** as of Unicode 18.0 (75 in 1.0; +6 in 10.0, 2017). Derived from ISCII‑1988, so it lines up code point for code point with the Devanagari block (U+0900). That makes transliteration and cross‑script label mapping trivial. Chart: https://www.unicode.org/charts/PDF/U0A80.pdf
- **Vowels (સ્વર):** અ આ ઇ ઈ ઉ ઊ ઋ એ ઐ ઓ ઔ, plus candra ઍ ઑ, plus rare ૠ ઌ ૡ. Anusvara ં, visarga ઃ and candrabindu ઁ are marks. Pedagogical charts list 12–13 vowels including અં and અઃ. **Visual note:** આ, ઓ, ઔ, ઍ and ઑ are built on the અ glyph plus vowel signs, so they share most of their strokes.
- **Consonants (વ્યંજન):** 34 basic (ક … હ, plus ળ), and the traditional conjunct letters **ક્ષ, જ્ઞ** (often ત્ર, શ્ર too). Wikipedia's chart: 13 vowels, 34 consonants, 3 conjunct consonants, 13 vowel diacritics, 6 other diacritics, 10 digits. ઙ and ઞ are rare in modern text; the MKP dataset omits them.
- **Vowel signs (માત્રા):** ા િ ી ુ ૂ ૃ ૄ ૅ ે ૈ ૉ ો ૌ, plus virama ્ and nukta ઼.
- **Digits:** ૦ ૧ ૨ ૩ ૪ ૫ ૬ ૭ ૮ ૯ (U+0AE6–0AEF). Also ૐ (U+0AD0), ૱ rupee sign (U+0AF1), and ૰ abbreviation sign.

### 2.2 No shirorekha (headline)

Gujarati descends from Nagari/Devanagari but **drops the shirorekha** (the horizontal headline) and the vertical stem bar on many letters. Consequences:

- Devanagari features and segmentation tricks that rely on the headline (zone splitting, headline removal) don't transfer directly.
- Characters are **visually disconnected and more rounded** (curves, loops), and a word is a sequence of separate blobs. This makes **isolated‑character input natural**: users already write aksharas as separate units.
- When transferring from Devanagari images (DHCD), the headline is a domain gap. One cheap experiment is to erase the top rows or the headline from DHCD samples during pretraining. This idea is untested.

### 2.3 Barakhadi (consonant + vowel sign) composition

- A syllable (akshara) = consonant (+ virama + consonant …) + optional matra + optional anusvara/visarga. Unicode stores it in **logical order** (e.g. કિ = U+0A95 U+0ABF) even though **િ is drawn to the left** of the consonant.
- The standard **barakhadi** grid is 12 forms per consonant (bare, ા િ ી ુ ૂ ે ૈ ો ૌ ં ઃ). That gives 34–37 consonants × 12 ≈ **408–444 syllable classes**, plus vowels and digits.
- **Irregular forms you must label explicitly:**
  - ru/rū ligatures રુ and રૂ, where the u‑sign attaches mid‑letter
  - જી, which has a distinctive joined form
  - the reph (ર્ above the next consonant)
  - half forms in conjuncts (e.g. સ્ત, ન્ય), stacked or ligated conjuncts (દ્ધ, દ્ય, ટ્ટ, હ્મ), and ર‑forms (પ્ર, ક્ર)
- **Stroke‑order variation:** the left‑hand i‑matra (િ) may be written before or after the consonant. Anusvara dots and matras are usually written last but not always. This is a strong reason to prefer **stroke‑order‑independent** recognizers (raster CNNs) for a keyboard.

### 2.4 Confusable pairs (to check against your own confusion matrix)

Gujarati HCR papers repeatedly blame errors on "visually similar" characters; Limbachiya & Sharma 2025 built a hierarchical CNN specifically to confine them. The pairs below are commonly cited or visually obvious, but validate them empirically:

- **ઘ / ધ** (gha / dha), **ડ / ઙ** (ḍa / ṅa), **ઠ / ઢ**, **બ / ભ**, **ય / થ**, **વ / લ / ત** in fast handwriting
- **Letter vs digit:** **ર / ૨** (ra / 2), **પ / ૫** (pa / 5), **ઠ / ૦**, **૭ / ૯**, **૬ / ૯** depending on writer. For a keyboard, a digits/letters mode switch or LM context resolves most of these.
- **Matra pairs:** િ/ી (short/long i), ુ/ૂ, ે/ૈ, ો/ૌ, and anusvara dot vs noise. These differ only in a small hook or extra stroke, so input resolution must keep the matras: avoid downscaling below about 48 px and don't crop them away.

### 2.5 Implications for the class set

- **Option A, flat cluster classes (recommended for v1):** one class per drawn unit, labelled with its Unicode string. About 12 vowels + 10 digits + ~432 barakhadi + 50–300 frequent conjunct(+matra) forms + a few signs ≈ **500–800 classes**. Apple shows CNNs scale to 30k classes on‑device, so this is small. The candidate bar shows the top‑k strings directly.
- **Option B, factorized:** heads for base consonant/conjunct, matra and anusvara/visarga, combined by product of probabilities. Data‑efficient and generalizes to unseen combinations, but needs post‑hoc consistency rules (e.g. રુ). A good **auxiliary loss** on top of Option A: shared trunk, flat head plus factor heads.
- Also add a **"partial / not yet a character"** or **"continue writing"** state, and gestures (space, backspace scratch). ML Kit exposes gesture classifiers with `-x-gesture` tags for the same reason.

---

## 3. Closely related Indic work and big‑tech systems

### 3.1 Devanagari

- **DHCD** (Acharya, Pant, Gyawali, SKIMA 2015): **92,000 images, 46 classes** (36 consonants + 10 digits), 2,000 per class, 32×32 (28×28 + 2 px pad), 85/15 split. Deep CNN with dropout and dataset increment: **98.47%**. https://doi.org/10.1109/skima.2015.7400041 ; UCI: https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset
- Aneja & Aneja 2019, ImageNet transfer on DHCD (Inception V3 99%, AlexNet 98%): https://arxiv.org/abs/1909.08774
- **IIIT‑HW‑Dev** (Dutta, Krishnan, Mathew, Jawahar, DAS 2018). Word‑level; shows that **synthetic data + cross‑lingual transfer** help low‑resource Indic HTR: https://doi.org/10.1109/das.2018.69 ; also Dutta et al. ICFHR 2018 (Telugu/Bangla/Devanagari word spotting): https://doi.org/10.1109/icfhr-2018.2018.00015 ; synthetic Indic HW data: https://arxiv.org/abs/1804.06254
- Online Devanagari: HP Labs isolated Devanagari character and word datasets (below); Kopparapu et al. 2014 framework https://arxiv.org/abs/1410.6909 ; fuzzy directional features https://arxiv.org/abs/1504.01488

### 3.2 Bangla

- **BanglaLekha‑Isolated** (Biswas et al. 2017): **84 classes** (50 basic + 10 digits + 24 compound), ~2,000 samples each, **166,105 images**. https://doi.org/10.1016/j.dib.2017.03.035 ; arXiv https://arxiv.org/abs/1703.10661
- **CMATERdb** (Jadavpur Univ.): CMATERdb1 documents https://doi.org/10.1007/s10032-011-0148-6 ; isolated compound characters benchmark (Das et al. IJDAR 2015) https://doi.org/10.1007/s10032-014-0222-y
- Lightweight CNN baselines: BornoNet https://doi.org/10.1016/j.procs.2018.10.426 ; Bengali HCR with ResNet‑50 transfer https://arxiv.org/abs/1902.11133

### 3.3 Tamil and HP Labs online data (actual stroke data)

- **HPL Isolated Handwritten Tamil Character Dataset**: ~500 samples × **156 Tamil characters**, collected on HP TabletPCs in **UNIPEN** (online) format, with offline TIFF renders. Used for the **IWFHR 2006** Tamil competition (train ~300/char, test ~170/char = 26,926 samples). Research‑only license. http://lipitk.sourceforge.net/datasets/tamilchardata.htm
- HP Labs India also released **isolated Telugu and Devanagari character** datasets and Tamil/Devanagari word datasets (all online): http://lipitk.sourceforge.net/hpl-datasets.htm . Background on collecting Indic online data: Bhaskarabhatla & Madhvanath, LREC 2004, https://doi.org/10.63317/58utgfkytti7 . **These are the best public online Indic stroke corpora for pretraining a stroke model**, though there is no Gujarati.
- Offline Tamil CNN benchmark on HPL data: Kavitha & Srimathi 2019 https://doi.org/10.1016/j.jksuci.2019.06.004

### 3.4 Google online handwriting recognition (Gboard, ML Kit)

- **Keysers et al. 2017, "Multi‑Language Online Handwriting Recognition", IEEE TPAMI 39(6).** Segment‑and‑decode system: oversegmentation → character hypotheses → feature functions + LM → beam search, with trainable segmentation and MER training. **22 scripts / 97 languages**. Runs in the cloud and on device; used in Google Translate and Android input. https://doi.org/10.1109/TPAMI.2016.2572693
- **Carbune, Gonnet, Deselaers et al. 2020, "Fast multi‑language LSTM‑based online handwriting recognition", IJDAR 23.** arXiv https://arxiv.org/abs/1902.10525 ; https://doi.org/10.1007/s10032-020-00350-4
  - **102 languages, including Gujarati** (listed under "languages with distinct scripts")
  - **Input:** normalized touch points converted to **cubic Bézier curves** (10‑d per curve, sequences ~4× shorter than raw points)
  - **Model:** **stack of BiLSTMs (5 layers × 64 units is "sufficient")** + softmax + **CTC**; no convolutions; one model per script
  - **Decoding:** beam search with character n‑gram LM, word LM and "character class" feature functions, weights tuned by Bayesian optimization
  - **Results:** **20–40% relative error reduction** vs segment‑and‑decode and **~10× faster**. Per‑script models have **~1.8–7.7M parameters**; latency ~13–30 ms per item on a Xeon CPU (vs 139–389 ms before).
- **Google Research blog (Mar 2019), "RNN‑Based Handwriting Recognition in Gboard":** Google Handwriting Input (2015) launched with 82 languages, and Gboard Android gained handwriting in 100+ languages in 2018. Models are converted to **TensorFlow Lite with weights quantized during training** to run on device. https://research.google/blog/rnn-based-handwriting-recognition-in-gboard/
- **ML Kit Digital Ink Recognition** (developer SDK, **Android and iOS**, on‑device): 300+ languages and 25+ writing systems, gesture classifiers, emoji and shape recognizers, **language packs downloaded on demand**. The base‑model list includes **`gu` (Gujarati, Gujarati script)**, `gu-Latn`, and `gu-x-gesture`. Input is an `Ink` object (strokes of timestamped points); an optional "pre‑context" string improves accuracy. https://developers.google.com/ml-kit/vision/digital-ink-recognition ; https://developers.google.com/ml-kit/vision/digital-ink-recognition/base-models
  - **Implication:** a developer can ship a Gujarati handwriting keyboard on iOS today using ML Kit. That is likely what the "Handwriting Keyboard ™" iOS app does. Your custom model must beat it on single‑character accuracy, latency, size, offline use, or UX (e.g. barakhadi‑aware candidates) to justify itself. Use ML Kit as a **baseline in your evaluation**, and review its terms before using its outputs for anything beyond evaluation.
- Newer Google research: **InkSight** (offline‑to‑online conversion with VLMs; could generate pseudo‑strokes from offline Gujarati scans), https://arxiv.org/abs/2402.05804 ; Fadeeva et al. 2024, representing online ink for VLMs, https://arxiv.org/abs/2402.15307
- **Google Input Tools (web/Chrome):** Gujarati is offered as Transliteration, InScript and Phonetic, but **not Handwriting** (its handwriting covers "50+ languages"). https://www.google.com/inputtools/help/languages.html

### 3.5 Word‑level Indic datasets and OCR projects

- **IIIT‑INDIC‑HW‑WORDS** (CVIT, IIIT Hyderabad): ~776k–1M word images across 10 Indic languages incl. **Gujarati (82.5k train)**. See §1.4. Follow‑ups: Mondal & Jawahar 2022 (global semantic info) https://doi.org/10.1007/978-3-031-21648-0_25 ; **SemiHastakshar** (semi‑supervised Indic HTR, 2025) https://doi.org/10.1145/3774521.3774605 ; Bhunia et al. cross‑language word recognition https://arxiv.org/abs/1712.06908 ; AFDM adversarial augmentation for low‑resource scripts https://arxiv.org/abs/1811.01396
- **PLATTER/CHIPS** (IIT Bombay, 2025): page‑level Indic HTR benchmark. https://arxiv.org/abs/2502.06172
- **Tesseract** `guj` LSTM model for printed Gujarati (tessdata_best `guj.traineddata`, 8.1 MB): https://github.com/tesseract-ocr/tessdata_best . Evaluations: Joshi & Arolkar 2024 https://doi.org/10.1109/icicv62344.2024.00022 . Not for handwriting, but useful for rendering and labelling sanity checks.
- **AI4Bharat:** its site lists OCR and document layout as "coming soon / early stage". No Gujarati handwriting model was found. https://ai4bharat.iitm.ac.in/
- **Bhashini** (Govt. of India): language platform with OCR services. No details on Gujarati handwriting could be fetched (site is JS‑only). Treat as unverified.
- Hugging Face: several Gujarati printed‑OCR VLM fine‑tunes (e.g. `AlphJain/qwen2.5-7b-finetuned-gujarati-ocr`, `ftaxats/gujarati-ocr-svtr`). None target single‑character handwriting.

### 3.6 Chinese / large‑inventory on‑device character recognition (architecture prior art)

- **Apple, "Real‑Time Recognition of Handwritten Chinese Characters Spanning a Large Inventory of 30,000 Characters"** (Apple ML Journal 2017; ICASSP 2020 version):
  - **Approach:** image‑based CNN on **48×48** rasterized online ink, chosen deliberately for **stroke‑order robustness** and model size; elastic‑deformation augmentation. The UI shows **4 candidates**, so they optimize **top‑4**.
  - **3,755 classes:** **1 MB model → 87.4% top‑1 / 94.5% top‑4 / 98.1% top‑10**. With more in‑house data, 15 MB → 88.4 / 96.5 / 98.3. Scaled to ~30k classes while staying real time on iPhone, iPad and Watch.
  - Links: https://machinelearning.apple.com/research/handwriting ; https://doi.org/10.1109/icassp40776.2020.9053084
- Zhang, Bengio, Liu 2017, *Online and offline handwritten Chinese character recognition: A comprehensive study and new benchmark*. **directMap / path‑signature** feature maps let a CNN on raster input use online trajectory information: https://doi.org/10.1016/j.patcog.2016.08.005
- Xiao, Jin et al. 2017, *Building fast and compact CNNs for offline HCCR*: low‑rank decomposition + pruning gives a 3,755‑class model of about 2.3 MB: https://doi.org/10.1016/j.patcog.2017.06.032
- Sketch recognition analogues (vector strokes → raster CNN vs RNN): Sketch‑R2CNN https://doi.org/10.1109/tvcg.2020.2987626

---

## 4. Existing products (as of Dec 2026)

| Product | Platform | Gujarati handwriting? | Notes |
|---|---|---|---|
| **Gboard** | Android | **Yes** (Gujarati is in Google's 102‑language online HWR system; enable Handwriting per language in Gboard settings) | On‑device TFLite BiLSTM‑CTC. Writes whole words/lines, not one character at a time. Google's help page doesn't list languages, so verify on a device. https://support.google.com/gboard/answer/9108773 |
| **Gboard** | iOS | **No handwriting mode at all** | Gujarati typing only (App Store description lists Gujarati, no handwriting) |
| **Google Handwriting Input** (standalone app, 2015) | Android | Was available (82 languages at launch) | Play listing `com.google.android.apps.handwriting.ime` now returns 404, so it looks delisted; functionality moved into Gboard |
| **Google ML Kit Digital Ink** | iOS + Android SDK | **Yes (`gu`)** | Free, on‑device, downloadable packs. The obvious baseline. |
| **Google Input Tools** | Web / Chrome | No (Gujarati: transliteration / InScript / phonetic only) | |
| **Apple iOS / iPadOS 27** | iOS | **No** | QuickType has Gujarati Alphabetic, InScript and Transliteration. Handwriting keyboards exist only for Chinese (Simplified, Traditional) and Cantonese. Scribble, Searchable Handwriting and Smart Script don't include Gujarati or any Indic script (only "English (India)"). https://www.apple.com/ios/feature-availability/ |
| **Microsoft** | Windows | Not found | The Windows handwriting panel and Ink Recognizer support a limited language list; no evidence of Gujarati. The Azure Ink Recognizer API was retired. Treat as unsupported unless verified. |
| **"Handwriting Keyboard ™"** (indie developer) | iOS | **Yes** (claims 100+ languages incl. Gujarati, offline) | Language list matches Google's, so it is probably ML Kit‑based. https://apps.apple.com/in/app/handwriting-keyboard/id1360599939 |
| **Indicon: Handwriting Keyboard** (Arkade Club, launched Oct 2026) | iOS | **Yes** (14 Indic languages incl. Gujarati) | **Keyboard recognition needs internet and Full Access**; offline models only inside the app. Very new (4 ratings). https://apps.apple.com/in/app/indicon-handwriting-keyboard/id6821324910 |
| Desh Gujarati Keyboard, Indic Keyboard, KeyNounce, etc. | iOS / Android | No (transliteration / typing) | The large incumbents in Gujarati input are transliteration keyboards |
| Gujarati tracing / learning apps (Gujarati 101, Learn Gujarati: Kids, …) | iOS | Tracing, not recognition | Possible partners or data sources; "Learn Gujarati: Kids" traces stroke by stroke in correct order |

**Positioning implication:** on iOS, a polished **on‑device, offline, private, one‑character‑at‑a‑time Gujarati keyboard with a barakhadi‑aware candidate bar** has little direct competition. The one direct competitor that works offline in the keyboard is probably a generic ML Kit wrapper. Remember that iOS keyboard extensions have a **memory limit, commonly cited as about 48–70 MB**, so a model of about 1–5 MB plus a small LM is comfortable.

---

## 5. Recommendations

### 5.1 Architecture for the on‑device single‑character recognizer

**Primary: compact CNN on rasterized strokes (the Apple‑style approach).**

- **Input:** normalize ink (bounding box → keep aspect ratio, centre, pad) and render at **64×64** (48×48 minimum; matras and dots need resolution) with a **constant stroke width**. Matching widths lets the model share data with skeletonized and re‑rendered offline scans.
- **Optional extra channels** that cost almost nothing and recover online information:
  - 4–8 **direction maps** (directMap)
  - a **time/order** channel (pixel intensity = normalized timestamp)
  - **pen‑up/down** endpoint maps
  
  Zhang/Bengio/Liu found such maps help online HCCR substantially. Use dropout on the extra channels so the model doesn't over‑rely on stroke order.
- **Backbone:** a small ResNet or MobileNetV3/EfficientNet‑Lite‑style network, ~6–10 conv layers, 32→256 channels, global average pooling, then a linear layer to N classes. With **N ≈ 500–1,000 classes** expect **~0.5–2M parameters → ~0.5–2 MB int8** (Apple: 1 MB for 3,755 classes).
- **Runtime:** Core ML (ANE) / TFLite or LiteRT (NNAPI/GPU). Latency well under 5 ms; run recognition on every pen‑up for live candidates.
- **Heads:** flat softmax over Unicode‑string classes (Option A, §2.5), plus **auxiliary factor heads** (base consonant, matra, anusvara/visarga, digit‑vs‑letter) during training. A **hierarchical coarse head** (vowel / consonant / conjunct / digit) is in the spirit of Limbachiya & Sharma 2025, who found it confines confusions.
- **Why not stroke‑sequence first:** Gujarati users vary in stroke order and count (matra timing, dots), and per‑writer order data is scarce. Raster CNNs also let you train on offline Gujarati sets, DHCD and font renders. Google's BiLSTM‑CTC shines for **multi‑character / word** input with an LM; for one akshara at a time the CNN is simpler, smaller and order‑agnostic.

**Secondary (v2, optional):** stroke‑sequence model.

- Resample points (or Bézier‑fit like Carbune et al.); features (dx, dy, dt, pen‑up).
- **3–5 BiLSTM/GRU layers × 64 units** or a 4‑layer, 128‑d Transformer encoder; classification over the same classes, or CTC if you later allow multi‑akshara writing.
- **Ensemble** its logits with the CNN (late fusion) for a likely 1–3 point top‑1 gain on confusable pairs. Pretrain on HPL Tamil/Devanagari/Telugu UNIPEN data.

### 5.2 Top‑k candidates and the candidate bar

- **Optimize top‑k, not just top‑1:** k = number of visible candidate slots (Apple used 4). Report CR(1), CR(k), CR(10).
- Calibrate softmax (temperature scaling) and use **confidence‑based UI**: auto‑commit only above a threshold, otherwise wait.
- **Rerank with context:** a tiny akshara n‑gram or word‑prefix LM over the committed text (Gujarati Wikipedia / IndicCorp), combined log‑linearly as in Google's decoder feature functions.
- **Fill the bar with structured alternatives:** if the top hypothesis is કિ, also offer siblings (કી, ક, કિં) taken from factor‑head probabilities. That turns near‑misses on matras into one‑tap fixes. Add digit/letter swap candidates for ર/૨ and પ/૫ pairs.
- Support **incremental composition**: let the user draw the base consonant, then a matra stroke, and update the cluster. This mirrors how the Chinese keyboard updates on each stroke.
- Personalization (on‑device): cache per‑user prototypes from accepted candidates and add a kNN term over embeddings. Cheap, private, and effective for idiosyncratic writers.

### 5.3 Data plan

1. **Class inventory:**
   - Start from the MKP 432‑class barakhadi grid
   - Add ઙ/ઞ forms, ઍ/ઑ candra vowels, digits, ૐ, and anusvara/visarga variants
   - Add the **~100–300 most frequent conjuncts**: rank by frequency in a Gujarati text corpus and keep enough to cover about 99% of akshara tokens
2. **Synthetic, from fonts:**
   - Render each class in **20–40 Gujarati fonts**, including Google Fonts families such as Noto Sans/Serif Gujarati, Hind Vadodara, Mukta Vaani, Baloo Bhai 2, Anek Gujarati, Rasa, Farsan, Kumar One, and Shrikhand, plus any handwriting‑style Gujarati fonts.
   - Skeletonize, then vectorize into pseudo‑strokes.
   - Apply affine (rotate ±15°, shear, scale), elastic, and **per‑stroke jitter** (sigma‑lognormal or spline perturbation of control points), random stroke width, and random stroke order and splits.
   - Render to the same raster format as live ink. Prabhu et al. 2019 showed font‑only training transfers to real Gujarati digits; Bhatt et al. 2024 give stroke rules for Gujarati glyphs.
3. **Transfer learning:**
   - Pretrain the CNN on **DHCD (92k) + BanglaLekha (166k) + HPL online renders + Gujarati synthetic data**.
   - Then fine‑tune on real Gujarati. Cross‑lingual transfer is documented to help Indic HTR (Dutta et al. 2018; Bhunia et al. 2018).
   - Because Gujarati lacks the headline, consider headline‑erasure augmentation on Devanagari pretraining data. This is speculative, so A/B test it.
4. **Existing offline Gujarati data:** MKP 432‑class set, Goel digits, and author‑requested sets (Upadhyay 46‑class/692 writers; Limbachiya 186‑class; Gohel/Naik online). Skeletonize and re‑render to match live ink.
5. **Collect real online data (essential):**
   - Build a small iOS/Android collection app (prompt akshara → capture timestamped strokes, device, finger vs stylus).
   - Target **≥100–300 writers** across ages. Even ~30–50 samples per class per 100 writers gives tens of thousands of samples.
   - Use **writer‑disjoint train/val/test splits**. Most Gujarati papers don't, so their 95–98% numbers aren't comparable to real‑world use.
6. **Bootstrapping labels:** run ML Kit `gu` and your model on collected free‑writing to propose labels, then do human verification (check ML Kit terms first).

### 5.4 Expected numbers (rough planning targets)

- Model: **~1–3 MB int8**, **<5 ms/inference** on a 2020+ phone, ~500–1,000 classes.
- **Accuracy, writer‑independent:**
  - Base characters (≈50 classes): 95–98% top‑1
  - Full barakhadi + conjuncts (≈500–800 classes): **85–92% top‑1, ≥97% top‑4/5**
  
  This extrapolates from Apple's 3,755‑class result and Gujarati literature; confusable matras dominate the residual errors. Context LM reranking typically adds a few points to top‑1.
- **Benchmarks to report:** top‑1/4/10, per‑class confusion (focus on §2.4 pairs), latency, model size, and the **ML Kit `gu` baseline** on the same test set.

---

## 6. References (consolidated)

**Gujarati – offline**
1. Desai, A. A. (2010). Gujarati handwritten numeral optical character reorganization through neural network. *Pattern Recognition* 43(7). https://doi.org/10.1016/j.patcog.2010.01.008
2. Patel, C., Desai, A. A. (2013). Extraction of Characters and Modifiers from Handwritten Gujarati Words. *IJCA*. https://doi.org/10.5120/12719-9541
3. Goswami, M. M., Mitra, S. K. (2015). Offline handwritten Gujarati numeral recognition using low‑level strokes. *IJAPR*. https://doi.org/10.1504/ijapr.2015.075955
4. Vyas, A. N., Goswami, M. M. (2015). Classification of handwritten Gujarati numerals. *ICACCI*. https://doi.org/10.1109/icacci.2015.7275781
5. Sharma, A. K., Adhyaru, D. M., Zaveri, T. (2015). Comparative analysis of zoning based methods for Gujarati handwritten numeral recognition. *NUiCONE*. https://doi.org/10.1109/nuicone.2015.7449632
6. Paneri, P. R., Narang, R., Goswami, M. M. (2017). Offline handwritten Gujarati word recognition. *ICIIP*. https://doi.org/10.1109/iciip.2017.8313708
7. Joshi, D. S., Risodkar, Y. R. (2018). Deep Learning Based Gujarati Handwritten Character Recognition. *ICACCT*. https://doi.org/10.1109/icacct.2018.8529410
8. Sharma, A. K., Thakkar, P., Adhyaru, D. M., Zaveri, T. (2019). Handwritten Gujarati Character Recognition Using Structural Decomposition Technique. *Pattern Recognit. Image Anal.* 29. https://doi.org/10.1134/s1054661819010061
9. Kathiriya, K. B., Goswami, M. M. (2019). Gujarati Text Recognition: A Review. *i‑PACT*. https://doi.org/10.1109/i-pact44901.2019.8960022
10. Pareek, J., Singhania, D., Kumari, R. R., Purohit, S. (2020). Gujarati Handwritten Character Recognition from Text Images. *Procedia CS* 171. https://doi.org/10.1016/j.procs.2020.04.055
11. Borad, P. J., Dethaliya, P. J., Mehta, A. (2020). Augmentation based CNN for recognition of Handwritten Gujarati Characters. *INOCON*. https://doi.org/10.1109/inocon50539.2020.9298192
12. Rajyagor, B., Rakholia, R. (2021). Isolated Gujarati HCR using Deep Learning (LSTM). *ICECCT*. https://doi.org/10.1109/icecct52121.2021.9616652
13. Rajyagor, B., Rakholia, R. (2021). Tri‑level handwritten text segmentation techniques for Gujarati language. *IJST*. https://doi.org/10.17485/ijst/v14i7.2146
14. Doshi, P. D., Vanjara, P. A. (2021). A Comprehensive Survey on Handwritten Gujarati Character and Its Modifier Recognition Methods. *LNNS*. https://doi.org/10.1007/978-981-16-0739-4_79
15. Shukla, D., Desai, A. A. (2021). Extraction and Recognition of Handwritten Gujarati Characters and Numerals from Images Using Deep Learning. *AISC*. https://doi.org/10.1007/978-981-16-2123-9_51
16. Suthar, S. B., Thakkar, A. R. (2022). CNN‑Based OCR for Isolated Printed Gujarati Characters and Handwritten Numerals. *IJMEMS* 7(5). https://doi.org/10.33889/ijmems.2022.7.5.042
17. Goel, P., Ganatra, A. (2022). A Pre‑Trained CNN based framework for Handwritten Gujarati Digit Classification using Transfer Learning. *ICSSIT*. https://doi.org/10.1109/icssit53264.2022.9716483
18. Patel, P. J. et al. (2022). Offline Handwritten Character Recognition of Gujarati Characters Using CNN. *LNNS*. https://doi.org/10.1007/978-981-19-1122-4_44
19. Goel, P., Ganatra, A. (2023). Handwritten Gujarati Numerals Classification Based on Deep CNNs Using Transfer Learning Scenarios. *IEEE Access* 11. https://doi.org/10.1109/access.2023.3249787
20. Zala, Y., Limbachiya, K., Sharma, A. K., Shah, P. (2023). Handwritten Gujarati Character Recognition Using ML and DL. https://doi.org/10.2991/978-94-6463-136-4_76
21. Limbachiya, K., Sharma, A. K., Thakkar, P., Adhyaru, D. M. (2023). Performance optimization for handwritten Gujarati alphanumeric script identification. *Sādhanā*. https://doi.org/10.1007/s12046-023-02307-9
22. Kothadiya, D., Bhatt, C., Chaudhari, A., Sinojiya, N. (2024). GujFormer: A Vision Transformer‑Based Architecture for Gujarati HCR. *LNNS*. https://doi.org/10.1007/978-981-99-9524-0_8
23. Doshi, P. D., Vanjara, P. A. (2024). Gujarati handwritten character and modifiers recognition using deep hybrid classifier. *Proc. INSA*. https://doi.org/10.1007/s43538-024-00309-7
24. Suthar, S. B., Thakkar, A. R. (2024). Dataset Generation for Gujarati Language Using Handwritten Character Images. *Wireless Pers. Commun.* https://doi.org/10.1007/s11277-024-11369-9
25. Upadhyay, J. B. (2025). Built a dataset of Gujarati isolated handwritten characters and recognition through deep learning. *IJARCS* 16(1). https://doi.org/10.26483/ijarcs.v16i1.7182
26. Limbachiya, K., Sharma, A. K. (2025). A Two‑Level Multi‑Branch CNN Framework for Handwritten Gujarati Character Recognition. *IEEE Access*. https://doi.org/10.1109/access.2025.3639638
27. Shukla, S., Tanna, P. (2025). Supervised ML for Recognition of Gujarati Handwritten Characters with Modifiers. https://doi.org/10.1007/978-981-97-8669-5_8
28. Dalwadi, M., Mehta, A. R. (2025). GujaratiHCR (preprint). https://doi.org/10.21203/rs.3.rs-7338523/v1
29. Dalwadi, M. (2025). Detection of Gujarati Handwritten Characters using AI: Challenges, Opportunities, and Future Directions. *JISEM*. https://doi.org/10.52783/jisem.v10i24s.3913
30. Upadhyay, J. B., Nasriwala, J. (2026). IOHGCRNet. *LNNS*. https://doi.org/10.1007/978-3-032-32476-4_23
31. Patel, D., Maniar, H., Patel, J. M. (2026). CRNN with BiLSTM‑CTC for Robust Recognition of Gujarati Handwritten Words and Lines. *CCIS*. https://doi.org/10.1007/978-3-032-22065-3_23
32. Dholakia, J., Negi, A., Rama Mohan, S. (2009). Progress in Gujarati Document Processing and Character Recognition. https://doi.org/10.1007/978-1-84800-330-9_4 ; (2005) Zone identification in printed Gujarati text, *ICDAR*. https://doi.org/10.1109/icdar.2005.258

**Gujarati – online / synthetic**

33. Gohel, C. C., Goswami, M. M., Prajapati, V. (2015). On‑line handwritten Gujarati character recognition using low level stroke. *ICIIP*. https://doi.org/10.1109/iciip.2015.7414753
34. Naik, V. A., Desai, A. A. (2017). Online handwritten Gujarati character recognition using SVM, MLP, and K‑NN. *ICCCNT*. https://doi.org/10.1109/icccnt.2017.8203926
35. Naik, V. A., Desai, A. A. (2018). Multi‑layer Classification Approach for Online Handwritten Gujarati Character Recognition. *AISC*. https://doi.org/10.1007/978-981-13-1135-2_45
36. Naik, V., Desai, A. A. (2018). Online Handwritten Gujarati Numeral Recognition Using SVM. *IJCSE*. https://doi.org/10.26438/ijcse/v6i9.416421
37. Naik, V. A., Desai, A. A. (2019). Online Handwritten Gujarati Word Recognition. *IJCVIP*. https://doi.org/10.4018/ijcvip.2019010103
38. Prabhu, V. U. et al. (2019). Fonts‑2‑Handwriting: A Seed‑Augment‑Train framework for universal digit classification. https://arxiv.org/abs/1905.08633
39. Bhatt, P. P., Nasriwala, J. V., Savant, R. R. (2024). Stroke‑Based Handwritten Gujarati Font Generation. https://arxiv.org/abs/2404.03277

**Indic datasets and related**

40. Acharya, S., Pant, A. K., Gyawali, P. K. (2015). Deep learning based large scale handwritten Devanagari character recognition (DHCD). *SKIMA*. https://doi.org/10.1109/skima.2015.7400041 ; UCI: https://archive.ics.uci.edu/dataset/389
41. Aneja, N., Aneja, S. (2019). Transfer Learning using CNN for Handwritten Devanagari Character Recognition. https://arxiv.org/abs/1909.08774
42. Dutta, K., Krishnan, P., Mathew, M., Jawahar, C. V. (2018). Offline Handwriting Recognition on Devanagari Using a New Benchmark Dataset (IIIT‑HW‑Dev). *DAS*. https://doi.org/10.1109/das.2018.69
43. Dutta, K. et al. (2018). Towards Spotting and Recognition of Handwritten Words in Indic Scripts. *ICFHR*. https://doi.org/10.1109/icfhr-2018.2018.00015
44. Gongidi, S., Jawahar, C. V. (2021). IIIT‑INDIC‑HW‑WORDS: A Dataset for Indic Handwritten Text Recognition. *ICDAR*. https://doi.org/10.1007/978-3-030-86337-1_30
45. Kasuba, B. V. et al. (2025). PLATTER: A Page‑Level Handwritten Text Recognition System for Indic Scripts. https://arxiv.org/abs/2502.06172
46. Biswas, M. et al. (2017). BanglaLekha‑Isolated. *Data in Brief*. https://doi.org/10.1016/j.dib.2017.03.035
47. Das, N. et al. (2015). A benchmark image database of isolated Bangla handwritten compound characters (CMATERdb). *IJDAR*. https://doi.org/10.1007/s10032-014-0222-y
48. HP Labs India. Isolated Handwritten Tamil Character Dataset (hpl‑tamil‑iso‑char, UNIPEN). http://lipitk.sourceforge.net/datasets/tamilchardata.htm ; all HPL datasets: http://lipitk.sourceforge.net/hpl-datasets.htm
49. Bhaskarabhatla, A. S., Madhvanath, S. (2004). Experiences in Collection of Handwriting Data for Online Handwriting Recognition in Indic Scripts. *LREC*.
50. Kavitha, B. R., Srimathi, C. (2019). Benchmarking on offline Handwritten Tamil Character Recognition using CNNs. *JKSU‑CIS*. https://doi.org/10.1016/j.jksuci.2019.06.004
51. Bhunia, A. K. et al. (2018). Cross‑language framework for word recognition and spotting of Indic scripts. *Pattern Recognition*. https://arxiv.org/abs/1712.06908
52. Krishnan, P., Jawahar, C. V. (2018). Synthetic data generation for Indic handwritten text recognition. https://arxiv.org/abs/1804.06254

**Industry and on‑device systems**

53. Keysers, D. et al. (2017). Multi‑Language Online Handwriting Recognition. *IEEE TPAMI* 39(6). https://doi.org/10.1109/TPAMI.2016.2572693
54. Carbune, V. et al. (2020). Fast multi‑language LSTM‑based online handwriting recognition. *IJDAR* 23. https://doi.org/10.1007/s10032-020-00350-4 ; https://arxiv.org/abs/1902.10525
55. Feuz, S., Gonnet, P. (2019). RNN‑Based Handwriting Recognition in Gboard. Google Research Blog. https://research.google/blog/rnn-based-handwriting-recognition-in-gboard/
56. Google ML Kit Digital Ink Recognition (overview and base‑model language list). https://developers.google.com/ml-kit/vision/digital-ink-recognition/base-models
57. Apple Machine Learning Research (2017). Real‑Time Recognition of Handwritten Chinese Characters Spanning a Large Inventory of 30,000 Characters. https://machinelearning.apple.com/research/handwriting ; Chherawala, Dolfing, Dixon et al. (2020), *ICASSP*. https://doi.org/10.1109/icassp40776.2020.9053084
58. Apple iOS / iPadOS feature availability. https://www.apple.com/ios/feature-availability/
59. Zhang, X.‑Y., Bengio, Y., Liu, C.‑L. (2017). Online and offline handwritten Chinese character recognition: A comprehensive study and new benchmark. *Pattern Recognition* 61. https://doi.org/10.1016/j.patcog.2016.08.005
60. Xiao, X., Jin, L. et al. (2017). Building fast and compact CNNs for offline handwritten Chinese character recognition. *Pattern Recognition* 72. https://doi.org/10.1016/j.patcog.2017.06.032
61. Mitrevski, B. et al. (2024). InkSight: Offline‑to‑Online Handwriting Conversion by Teaching VLMs to Read and Write. https://arxiv.org/abs/2402.05804
62. Fadeeva, A. et al. (2024). Representing Online Handwriting for Recognition in Large Vision‑Language Models. https://arxiv.org/abs/2402.15307

**Script and encoding**

63. Unicode Consortium. Gujarati code chart U+0A80–U+0AFF. https://www.unicode.org/charts/PDF/U0A80.pdf
64. Wikipedia: Gujarati script, https://en.wikipedia.org/wiki/Gujarati_script ; Gujarati (Unicode block), https://en.wikipedia.org/wiki/Gujarati_(Unicode_block)
65. Tesseract `guj` model. https://github.com/tesseract-ocr/tessdata_best

**Public Gujarati data repositories**

66. MKPTechnicals Gujarati‑Handwritten‑Characters‑Dataset (432 classes). https://github.com/MKPTechnicals/Gujarati-Handwritten-Characters-Dataset
67. Goel, P. Gujarati handwritten digit dataset. https://github.com/Parth-Goel/gujarati-handwritten-digit-dataset
68. IIIT‑INDIC‑HW‑WORDS Gujarati mirror (Hugging Face). https://huggingface.co/datasets/prthm29/Gujarati-Handwritten-Dataset
