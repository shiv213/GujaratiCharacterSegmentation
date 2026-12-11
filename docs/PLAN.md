# Gujarati Handwriting Recognition: Plan

Goal: an on-device Gujarati handwriting keyboard for iOS and Android, where you draw one character and pick it from a ranked candidate bar, like the iPhone Chinese handwriting keyboard. It is backed by an open recognizer and an open, crowdsourced stroke dataset.

Supporting research:
- [research/literature_review.md](research/literature_review.md): prior work, products, architecture choice
- [research/datasets.md](research/datasets.md) + `data/catalog.json`: public datasets, verified links and licenses
- [research/existing_user_work.md](research/existing_user_work.md): reusable assets in the existing Gujarati repos
- `data/scout/REPORT.md`: output of the automated dataset scout (`tools/scout`)

## Key findings that shape the plan
1. **The iPhone gap is real.** Apple's handwriting keyboard only supports Chinese and Cantonese, and Gboard on iOS has no handwriting mode. On Android, Gboard and Google ML Kit Digital Ink already do Gujarati on-device. That is the bar to beat, and a possible fallback.
2. **No public Gujarati stroke (online) dataset exists.** The public offline data is small: about 30k digit images, one 432-class barakhadi set with about 8 samples per class, and research-only word images. Most published accuracies come from private data with writer leakage.
3. **A small CNN on rasterized strokes is the right architecture.** It is the same approach as Apple's Chinese keyboard. It ignores stroke order, so matras can be written before or after the base, and it can train on font renders, scans and live ink alike.
4. **Synthetic data does well:** font glyph → skeleton → pseudo-strokes → stroke-level augmentation.

## Architecture
```
 strokes ──► rasterizer (shared contract: 64×64, 52px box, 3px AA lines) ──► CNN (≈2M params) ──► top-k
                  ▲ identical in Python / Swift / Kotlin (golden fixtures)            │
                                                                     candidate bar ◄──┘ + word completions (gu_freq.tsv)
```
- `shared/charset.json`: 499 labels. Tier 1 has 81 standalone glyphs: vowels, consonants, ક્ષ/જ્ઞ/શ્ર/ત્ર, digits, signs. Tier 2 has 418 barakhadi forms.
- `shared/MODEL_CONTRACT.md`: input/output spec. `shared/raster_fixtures.json`: golden rasterizer outputs. `shared/STROKE_FORMAT.md`: sample schema.

## Components and status
| Component | Path | Status |
|---|---|---|
| Training pipeline (synthetic + real, MPS) | `ml/` | v0 model trained and exported (Core ML / ONNX / int8 ONNX) |
| Dataset scout (discovery + safe harvester) | `tools/scout/` | working; 743 items found in the first run |
| Word frequency + bigrams (Leipzig CC BY + IndicCorp CC0) | `data/wordlist/`, `tools/wordlist/` | done: 100k words, 200k bigrams |
| Crowdsourced stroke collection site | `apps/collect/` → Railway, `contribute.shivvtrivedi.com` | live |
| iOS app + keyboard extension | `apps/ios/` | real model + word suggestions wired in; 36 unit tests and a simulator keyboard UI test pass; ~33 MB memory, 7–24 ms per character in the simulator; not yet on a device |
| Android app + IME | `apps/android/` | int8 model + word suggestions + confusable pairs wired in; 34 unit tests pass; release APK 10 MB; not yet run on a device or emulator |

## Roadmap

### Phase 0: Foundations (done)
- Research, dataset catalog, charset, model contract, rasterizer parity across 3 languages.

### Phase 1: Single-character keyboard MVP (in progress)
- Ship the v0 model in both apps and verify on real devices: keyboard memory (iOS limit ~50–70 MB), latency (< 20 ms), feel.
- Candidate bar post-processing:
  - Always surface known confusables together (ર/૨, પ/૫, ચ/ય, ફ/ક, matra variants કિ/કી).
  - Use script context: after digits prefer digits, after a consonant boost standalone matras.
  - Merge recognizer probabilities with word-completion prior from `gu_freq.tsv` / `gu_bigrams.tsv`.
- Allow separately drawn matra composition: draw ક, then draw ા → કા.
- TestFlight + Play internal testing with a handful of native writers.

### Phase 2: Data flywheel (start now; the bottleneck)
- Promote `contribute.shivvtrivedi.com` to Gujarati communities: family, temples/samaj groups, Gujarati schools, university students, Reddit r/gujarat, WhatsApp.
  - Target: ≥ 300 writers × full tier-1 coverage, ≥ 30 samples per tier-2 class.
- Opt-in "Contribute samples" in both apps uses the same schema.
- Weekly loop:
  1. `tools/collect_export/export.py`
  2. retrain with the writer-split val
  3. export
  4. ship
- Always report accuracy on **held-out writers**.
- Run `tools/scout` on a schedule. Pursue datasets needing permission by emailing authors of the papers in the literature review (e.g. the 75k-character Mendeley set whose files were not uploaded). Use IIIT-INDIC-HW-WORDS (research-only) only for research and evaluation, never in shipped weights, unless a license is granted.

### Phase 3: Model quality
- Pretrain on Devanagari DHCD (CC BY) + synthetic, then fine-tune on real Gujarati.
- Add stroke-aware features, e.g. stroke direction channels or a dual raster + sequence model, if confusables persist.
- Expand classes: more conjuncts (driven by corpus frequency of aksharas in IndicCorp), punctuation, Latin digits.
- Quantize (int8 Core ML / ONNX) and trim ONNX Runtime ABIs (arm64 only) to cut the Android APK size.
- Benchmark against ML Kit Digital Ink Gujarati on the same held-out writers.

### Phase 4: Beyond single characters
- Continuous writing (several aksharas per canvas, overwrite mode like iOS Chinese): segmentation by stroke clustering + beam search over the CNN with the word LM, or an online CTC model trained on synthetic sequences built from collected single-akshara strokes.
- Word-level recognition, using the IIIT word data for evaluation.
- Back-port the recognizer to the web (ONNX Runtime Web) so the collection site can show live predictions. Users then verify predictions, which adds a cheap labelling signal.

## Risks
- **Licensing:**
  - The GujaratiAPI dictionary license is unknown, so it is not shipped.
  - Leipzig is CC BY, so attribution is needed in the app's About screen.
  - IIIT data is research-only.
- **Privacy:** the collection site stores no names, emails or IPs. Railway edge logs may contain IPs; this is disclosed in the README.
- **Data volume:** the model is only as good as the real-writer diversity, so Phase 2 is the critical path.
