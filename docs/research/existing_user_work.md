# Existing Gujarati work by shiv213: what can be reused

Surveyed 2026-12-07. Repos were cloned read-only into a scratchpad. Every path below is relative to the root of its repo.

## TL;DR

| Asset | Where | Reuse for handwriting keyboard |
|---|---|---|
| 6,776-entry Gujarati dictionary (6,626 unique headwords) with IPA, romanization, POS, definition, example sentence, English translation | `GujaratiAPI/data/gujarati_words_google_enhanced.json` (2.9 MB) | **High.** Seed lexicon for word completion. It also gives a list of attested aksharas for weighting the class set. It has no frequency data. |
| About 6.8k example sentences (55.7k tokens, 12.6k token types) | same file, index 5 | **Medium.** A tiny corpus for bigram/next-word seeding. It is LLM-generated, so it is not natural frequency data. |
| Live REST API with a `/suggest` prefix endpoint | https://gujarati.shivvtrivedi.com (FastAPI on Railway) | **Low to medium.** A keyboard has to work offline, so bundle the data instead. The API is useful for dictionary lookups in a companion app. |
| Akshara segmenter and Unicode tables (TS) | `sikho/lib/gujarati/{constants,parser,compare}.ts` | **High.** Use it to define recognition units (akshara clusters), to normalize the label space and to segment dictionary words into akshara sequences for the decoder/LM. |
| Expo / React Native iOS+Android app scaffold, EAS build config and App Store experience | `guj-imposter/mobile/` | **Medium.** A host or companion app shell. Keyboard extensions themselves need native Swift/Kotlin. |
| Handwriting data collection | `GujaratiDataCollect` | **None.** The repo is empty (README + LICENSE only). |
| Handwriting segmentation | `GujaratiCharacterSegmentation` | **Very low.** A 39-line OpenCV projection-profile script for offline images. |

There is no existing handwriting/stroke data, no word-frequency list, no keyboard code, no bundled fonts and no ML model in any of the repos.

---

## 1. GujaratiAPI (public, no LICENSE file)

- **Purpose:** REST API for Gujarati dictionary entries and pronunciation audio. It backs GujaratiWordOTD, GujaratiBolo and Sikho.
- **Stack:** Python, FastAPI 0.115, Uvicorn, Pydantic 2. Deployed on Railway. GitHub Actions CI runs pytest.
- **Live:** `GET https://gujarati.shivvtrivedi.com/api/v1/words/count` returns `{"count":6776}`. I verified this on 2026-12-07. Docs are at `/docs`.
  - Endpoints: `/api/v1/words` (skip/limit), `/words/search?keyword=`, `/words/suggest?keyword=&limit=` (prefix match on Gujarati **or** romanization, see `app/services/dictionary.py:121`), `/words/random`, `/words/by-word/{word}`, `/words/{id}`, `/audio/word/{id}`, `/audio/example/{id}`.
- **Data files** (`data/`): each is a JSON object keyed by string id `"0"`…`"6775"`, and each value is a positional array.
  - `gujarati_words.json` (786 KB): original extraction as `[word, ipa(ascii-ish), translit, pos, definition]`.
  - `gujarati_words_enhanced.json` (1.8 MB): adds proper IPA and an example sentence.
  - **`gujarati_words_google_enhanced.json` (2.9 MB, canonical, loaded by the API):** `[word, ipa, romanization, pos, definition, example_gu, example_romanization, example_en, example_audio_path, word_audio_path]`
  - `*_backup.json`, `word_corrections_2026-09-{15,30}.json`, `example_pair_corrections_2026-10-09.json` (an LLM audit covering 2,848 corrections), `pronunciation_audio_audit_*.json`: correction manifests.
- **Stats** (computed from the canonical file):
  - 6,776 entries and 6,626 unique headwords, all multi-sense duplicates. No headword contains a space.
  - 61 distinct code points in the headwords: all base consonants, independent vowels, matras, anusvara, visarga, nukta and virama. These cover the core character set a recognizer has to emit.
  - All 6,776 entries have an example sentence. Together they hold 55,671 whitespace tokens and 12,564 token types.
- **Audio:** `audio/words/*.mp3` and `audio/examples/*.mp3`, 6,776 files each, 323 MB in total, TTS-generated. Not relevant to handwriting.
- **Provenance and licensing (important):** The project page on shivvtrivedi.com says the data is "inspired by" Babu Suthar's *Gujarati–English Learner's Dictionary (second draft)* from UPenn (Nirman Foundation). The headword list appears to come from that PDF (2023 commits mention "left and right column versions of pdf"). IPA, examples and spelling fixes were added with Claude/Tavily/Gemini (`enhance_gujarati_words.py`, `enhance_gujarati_with_google.py`, `fix_gujarati_spelling.py`, `scripts/audit_example_pairs_gemini.py`). The README says "License: TBD". **Check redistribution rights before shipping this list in a commercial app.**
- **Reuse:**
  - Use it as the headword list for completion candidates. A learner's dictionary covers mostly common vocabulary, which is good for a keyboard but too small at about 6.6k words. It needs to be merged with a frequency list from a real corpus (for example Wikipedia, IndicCorp or the Leipzig Gujarati corpora) to get rankings and inflected forms.
  - The romanization field could support a transliteration fallback in the candidate bar.

## 2. GujaratiDataCollect (private, MIT)

- Contains only `README.md` (one line: `# GujaratiDataCollect`) and `LICENSE`. There is one commit, "Initial commit" (2024-11-02), and only the `main` branch.
- **No code and no data.** It does not collect handwriting. Only the repo name and the intent exist, so a stroke-collection app would have to be built from scratch. The repo could be reused as the home for that app.

## 3. GujaratiBolo (private, MIT)

- **Purpose:** Mobile-first React (CRA) web app for Gujarati reading/speaking practice.
- **Code:** `src/components/ReadingPractice.js` (667 lines). It uses the Web Speech API with `lang='gu-IN'`, Levenshtein scoring and the GujaratiAPI.
- **`PLAN.md`** lists a "Writing Practice" module with a "Phase 2: handwriting recognition (TF.js / stroke-based)" canvas. **It was never implemented**, and there is no canvas or stroke code.
- **Reuse:** Minimal. The plan doc confirms the handwriting idea has been in the backlog for a while.

## 4. guj-imposter / "Jasoos (જાસૂસ)" (private)

- **Purpose:** A Gujarati social-deduction party game. Web version: Vite + React + Tailwind (repo root). iOS/Android version: **Expo SDK 54 / React Native 0.81.5** in `mobile/`, bundle id `com.shivvtrivedi.jasoos`, EAS build/submit config (`mobile/eas.json`), and `react-native-iap` in `mobile/src/iap/`. The app is shipped on the App Store, and a built `.ipa` is committed at `mobile/build-1767291512656.ipa` (15 MB).
- **Data:** `constants.ts` and `mobile/src/shared/constants.ts` define 6 categories with about 430 curated everyday words in the format `'ઢોકળા (Dhokla)'`. `uiText.ts` has bilingual UI strings. `openapi.gujarati.json` is empty (0 bytes).
- **Reuse:**
  - The Expo/EAS pipeline and App Store experience carry over to a container app.
  - About 430 colloquial words (food, places, etc.) that the learner's dictionary lacks can be added to the lexicon.
  - Caveat: iOS custom keyboard extensions and Android `InputMethodService` must be native (Swift/Kotlin). Expo is suitable only for the host app or a data-collection app.

## 5. GujaratiWordOTD (public, README claims MIT)

- Static HTML/CSS/JS site (`script.js`, 572 lines) at https://gujwotd.shivvtrivedi.com. It picks a date-seeded word id and fetches it from GujaratiAPI.
- No data of its own and no reuse beyond being an example API client.

## 6. GujaratiCharacterSegmentation (public, MIT, last updated 2022-01)

- `word_segmentation.py` (39 lines). It applies OpenCV binarization and a vertical projection histogram, and cuts columns wherever more than 20 consecutive columns have fewer than 5 ink pixels. It works on offline **images**, not strokes. Inputs are `input/neat.jpg` (1101×299) and `input/neat_one_line.jpg` (829×73), which are handwritten samples.
- **Reuse:** Essentially none for an online, stroke-based recognizer. It could serve as a naive word-gap baseline if a "write whole word" mode is added later.

## 7. keyboard-cosmos (public fork of rianadon/cosmos, AGPL-3.0)

- A fork of a parametric **physical** ergonomic keyboard generator (Svelte/TS/OpenSCAD-style CAD). **Not related** to software keyboards or Gujarati. Ignore it. The AGPL license would also be a problem to mix in.

## 8. Bonus: sikho (private, MIT, not in the original list but highly relevant)

- **Purpose:** "શીખો", an adult Gujarati literacy web app. Next.js, TypeScript, Supabase, pnpm, Vitest, Playwright.
- **`lib/gujarati/constants.ts`** (47 lines): Unicode tables for independent vowels (14), consonants (34) with romanization, matras (15) with names, signs (anusvara, candrabindu, visarga, nukta, avagraha), digits, ZWJ/ZWNJ/virama, and `isGujaratiCodePoint` (U+0A80–U+0AFF).
- **`lib/gujarati/parser.ts`** (155 lines): `normalizeGujarati()` and `segmentGujarati()`, which split text into **aksharas**. A base consonant is grouped with its nukta, virama-joined conjuncts, matras and signs. It also does feature tagging (conjunct, ra-form, schwa deletion, and so on).
- **`lib/gujarati/compare.ts`** (56 lines): akshara-level diffing that categorizes errors such as wrong matra or missing virama. It could be used for evaluation metrics such as akshara error rate.
- **`lib/foundations/content.ts`**: a curated table of every vowel/matra with glyph, romanization, IPA and teaching notes, some of which describe stroke shapes.
- **`content/lexicon-snapshot.json`** (73 KB): 200 words pulled from GujaratiAPI, annotated with `aksharCount` and features.
- **`content/content-bank-candidates.json`** (600 KB) and `curriculum.json`: curated sentences and messages. Small, but human-reviewed.
- **Font:** `Noto_Sans_Gujarati` via `next/font/google` (`app/layout.tsx`). It is OFL-licensed and can be used for rendering synthetic training glyphs or candidate-bar text.
- **Reuse:** Port `constants.ts` and `parser.ts` to Python (training label pipeline) and to Swift/Kotlin (candidate composition). This defines the recognition output vocabulary in akshara units, which is how the iPhone Chinese keyboard treats one drawn "character".

## 9. Personal site (shivvtrivedi.com)

- Gujarati-related project pages: **Gujarati API** (2025, reveals the Suthar dictionary origin), **Gujarati WOTD** (2025) and **Jasoos (જાસૂસ)** (2026, iOS + web). Also **AWGP Mobile** (2025), an iOS/Android app for All World Gayatri Pariwar, which shows more experience shipping cross-platform mobile apps. **Garba Shala** (2026) is cultural but not linguistic.
- There are no writeups about handwriting, OCR or keyboards.

## Gaps the new project must fill

1. **Handwriting data:** nothing exists. A collection app is needed (GujaratiDataCollect is an empty shell). Public datasets will be needed too.
2. **Word frequency / n-gram LM:** nothing exists. Build it from an external corpus and use GujaratiAPI headwords plus Jasoos words as a quality whitelist.
3. **Native keyboard code (Swift keyboard extension, Kotlin IME):** nothing exists.
4. **License clarity** for the GujaratiAPI word list (derived from the Suthar dictionary, license TBD).
