# Gujarati Handwriting Keyboard (iOS)

A custom keyboard plus a container app. You draw one Gujarati character at a time on a large pad, the same way the iPhone Chinese handwriting keyboard works. Ranked candidates appear in the top bar. Recognition runs on the device with Core ML. The keyboard does **not** request Full Access and makes no network calls.

| Try-it playground | Real keyboard extension in the simulator (UI test) |
|---|---|
| ![Try it](docs/screenshot.png) | ![Keyboard](docs/keyboard-simulator-2.png) |

## Layout

```
apps/ios/
  project.yml                 XcodeGen spec (source of truth; the .xcodeproj is generated + gitignored)
  GujaratiHWCore/Sources/     shared framework (used by the app AND the keyboard extension)
    Stroke.swift              stroke/point model (Codable, compact [x,y,t] encoding)
    Rasterizer.swift          strokes → 64×64 float input, per shared/MODEL_CONTRACT.md v1
    Recognizer.swift          Recognizer protocol, Candidate, TopK (softmax/top-k), RecognizerFactory
    CoreMLRecognizer.swift    loads GujaratiHW.mlmodelc + labels.json (+ meta.json) from a bundle
    MockRecognizer.swift      deterministic placeholder used when no model is bundled
    Suggester.swift           word-completion hook (Stub + FrequencyListSuggester for gu_freq.tsv)
    HandwritingSession.swift  UI-independent state machine (debounced background recognition, auto-commit, keys)
    UI/                       HandwritingPadView, CandidateBarView, HandwritingKeyboardView (UIKit)
  Keyboard/                   UIInputViewController extension
  App/                        SwiftUI container: Setup, Try it, Contribute samples, Settings
  Tests/                      XCTest: rasterizer (+ golden fixtures), top-k, session, Core ML
  scripts/embed_model.sh      build phase: compiles/copies the model if present
```

## Build and test

Requirements: Xcode 26+ and XcodeGen (`brew install xcodegen`).

```sh
cd apps/ios
xcodegen generate
xcodebuild -project GujaratiHW.xcodeproj -scheme GujaratiHW -sdk iphonesimulator \
  -destination 'platform=iOS Simulator,name=iPhone 17' -derivedDataPath build/DerivedData build
xcodebuild test -project GujaratiHW.xcodeproj -scheme GujaratiHW -sdk iphonesimulator \
  -destination 'platform=iOS Simulator,name=iPhone 17' -derivedDataPath build/DerivedData
```

To run on a device, open `GujaratiHW.xcodeproj`. Then set your team and change the bundle IDs: `com.example.gujaratihw`, `com.example.gujaratihw.keyboard` and the App Group `group.com.example.gujaratihw`. Change them in `project.yml` and regenerate the project. Change the App Group in `HandwritingSettings.appGroup` too.

Launch arguments are available for demos: `-tryit` opens the Try-it tab, and `-demoInk` replays a sample character.

## Enable the keyboard

Go to Settings → General → Keyboard → Keyboards → Add New Keyboard… → **Gujarati Handwriting**. In any text field, switch to it with 🌐.

## How it behaves

- Draw a character. About 60 ms after each stroke ends, recognition runs again on a background queue. The best guess is highlighted first in the candidate bar.
- Tap a candidate to insert it.
- **Auto-commit:** if you pause (0.9 s by default) and then start a new stroke without picking a candidate, the top candidate is inserted. You can turn this off or change the pause in the app's Settings tab.
- **Space** inserts the top candidate if there is ink. Otherwise it inserts a space. Return behaves the same way.
- **⌫** removes the last stroke while you are drawing. Otherwise it deletes text, and it repeats when held. **ⓧ** clears the pad.
- **123** switches to Gujarati and Latin digits plus punctuation.
- The recognizer sees the raw touch samples, including coalesced touches. The pad displays them quadratic-smoothed.
- **Settings sharing:** the keyboard can only read the App Group (where the settings live) when Full Access is on. Without it, the keyboard uses the defaults.

## Updating the model

The ML pipeline (`ml/`) produces the following:

```
model/GujaratiHW.mlpackage   input "image" [1,1,64,64] float32, output "logits" [1,N]
model/labels.json            ["અ", "આ", ...]  index i = logit i
model/meta.json              {"contract_version": 1, "input_size": 64, "box": 52, "line_width": 3.0, ...}
```

Both the app and the keyboard targets run the **"Embed Core ML model (optional)"** build phase (`scripts/embed_model.sh`). If the model files exist, it compiles the package with `xcrun coremlcompiler` into `GujaratiHW.mlmodelc` and copies `labels.json` and `meta.json` into each bundle. It recompiles only when the package changes. If they don't exist, it prints a warning and the build falls back to `MockRecognizer`. The UI shows "Demo recognizer – no model bundled" in that case. Labels always come from `labels.json` and are never hardcoded.

To update the model:

1. Drop the new artifacts into `model/`. You can also point to another folder with `GUJHW_MODEL_DIR=/path`.
2. Run `apps/ios/scripts/embed_model.sh --check` to check that the package compiles and that `labels.json` matches `meta.num_classes`.
3. Rebuild. Run the tests: `CoreMLRecognizerTests` compiles `model/GujaratiHW.mlpackage` at test time. It checks the output size against the labels and the top-5 accuracy on the labelled cases in `shared/raster_fixtures.json`.

**Rasterizer parity:** `Rasterizer.swift` reproduces `ml/gujhw/raster.py` exactly: the same normalisation and the same analytic anti-aliasing, `clamp(2 − d, 0, 1)` from the pixel-centre distance to each segment. `RasterizerTests.testMatchesGoldenFixtures` compares against `shared/raster_fixtures.json`; the test is skipped while that file is missing. To check another fixture file, run `TEST_RUNNER_GUJHW_RASTER_FIXTURES=/path/fixtures.json xcodebuild test …`.

**Memory:** the extension holds the framework, one Core ML model (a small CNN is expected to be a few MB) and an optional word list. With `MLComputeUnits.cpuAndNeuralEngine`, this stays well below the keyboard extension limit. If you change the model, check memory on a device with Instruments.

## Candidates: post-processing and word completion

Order in the bar: **recognized characters** (top-8 after post-processing), then **completions of the
current word + the top candidate** (e.g. text `ક` + drawn `ર` → `કરી`, `કરવા`, …). With an empty pad the bar
shows completions of the word before the cursor, or **next-word predictions** (bigrams) right after a space.
Tapping a completion inserts the missing suffix plus a space.

`CandidatePostProcessor`:
- the confusable partner of the top result is always shown second (ર/૨, પ/૫, ચ/ય, ૭/છ, ૦/ં, ઇ/ઈ, ઉ/ઊ, …
  and vowel-sign siblings કિ/કી, કુ/કૂ, કે/કૈ, કો/કૌ), inserted if the model did not propose it;
- after a digit (Gujarati or ASCII), digit candidates are boosted ×6, and a letter whose partner is a digit
  (ર → ૨) yields the digit.

Word lists (`data/wordlist/`): the build phase trims `gu_freq.tsv` to the top 40k words (`GUJHW_MAX_WORDS`)
and `gu_bigrams.tsv` to the top 40k bigrams whose words are both kept (`GUJHW_MAX_BIGRAMS`), sorts them
bytewise and bundles `gu_words.tsv` (~0.9 MB) + `gu_bigrams.tsv` (~1.2 MB). `FrequencyListSuggester`
memory-maps them and keeps only a 4-byte-per-line offset index; prefix lookup is a binary search plus a
bounded scan of the matching range.

## Measured performance (iPhone 17 simulator, iOS 26.5, Debug build, Apple-silicon Mac)

| | |
|---|---|
| Keyboard ready (model + word lists, background load) | ~80 ms after `viewDidLoad` (UI is shown immediately) |
| Recognition in the keyboard (raster + Core ML + post-processing + completions) | 7–24 ms |
| Core ML only, unit test, 200 runs | 9.7 ms (`.all`), 45 ms (`.cpuOnly`) |
| Word completion, 1-char prefix, 40k list | ~8 ms (Debug) |
| Keyboard `phys_footprint`: launch → model loaded → after recognitions | 17.2 → 26.6 → 32.9 MB |

These are **simulator** numbers. The simulator has no Neural Engine and no jetsam limit
(`os_proc_available_memory()` returns 0). Measure on a device too: the keyboard logs
`[mem]`/`[perf]` lines (subsystem `com.example.gujaratihw`, view them in Console.app). Expect lower latency on
the ANE. Footprint should stay in the same range, well under the ~60 MB extension limit.

## Tests

- `GujaratiHW` scheme (unit tests, 36 tests): rasterizer vs `shared/raster_fixtures.json` (exact, max diff 0.0),
  top-k, session/auto-commit, post-processor, suggester (incl. the real word list), Core ML output shape,
  **Swift↔Python parity** (`Tests/Resources/coreml_parity.json`: 28 stroke sets from held-out fonts, made by
  `ml/.venv/bin/python apps/ios/scripts/make_parity_fixture.py`; Swift top-5 equals coremltools top-5 on
  all 28), latency/memory.
- `scripts/ui_test_keyboard.sh [udid]` enables the keyboard in a simulator (writes `AppleKeyboards` in
  the simulator's global preferences) and runs `GujaratiHWUITests`. The test opens a text field, switches to the
  keyboard, draws real multi-point strokes through XCTest's private event-synthesis API, taps the candidate
  and checks the inserted text. It writes `docs/keyboard-simulator*.png`.

## Contribute samples (opt-in)

This tab works only after you opt in. It prompts with labels from `shared/charset.json` (tier 1, plus tier 2 combinations if you choose) and records strokes to `Documents/samples/<uuid>.json` (`gujaratihw.sample.v1`). Each file holds the label, codepoints, strokes as `[[x,y,t],…]`, canvas size, device model and iOS version. **Export…** combines all samples into one JSON array and opens the share sheet. Nothing is uploaded automatically.
