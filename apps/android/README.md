# Gujarati Handwriting Keyboard (Android)

An Android input method (IME) for writing Gujarati one character at a time, modelled on the
iPhone Chinese handwriting keyboard. Its container app handles onboarding, has a "Try it"
playground and an opt-in screen for recording samples. Recognition runs **on-device** with ONNX
Runtime. The keyboard has no `INTERNET` permission.

## Layout

```
apps/android/
  core/   pure Kotlin/JVM: contract rasterizer (port of ml/gujhw/raster.py), bbox/scale math,
          softmax + top-k, auto-commit policy, Suggester (word completion) + text utils. JVM unit tests.
  app/    Android app (package com.example.gujaratihw)
    ime/GujaratiImeService.kt          InputMethodService
    keyboard/HandwritingKeyboardView   candidate bar + drawing pad + key row (custom Views; shared by IME and playground)
    keyboard/HandwritingPadView        drawing surface (raw points + timestamps)
    keyboard/InputSink                 InputConnection adapter (imeOptions-aware enter, delete, ...)
    recognition/                       OnnxRecognizer, MockRecognizer, Rasterizer, Charset, SuggesterFactory
    contribute/SampleStore             local samples.json + share-sheet export
    ui/                                Compose: Home (onboarding + settings), Playground, Contribute
  scripts/sync_model.sh                copy model/labels/charset into app assets
  scripts/gen_local_raster_fixtures.py regenerate checked-in rasterizer fixtures from ml/
```

## Prerequisites

- JDK 17 (e.g. `brew install openjdk@17`), with `JAVA_HOME` pointing at it.
- Android SDK with `platforms;android-36`, `build-tools;35.0.0` and `platform-tools`.
  With only the command-line tools:
  ```sh
  sdkmanager "platform-tools" "platforms;android-36" "build-tools;35.0.0"
  ```
  Then create `apps/android/local.properties` containing `sdk.dir=/path/to/Android/sdk`, or set `ANDROID_HOME`.
- ABIs: release builds include arm64-v8a only; debug builds also include x86_64 for the emulator.
  Sizes: release ~10.2 MB (unsigned, R8), debug ~30 MB.
- The Gradle wrapper (8.14.3) is included. AGP 8.13.2, Kotlin 2.2.21, compileSdk/targetSdk 36, minSdk 24.

## Build and test

```sh
cd apps/android
export JAVA_HOME=/opt/homebrew/opt/openjdk@17   # adjust
./gradlew assembleDebug testDebugUnitTest        # testDebugUnitTest also runs :core:test
./gradlew lintDebug                               # optional
```

The APK is written to `app/build/outputs/apk/debug/app-debug.apk`.

Tests:
- `core` (JVM):
  - Rasterizer vs. `shared/raster_fixtures.json` (max abs error 3.3e-6, tolerance 1e-3) and vs. the checked-in
    `raster_fixtures_local.json`.
  - **`OnnxModelTest`** runs `model/gujarati_hw{.int8,}.onnx` with the JVM ONNX Runtime (1.22.0, the same
    version as the Android AAR) through the app's pipeline. It compares top-5 with Python (`ml/predict.py`), using
    `predict_golden.json` from `scripts/gen_predict_golden.py`, and prints rough latency. The test is skipped if `model/` is missing.
  - Softmax/top-k, geometry, auto-commit, the prefix/bigram suggester and candidate post-processing.
- `app` (Robolectric): labels/charset parsing, the recognizer fallback chain, loading the bundled word list, and the sample store.

## Install and enable

```sh
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

1. Open **Gujarati Handwriting**. Tap **Open keyboard settings** and turn on "Gujarati Handwriting".
   (This is `Settings.ACTION_INPUT_METHOD_SETTINGS`. Android shows its standard warning about keyboards that can collect typed text.)
2. Tap **Choose keyboard** (the system IME picker) and select it. The checklist updates when you return to the app.
3. Tap **Try it** to use the same keyboard inside the app.

Or use adb: `adb shell ime enable com.example.gujaratihw/.ime.GujaratiImeService && adb shell ime set com.example.gujaratihw/.ime.GujaratiImeService`.

## Keyboard behaviour

- Draw one character on the pad. About 60 ms after each stroke ends, recognition runs on
  `Dispatchers.Default` (debounced, and stale results are dropped). The candidate bar then shows the top 8.
- Tap a candidate to commit it. If **auto-commit** is on (the default) and you pause for 900 ms or longer
  (configurable from 400 to 2000 ms) before starting the next stroke, the top candidate is committed first and the pad is cleared.
- While you are drawing, the bar shows the recognized characters first. They are post-processed by `CandidatePostProcessor`:
  confusable partners are always shown (ર/૨, પ/૫, ચ/ય, ફ/ક, ૬/૭, also inside syllables such as ચિ/યિ, and the matra
  siblings િ/ી ુ/ૂ ે/ૈ ો/ૌ), and digits move to the front when the previous character is a digit. After the characters come
  completions of the current word with the top candidate appended. With no ink, the bar shows completions of the current word,
  or bigram next-word predictions after a space. Lookup is a binary search over a sorted 40k-word array.
- Keys:
  - **123/ગુ** toggles a panel of Gujarati and ASCII digits plus punctuation.
  - **🌐** switches to the next IME. Long-press it for the picker.
  - **space** commits any pending ink first.
  - **✕** clears the pad.
  - **⌫** removes the last stroke if there is ink, otherwise deletes text. It repeats while held.
  - **enter** honours `imeOptions` (Go/Search/Send/Next/Done or `actionLabel`; `IME_FLAG_NO_ENTER_ACTION` → newline).
- Follows the system dark mode, gives haptic feedback (can be toggled), and sets content descriptions on every key, candidate and the pad.

## Updating the model

Contract: `shared/MODEL_CONTRACT.md`. The input is `image` [1,1,64,64] float32 (0 = background, 1 = ink) and the output is
`logits` [1,N]. The app applies softmax.

```sh
# after ml/ exports model/gujarati_hw.onnx + model/labels.json (+ meta.json)
./gradlew assembleDebug          # the syncModel task (runs before preBuild) copies them into app/src/main/assets/
# or manually:
scripts/sync_model.sh
```

By default the **int8** model (2.1 MB) is bundled. Build with `-Pgujhw.model=fp32` to bundle the 8 MB fp32 model instead.
At runtime the app tries `gujarati_hw.int8.onnx`, then `gujarati_hw.onnx`, running a warm-up inference on each.
If neither works it falls back to the mock. After retraining, regenerate the golden predictions with
`ml/.venv/bin/python apps/android/scripts/gen_predict_golden.py`.
`syncModel` also copies `shared/charset.json` and trims the word lists: the top 40k of `gu_freq.tsv`, plus up to 40k
bigrams from `gu_bigrams.tsv` whose words are both in that vocabulary. Synced assets are git-ignored.
Without `gujarati_hw.onnx`, the app builds and runs with a **MockRecognizer**, which returns deterministic
pseudo-candidates, and the candidate bar says so. Labels always come from `labels.json` and are
never hard-coded. If the contract's rasterization changes, update `core/.../ContractRasterizer.kt` and
re-run `scripts/gen_local_raster_fixtures.py`.

## Contribute samples

This screen is opt-in. It prompts with characters from `charset.json` (tier 1, optionally tier 2) and saves raw
strokes (`[x, y, t_ms]` in view px), pad size and label/codepoints to app-private
`files/samples/samples.json` (`"format": "gujhw-samples"`). You can export it through the share sheet
(FileProvider), undo the last sample, or delete everything. Nothing is uploaded.

## TODO

- Learn from user history in the suggester. Share the confusable table with iOS (it is currently hard-coded in `CandidatePostProcessor`).
- The release build uses R8 and compressed native libraries, but has not been tested on a device.
- Run a real-device latency check with the trained model. Consider the NNAPI/XNNPACK execution providers and
  int8 quantisation. Consider a minimal custom ORT build, since `libonnxruntime.so` is 18 MB of the arm64 APK.
- Instrumented/UI tests for the IME (they need an emulator or device). Plurals for the sample counters. Release signing.
- Handle multi-character (consonant + matra) writing in one pass, if the model adds tier-2 classes.
