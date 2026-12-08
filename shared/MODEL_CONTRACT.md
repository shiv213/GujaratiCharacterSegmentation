# Recognizer model contract (v1)

This contract is shared by `ml/` (training/export), `apps/ios/` and `apps/android/`.
Any change here must be mirrored in all three.

## Labels
- `labels.json`: a JSON array of strings, shipped next to the model. Index `i` = output logit `i`.
- It is a subset/ordering of `shared/charset.json` produced by the export step. Apps must NOT hardcode labels.

## Input
- Tensor name `image`, shape `[1, 1, 64, 64]`, float32, **0.0 = background, 1.0 = ink**.
- Rasterization from strokes (must be identical on every platform — reference impl: `ml/gujhw/raster.py`):
  1. Collect all points of all strokes (x right, y down, any unit).
  2. Bounding box `(minX, minY, w, h)`; `s = max(w, h)`, if `s < 1e-6` use `s = 1`.
  3. Scale = `52 / s` (character fits in a 52 px box, aspect ratio preserved).
  4. Offset so the box is centered in the 64×64 canvas:
     `px = (x - minX) * scale + (64 - w*scale)/2`, `py = (y - minY) * scale + (64 - h*scale)/2`.
  5. Draw each stroke as an anti-aliased polyline, round caps/joins, **line width 3.0 px** (in 64-px space), ink = 1.0.
     A single-point stroke is drawn as a dot of diameter 3.0.
     Exact anti-aliasing (reference): for pixel column i, row j, take the center `(i+0.5, j+0.5)`, let `d` = min
     distance to any stroke segment, value = `clamp(2.0 - d, 0, 1)` (radius 1.5 + 0.5 px linear ramp).
     Ports must match `shared/raster_fixtures.json` within its tolerance (1e-3).
  6. No blur, no further normalization.
- Offline images (scanned datasets) are converted to the same domain in training: binarize, crop to ink bbox,
  normalize stroke thickness to ~3 px, fit to 52 px box, center in 64×64.

## Output
- Tensor name `logits`, shape `[1, N]`, float32 (raw logits; apps apply softmax).
- Apps show top-k (k≈8) candidates sorted by probability.

## Files
- `model/GujaratiHW.mlpackage` (Core ML, iOS)  
- `model/gujarati_hw.tflite` (Android, TensorFlow Lite) and/or `model/gujarati_hw.onnx`
- `model/labels.json`
- `model/meta.json`: `{ "contract_version": 1, "input_size": 64, "box": 52, "line_width": 3.0, "num_classes": N, "trained_on": [...], "val_top1": .., "val_top5": .. }`
