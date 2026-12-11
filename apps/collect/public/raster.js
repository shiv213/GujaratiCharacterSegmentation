// Stroke -> 64x64 model input, a line-for-line port of ml/gujhw/raster.py (shared/MODEL_CONTRACT.md v1).
// Must match shared/raster_fixtures.json within 1e-3 (tested in test/raster.test.ts).
//
// 1. bbox over all points; s = max(w, h) (1 if < 1e-6); scale = 52 / s
// 2. px = (x - minX) * scale + (64 - w*scale) / 2   (same for y)
// 3. pixel (col i, row j) centre (i+0.5, j+0.5); d = min distance to any segment
//    (single-point stroke = degenerate segment); value = clamp(1.5 + 0.5 - d, 0, 1)

export const SIZE = 64;
export const BOX = 52;
export const LINE_WIDTH = 3.0;

/** strokes: Array<Array<[x, y, ...]>> -> Float32Array(size*size), row-major, 1.0 = ink. */
export function rasterize(strokes, size = SIZE, box = BOX, lineWidth = LINE_WIDTH) {
  const arrs = strokes.filter((s) => s && s.length > 0);
  const out = new Float32Array(size * size);
  if (!arrs.length) return out;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const s of arrs) for (const p of s) {
    if (p[0] < minX) minX = p[0];
    if (p[0] > maxX) maxX = p[0];
    if (p[1] < minY) minY = p[1];
    if (p[1] > maxY) maxY = p[1];
  }
  const w = maxX - minX, h = maxY - minY;
  let s = Math.max(w, h);
  if (s < 1e-6) s = 1.0;
  const scale = box / s;
  const offX = (size - w * scale) / 2, offY = (size - h * scale) / 2;

  const r = lineWidth / 2;
  const reach = r + 0.5;
  const dmin2 = new Float64Array(size * size).fill(Infinity);
  for (const st of arrs) {
    const pts = st.map((p) => [(p[0] - minX) * scale + offX, (p[1] - minY) * scale + offY]);
    const segs = pts.length === 1 ? [[pts[0], pts[0]]] : pts.slice(0, -1).map((p, i) => [p, pts[i + 1]]);
    for (const [[x0, y0], [x1, y1]] of segs) {
      let xmin = Math.floor(Math.min(x0, x1) - reach - 0.5), xmax = Math.ceil(Math.max(x0, x1) + reach + 0.5);
      let ymin = Math.floor(Math.min(y0, y1) - reach - 0.5), ymax = Math.ceil(Math.max(y0, y1) + reach + 0.5);
      xmin = Math.max(xmin, 0); ymin = Math.max(ymin, 0);
      xmax = Math.min(xmax, size - 1); ymax = Math.min(ymax, size - 1);
      if (xmin > xmax || ymin > ymax) continue;
      const dx = x1 - x0, dy = y1 - y0;
      const L2 = dx * dx + dy * dy;
      for (let j = ymin; j <= ymax; j++) {
        const Y = j + 0.5;
        for (let i = xmin; i <= xmax; i++) {
          const X = i + 0.5;
          let d2;
          if (L2 < 1e-12) {
            d2 = (X - x0) ** 2 + (Y - y0) ** 2;
          } else {
            let t = ((X - x0) * dx + (Y - y0) * dy) / L2;
            t = t < 0 ? 0 : t > 1 ? 1 : t;
            d2 = (X - (x0 + t * dx)) ** 2 + (Y - (y0 + t * dy)) ** 2;
          }
          const k = j * size + i;
          if (d2 < dmin2[k]) dmin2[k] = d2;
        }
      }
    }
  }
  for (let k = 0; k < out.length; k++) {
    const v = r + 0.5 - Math.sqrt(dmin2[k]);
    out[k] = v < 0 ? 0 : v > 1 ? 1 : v;
  }
  return out;
}

/** Numerically stable softmax + top-k: [[index, prob], ...] */
export function topK(logits, k = 5) {
  let m = -Infinity;
  for (const v of logits) if (v > m) m = v;
  const e = Array.from(logits, (v) => Math.exp(v - m));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v, i) => [i, v / sum]).sort((a, b) => b[1] - a[1]).slice(0, k);
}
