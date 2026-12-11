// JS rasterizer (public/raster.js) must match the reference (ml/gujhw/raster.py) via shared/raster_fixtures.json.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
// @ts-ignore - plain JS module shared with the browser
import { rasterize, topK } from "../public/raster.js";

const fx = JSON.parse(readFileSync(new URL("../../../shared/raster_fixtures.json", import.meta.url), "utf8"));

test("raster fixtures: contract constants", () => {
  assert.equal(fx.size, 64);
  assert.equal(fx.box, 52);
  assert.equal(fx.line_width, 3);
});

for (const c of fx.cases) {
  test(`raster fixture: ${c.name}`, () => {
    const strokes = typeof c.strokes === "string" ? JSON.parse(c.strokes) : c.strokes;
    const got: Float32Array = rasterize(strokes);
    const buf = Buffer.from(c.expected_f32_b64, "base64");
    const exp = new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4);
    assert.equal(got.length, exp.length);
    let maxErr = 0, sum = 0, nz = 0;
    for (let i = 0; i < got.length; i++) {
      maxErr = Math.max(maxErr, Math.abs(got[i] - exp[i]));
      sum += got[i];
      if (got[i] > 0) nz++;
    }
    assert.ok(maxErr <= fx.tolerance, `max abs error ${maxErr} > ${fx.tolerance}`);
    assert.ok(Math.abs(sum - Number(c.sum)) < 0.01, `sum ${sum} vs ${c.sum}`);
    assert.equal(nz, Number(c.nonzero));
  });
}

test("rasterize: empty input is blank", () => {
  assert.equal(rasterize([]).reduce((a: number, b: number) => a + b, 0), 0);
});

test("topK softmax", () => {
  const t = topK([0, Math.log(3), -100], 2);
  assert.equal(t[0][0], 1);
  assert.ok(Math.abs(t[0][1] - 0.75) < 1e-9);
  assert.ok(Math.abs(t[1][1] - 0.25) < 1e-9);
});
