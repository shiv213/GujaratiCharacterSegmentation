// In-browser model path, run in Node with the same runtime (onnxruntime-web, wasm backend):
// JS rasterizer + int8 ONNX top-5 must match Python (ml/predict.py) and predict the fixture labels.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, writeFileSync, mkdtempSync, copyFileSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-web";
// @ts-ignore - plain JS module shared with the browser
import { rasterize, topK } from "../public/raster.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const APP = path.resolve(here, "..");
const REPO = path.resolve(APP, "../..");
const latest = JSON.parse(readFileSync(path.join(APP, "public/models/latest.json"), "utf8"));
const modelPath = path.join(APP, "public", latest.files.model.path);
const labels: string[] = JSON.parse(readFileSync(path.join(APP, "public", latest.files.labels.path), "utf8"));
const fixtures: { label: string; strokes: number[][][] }[] = JSON.parse(readFileSync(path.join(here, "fixtures/try_strokes.json"), "utf8"));

ort.env.wasm.numThreads = 1;
const session = await ort.InferenceSession.create(readFileSync(modelPath), { executionProviders: ["wasm"] });

async function predict(strokes: number[][][]) {
  const x = rasterize(strokes);
  const out = await session.run({ image: new ort.Tensor("float32", x, [1, 1, 64, 64]) });
  return (topK(out.logits.data as Float32Array, 5) as [number, number][]).map(([i, p]) => [labels[i], p] as [string, number]);
}

test("latest.json points at a consistent model", () => {
  assert.match(latest.version, /^v\d+$/);
  assert.equal(labels.length, latest.num_classes);
  assert.deepEqual(session.inputNames, ["image"]);
  assert.deepEqual(session.outputNames, ["logits"]);
});

test("JS inference predicts the fixture labels (top-1)", async () => {
  assert.ok(fixtures.length >= 8);
  for (const f of fixtures) {
    const top = await predict(f.strokes);
    assert.equal(top[0][0], f.label, `${f.label}: got ${top.map((t) => t[0]).join(" ")}`);
  }
});

const PY = path.join(REPO, "ml/.venv/bin/python");
test("JS top-5 matches Python ml/predict.py (same int8 model)", { skip: !existsSync(PY) && "ml/.venv not available" }, async () => {
  // predict.py loads <model-dir>/gujarati_hw.onnx; point it at the published int8 model.
  const dir = mkdtempSync(path.join(tmpdir(), "gujhw-parity-"));
  copyFileSync(modelPath, path.join(dir, "gujarati_hw.onnx"));
  copyFileSync(path.join(APP, "public", latest.files.labels.path), path.join(dir, "labels.json"));
  const inputs = fixtures.map((f, i) => {
    const p = path.join(dir, `s${i}.json`);
    writeFileSync(p, JSON.stringify({ strokes: f.strokes.map((s) => s.map((q) => [q[0], q[1]])) }));
    return p;
  });
  const outText = execFileSync(PY, [path.join(REPO, "ml/predict.py"), "--backend", "onnx", "--model-dir", dir, "-k", "5", ...inputs], { encoding: "utf8" });
  const lines = outText.trim().split("\n");
  assert.equal(lines.length, fixtures.length);
  for (let i = 0; i < fixtures.length; i++) {
    const py = lines[i].split(": ")[1].trim().split(/\s{2,}/).map((t) => { const [l, p] = t.split(" "); return [l, Number(p)] as [string, number]; });
    const js = await predict(fixtures[i].strokes);
    // Same probabilities at every rank. int8 logits produce exact ties, and tied entries may be ordered
    // differently (numpy argsort is not stable), so labels must agree except within a group of tied probabilities.
    assert.equal(js[0][0], py[0][0], `top-1 differs for ${fixtures[i].label}`);
    for (let k = 0; k < 5; k++) {
      assert.ok(Math.abs(js[k][1] - py[k][1]) < 2e-3, `rank ${k}: prob ${js[k][1]} vs ${py[k][1]}`);
      if (js[k][0] !== py[k][0]) {
        const tied = py.filter((t) => Math.abs(t[1] - js[k][1]) < 1e-3).map((t) => t[0]);
        const lastRankTie = Math.abs(js[k][1] - py[4][1]) < 1e-3; // may extend past the top-5 cut-off
        assert.ok(tied.includes(js[k][0]) || lastRankTie, `rank ${k}: ${js[k][0]} vs ${py[k][0]} not a tie`);
      }
    }
  }
});
