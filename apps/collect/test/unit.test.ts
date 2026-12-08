import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { loadCharset, buildPrompts, romanize } from "../src/charset.ts";
import { selectPrompts, deficitWeight, tier1Share, mulberry32 } from "../src/prompts.ts";
import { validateSample, validateProfile, codepointsOf, LIMITS } from "../src/schema.ts";
import { RateLimiter } from "../src/ratelimit.ts";

const classes = loadCharset();
const prompts = buildPrompts(classes);
const known = new Set(prompts.map((p) => p.label));
const W = "3f2b8c1e-1a2b-4c3d-8e9f-0a1b2c3d4e5f";

function sample(over: Record<string, unknown> = {}) {
  return {
    schema: "gujhw.sample.v1",
    id: "11111111-2222-4333-8444-555555555555",
    label: "ક",
    prompt_id: "c:ક",
    strokes: [[[10.04, 20.06, 0, 0.5], [30, 40, 16, 0.5], [50, 60, 33, 0.51234]], [[70, 20, 400]]],
    canvas: { width: 320, height: 320, dpr: 3 },
    pointer_type: "touch",
    created_at: "2026-12-07T10:00:00.000Z",
    writer_id: W,
    session_id: "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
    client: { ua_family: "iOS Safari", device_class: "phone", app_version: "web-1.0.0" },
    ...over,
  };
}

test("charset: 499 labels, bundled copy matches shared/", () => {
  assert.equal(classes.length, 499);
  assert.equal(classes.filter((c) => c.tier === 1).length, 81);
  const shared = new URL("../../../shared/charset.json", import.meta.url);
  const local = new URL("../charset.json", import.meta.url);
  if (existsSync(shared)) assert.deepEqual(JSON.parse(readFileSync(local, "utf8")), JSON.parse(readFileSync(shared, "utf8")), "run npm run sync-charset");
});

test("romanized hints", () => {
  const r = (l: string) => romanize(classes.find((c) => c.label === l)!);
  assert.equal(r("ક"), "ka");
  assert.equal(r("કા"), "kā");
  assert.equal(r("કં"), "kaṁ");
  assert.equal(r("ક્ષ"), "kṣa");
  assert.equal(r("ક્ષિ"), "kṣi");
  assert.equal(r("અં"), "aṁ");
  assert.equal(r("૩"), "3 (tran)");
  for (const p of prompts) assert.ok(p.hint.length > 0, `hint for ${p.label}`);
  assert.equal(prompts.find((p) => p.label === "ા")!.display, "◌ા");
});

test("schema: valid sample is normalized", () => {
  const v = validateSample(sample(), known);
  assert.ok(v.ok, JSON.stringify(v));
  if (!v.ok) return;
  assert.deepEqual(v.sample.strokes[0][0], [10, 20.1, 0, 0.5]);
  assert.equal(v.sample.strokes[0][2][3], 0.51);
  assert.deepEqual(v.sample.strokes[1][0], [70, 20, 400, null]); // 3-element points (iOS/Android) accepted
  assert.deepEqual(v.sample.codepoints, ["U+0A95"]);
  assert.equal(v.sample.is_test, false);
  assert.equal(v.sample.source, "web");
});

test("schema: rejects bad input", () => {
  const bad: [Record<string, unknown>, RegExp][] = [
    [{ label: "X" }, /unknown label/],
    [{ id: "nope" }, /UUID/],
    [{ writer_id: "x" }, /writer_id/],
    [{ strokes: [] }, /strokes/],
    [{ strokes: [[]] }, /points/],
    [{ strokes: [[[1, 2]]] }, /point must be/],
    [{ strokes: [[[1, "2", 3]]] }, /non-numeric/],
    [{ strokes: [[[1, NaN, 3]]] }, /non-numeric/],
    [{ strokes: [[[5000, 2, 3]]] }, /outside/],
    [{ strokes: [[[1, 2, -5]]] }, /timestamp/],
    [{ strokes: [[[1, 2, 3, 7]]] }, /pressure/],
    [{ canvas: { width: 10, height: 10 } }, /canvas/],
    [{ created_at: "yesterday" }, /created_at/],
    [{ schema: "other.v9" }, /schema/],
    [{ codepoints: ["U+0A96"] }, /codepoints/],
    [{ strokes: Array.from({ length: LIMITS.maxStrokes + 1 }, () => [[1, 1, 1]]) }, /strokes/],
  ];
  for (const [over, re] of bad) {
    const v = validateSample(sample(over), known);
    assert.equal(v.ok, false, JSON.stringify(over));
    if (!v.ok) assert.match(v.error, re);
  }
  assert.equal(validateSample(null, known).ok, false);
  assert.equal(validateSample([], known).ok, false);
});

test("schema: is_test flag, unknown pointer types, client strings sanitized", () => {
  const v = validateSample(sample({ is_test: true, pointer_type: "laser", client: { ua_family: "<script>iOS Safari</script>" } }), known);
  assert.ok(v.ok);
  if (!v.ok) return;
  assert.equal(v.sample.is_test, true);
  assert.equal(v.sample.pointer_type, "unknown");
  assert.equal(v.sample.client.ua_family, "scriptiOS Safari/script");
});

test("codepointsOf", () => {
  assert.deepEqual(codepointsOf("ક્ષ"), ["U+0A95", "U+0ACD", "U+0AB7"]);
});

test("profile validation", () => {
  assert.deepEqual(validateProfile({ writer_id: W, native: "yes", age_band: "18-29" }), { ok: true, writer_id: W, profile: { native: "yes", age_band: "18-29" } });
  assert.equal(validateProfile({ writer_id: W, native: "maybe" }).ok, false);
  assert.equal(validateProfile({ writer_id: "x" }).ok, false);
  const v = validateProfile({ writer_id: W, name: "Alice" });
  assert.ok(v.ok && !("name" in v.profile), "unknown keys are dropped");
});

test("weights: deficit weighting is monotone", () => {
  assert.equal(deficitWeight(5, 5), 1);
  assert.ok(deficitWeight(6, 5) < deficitWeight(5, 5));
  assert.ok(deficitWeight(50, 0) < deficitWeight(10, 0));
  assert.ok(tier1Share(0) > tier1Share(100));
});

test("prompts: favor under-collected labels", () => {
  const rng = mulberry32(1);
  const counts = new Map<string, number>();
  for (const p of prompts) counts.set(p.label, 100);
  const starved = ["કા", "ખી", "ગુ", "ઘે", "ચો"];
  for (const l of starved) counts.set(l, 0);
  let hits = 0, total = 0;
  for (let i = 0; i < 400; i++) {
    for (const p of selectPrompts(prompts, { n: 10, counts, writerSamples: 100, recent: new Set(), rng })) {
      total++;
      if (starved.includes(p.label)) hits++;
    }
  }
  // 5 starved labels out of 418 tier-2 labels would be ~1% uniformly; they should dominate.
  assert.ok(hits / total > 0.3, `starved share ${hits / total}`);
});

test("prompts: new writers get mostly tier 1, experienced writers get more tier 2", () => {
  const rng = mulberry32(2);
  const counts = new Map<string, number>();
  const share = (writerSamples: number) => {
    let t1 = 0, n = 0;
    for (let i = 0; i < 300; i++) for (const p of selectPrompts(prompts, { n: 10, counts, writerSamples, recent: new Set(), rng })) { n++; if (p.tier === 1) t1++; }
    return t1 / n;
  };
  const fresh = share(0), vet = share(500);
  assert.ok(fresh > 0.6 && fresh < 0.8, `fresh ${fresh}`);
  assert.ok(vet > 0.18 && vet < 0.33, `veteran ${vet}`);
});

test("prompts: no repeats within a batch and recent labels avoided", () => {
  const rng = mulberry32(3);
  const counts = new Map<string, number>();
  const recent = new Set(prompts.filter((p) => p.tier === 1).slice(0, 70).map((p) => p.label));
  for (let i = 0; i < 200; i++) {
    const out = selectPrompts(prompts, { n: 30, counts, writerSamples: 0, recent, rng });
    assert.equal(out.length, 30);
    assert.equal(new Set(out.map((p) => p.label)).size, 30);
    for (const p of out) assert.ok(!recent.has(p.label));
  }
});

test("prompts: tiny charset never repeats back-to-back", () => {
  const rng = mulberry32(4);
  const tiny = prompts.slice(0, 2);
  const out = selectPrompts(tiny, { n: 10, counts: new Map(), writerSamples: 0, recent: new Set(), rng });
  for (let i = 1; i < out.length; i++) assert.notEqual(out[i].label, out[i - 1].label);
});

test("prompts: word hook", () => {
  const rng = mulberry32(5);
  const words = [{ id: "w:ઘર", kind: "word" as const, label: "ઘર", tier: 3, group: "word", display: "ઘર", hint: "ghar" }];
  const out = selectPrompts(prompts, { n: 20, counts: new Map(), writerSamples: 0, recent: new Set(), rng, words, wordShare: 0.5 });
  assert.equal(out.filter((p) => p.kind === "word").length, 1); // each word at most once per batch
  const none = selectPrompts(prompts, { n: 20, counts: new Map(), writerSamples: 0, recent: new Set(), rng });
  assert.ok(none.every((p) => p.kind === "char"));
});

test("rate limiter", () => {
  let now = 0;
  const rl = new RateLimiter(3, 1, () => now);
  assert.ok(rl.take("a", 3));
  assert.ok(!rl.take("a"));
  assert.ok(rl.take("b"));
  now += 1000;
  assert.ok(rl.take("a"));
  assert.ok(!rl.take("a"));
});

test("schema: /try samples carry the model prediction", () => {
  const ok = validateSample(sample({ source: "try", prompt_id: null, prediction: { model_version: "v0", top: [["ક", 0.91234567], ["ખ", 0.01]] } }), known);
  assert.ok(ok.ok, JSON.stringify(ok));
  if (ok.ok) {
    assert.equal(ok.sample.source, "try");
    assert.deepEqual(ok.sample.prediction, { model_version: "v0", top: [["ક", 0.9123], ["ખ", 0.01]] });
  }
  for (const bad of [{ model_version: "v0", top: [["ZZ", 0.5]] }, { model_version: "v0", top: [["ક", 2]] }, { top: [] }, "v0"]) {
    assert.equal(validateSample(sample({ source: "try", prediction: bad }), known).ok, false, JSON.stringify(bad));
  }
  const plain = validateSample(sample(), known);
  assert.ok(plain.ok && !("prediction" in plain.sample));
});
