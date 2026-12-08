// Integration test against a real Postgres. Skipped unless TEST_DATABASE_URL is set, e.g.
//   TEST_DATABASE_URL=postgres://postgres@localhost:55432/collect_test npm test
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import type { AddressInfo } from "node:net";
import type http from "node:http";
import { randomUUID } from "node:crypto";
import { makePool, migrate, type Pool } from "../src/db.ts";
import { createApp } from "../src/app.ts";

const URL_ = process.env.TEST_DATABASE_URL;
const TOKEN = "test-token-0123456789abcdef";
let pool: Pool, server: http.Server, base = "";

before(async () => {
  if (!URL_) return;
  pool = makePool(URL_);
  await pool.query("DROP TABLE IF EXISTS samples, writers, schema_migrations");
  await migrate(pool);
  await migrate(pool); // idempotent
  server = await createApp({ pool, exportToken: TOKEN });
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
after(async () => {
  if (!URL_) return;
  await new Promise((r) => server.close(r));
  await pool.end();
});

const writer = randomUUID();
const mk = (label: string, extra: Record<string, unknown> = {}) => ({
  schema: "gujhw.sample.v1", id: randomUUID(), label, prompt_id: "c:" + label,
  strokes: [[[10, 10, 0, 0.5], [100, 120, 50, 0.5], [150, 60, 90, 0.5]]],
  canvas: { width: 300, height: 300, dpr: 2 }, pointer_type: "mouse",
  created_at: new Date().toISOString(), writer_id: writer, session_id: randomUUID(), source: "web",
  client: { ua_family: "macOS Chrome", device_class: "desktop", app_version: "test" }, ...extra,
});
const post = (path: string, body: unknown) =>
  fetch(base + path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });

test("end to end API", { skip: !URL_ && "TEST_DATABASE_URL not set" }, async () => {
  const page = await fetch(base + "/");
  assert.equal(page.status, 200);
  assert.match(await page.text(), /ગુજરાતી/);
  assert.equal((await fetch(base + "/stats")).status, 200);
  assert.equal((await fetch(base + "/fonts/NotoSansGujarati.woff2")).headers.get("content-type"), "font/woff2");
  assert.equal((await fetch(base + "/../package.json")).status, 404);

  const pr = await (await fetch(`${base}/api/prompts?writer=${writer}&n=12`)).json();
  assert.equal(pr.prompts.length, 12);
  assert.ok(pr.prompts[0].hint);

  const a = mk("ક"), b = mk("ખ"), t = mk("ગ", { is_test: true }), bad = mk("ZZ");
  let r = await post("/api/samples", { samples: [a, b, t, bad] });
  assert.equal(r.status, 200);
  let d = await r.json();
  assert.deepEqual(d.accepted.sort(), [a.id, b.id, t.id].sort());
  assert.equal(d.inserted, 3);
  assert.equal(d.rejected.length, 1);
  // retry is idempotent
  d = await (await post("/api/samples", { samples: [a] })).json();
  assert.deepEqual(d.accepted, [a.id]);
  assert.equal(d.inserted, 0);

  // recent labels for this writer are avoided
  const pr2 = await (await fetch(`${base}/api/prompts?writer=${writer}&n=30`)).json();
  for (const p of pr2.prompts) assert.ok(!["ક", "ખ", "ગ"].includes(p.label));

  assert.equal((await post("/api/writer", { writer_id: writer, native: "yes", handedness: "left" })).status, 200);
  assert.equal((await post("/api/writer", { writer_id: writer, native: "nah" })).status, 400);

  // payload cap
  const big = mk("ક", { strokes: [Array.from({ length: 2900 }, (_, i) => [i % 300, i % 300, i, 0.5])] });
  r = await post("/api/samples", { samples: [big, big, big, big, big] });
  assert.equal(r.status, 413);
  assert.equal((await post("/api/samples", { nope: 1 })).status, 400);

  const st = await (await fetch(base + "/api/stats")).json();
  assert.equal(st.total_samples, 2);
  assert.equal(st.writers, 1);
  assert.equal(st.tiers.tier1.covered, 2);
  assert.equal(st.labels.length, 499);

  assert.equal((await fetch(base + "/api/export")).status, 401);
  assert.equal((await fetch(base + "/api/export", { headers: { authorization: "Bearer wrong" } })).status, 401);
  const ex = await fetch(base + "/api/export", { headers: { authorization: `Bearer ${TOKEN}` } });
  assert.equal(ex.status, 200);
  const rows = (await ex.text()).trim().split("\n").map((l) => JSON.parse(l));
  assert.equal(rows.length, 2);
  assert.ok(rows.every((x) => !x.is_test));
  assert.equal(rows[0].writer_profile.native, "yes");
  assert.equal(rows[0].schema, "gujhw.sample.v1");
  const withTest = await (await fetch(base + "/api/export?include_test=1", { headers: { authorization: `Bearer ${TOKEN}` } })).text();
  assert.equal(withTest.trim().split("\n").length, 3);
});

test("export pagination", { skip: !URL_ && "TEST_DATABASE_URL not set" }, async () => {
  const { exportRows } = await import("../src/db.ts");
  const ids: string[] = [];
  for (let i = 0; i < 3; i++) {
    const batch = Array.from({ length: 20 }, () => mk("ઘ"));
    ids.push(...batch.map((s) => s.id));
    assert.equal((await post("/api/samples", { samples: batch })).status, 200);
  }
  const seen: string[] = [];
  for await (const row of exportRows(pool, { includeTest: false, pageSize: 7 })) seen.push(row.id as string);
  assert.equal(seen.length, 62);
  assert.equal(new Set(seen).size, 62);
  for (const id of ids) assert.ok(seen.includes(id));
});
