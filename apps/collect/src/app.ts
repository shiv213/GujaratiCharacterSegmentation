// HTTP app: static frontend + JSON API. Uses only node:http (no framework).
import http from "node:http";
import { readFileSync, readdirSync, statSync, existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync, brotliCompressSync, constants as zc } from "node:zlib";
import { timingSafeEqual, createHash } from "node:crypto";
import { loadCharset, buildPrompts, type PromptItem } from "./charset.ts";
import { selectPrompts } from "./prompts.ts";
import { validateSample, validateProfile, isUuid, MAX_BODY_BYTES, MAX_BATCH, type Sample } from "./schema.ts";
import { RateLimiter } from "./ratelimit.ts";
import * as db from "./db.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.resolve(here, "../public");
// onnxruntime-web runtime for /try. The Docker build copies these into public/vendor/ort/; in local dev they
// are served straight from node_modules.
const ORT_FILES = ["ort.wasm.bundle.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"];
const ORT_DIST = path.resolve(here, "../node_modules/onnxruntime-web/dist");

const TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".woff2": "font/woff2",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".txt": "text/plain; charset=utf-8",
  ".webmanifest": "application/manifest+json",
  ".mjs": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
};

interface StaticFile { body: Buffer; gz: Buffer | null; br: Buffer | null; type: string; etag: string; immutable: boolean }

// Long-lived caching only for content-addressed / versioned paths.
const isImmutable = (rel: string) => rel.startsWith("/fonts/") || rel.startsWith("/vendor/") || /^\/models\/v[^/]+\//.test(rel);

function makeFile(rel: string, body: Buffer): StaticFile {
  const ext = path.extname(rel);
  const type = TYPES[ext] ?? "application/octet-stream";
  const compressible = /^(text|application\/(json|manifest|wasm|octet-stream))|svg/.test(type);
  const big = body.length > 512 * 1024;
  return {
    body,
    gz: compressible ? gzipSync(body, { level: big ? 6 : 9 }) : null,
    br: compressible ? brotliCompressSync(body, { params: { [zc.BROTLI_PARAM_QUALITY]: big ? 6 : 11, [zc.BROTLI_PARAM_SIZE_HINT]: body.length } }) : null,
    type,
    etag: '"' + createHash("sha1").update(body).digest("hex").slice(0, 16) + '"',
    immutable: isImmutable(rel),
  };
}

function loadStatic(dir: string): Map<string, StaticFile> {
  const files = new Map<string, StaticFile>();
  const walk = (d: string) => {
    for (const name of readdirSync(d)) {
      if (name.startsWith(".")) continue;
      const full = path.join(d, name);
      if (statSync(full).isDirectory()) { walk(full); continue; }
      const rel = "/" + path.relative(dir, full).split(path.sep).join("/");
      files.set(rel, makeFile(rel, readFileSync(full)));
    }
  };
  walk(dir);
  for (const f of ORT_FILES) {
    const rel = "/vendor/ort/" + f;
    if (!files.has(rel) && existsSync(path.join(ORT_DIST, f))) files.set(rel, makeFile(rel, readFileSync(path.join(ORT_DIST, f))));
  }
  return files;
}

const SECURITY_HEADERS = {
  "x-content-type-options": "nosniff",
  "referrer-policy": "no-referrer",
  "permissions-policy": "camera=(), microphone=(), geolocation=()",
  "content-security-policy":
    "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self' 'wasm-unsafe-eval'; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
};

export interface AppOptions {
  pool: db.Pool;
  exportToken?: string;
  words?: PromptItem[];
  wordShare?: number;
}

export async function createApp(opts: AppOptions) {
  const { pool } = opts;
  const classes = loadCharset();
  const prompts = buildPrompts(classes);
  const tierOf = new Map(classes.map((c) => [c.label, c.tier]));
  const words = opts.words ?? [];
  const known = new Set<string>([...prompts.map((p) => p.label), ...words.map((w) => w.label)]);
  const staticFiles = loadStatic(PUBLIC_DIR);
  const charsetJson = JSON.stringify(prompts.map((p) => ({ label: p.label, display: p.display, hint: p.hint, group: p.group, tier: p.tier })));

  // label -> count (non-test), refreshed periodically and bumped on insert.
  let counts = await db.labelCounts(pool);
  const refresh = setInterval(() => {
    db.labelCounts(pool).then((c) => (counts = c)).catch((e) => console.error("count refresh failed:", e.message));
  }, 60_000);
  refresh.unref();

  let statsCache: { at: number; body: string } | null = null;
  const sampleLimiter = new RateLimiter(240, 2); // per writer: burst 240, then 2 samples/s (120/min)
  const globalLimiter = new RateLimiter(3000, 50); // whole service
  const promptLimiter = new RateLimiter(60, 1);

  function send(res: http.ServerResponse, status: number, body: unknown, headers: Record<string, string> = {}) {
    const json = JSON.stringify(body);
    res.writeHead(status, { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", ...SECURITY_HEADERS, ...headers });
    res.end(json);
  }

  async function readBody(req: http.IncomingMessage): Promise<Buffer> {
    const len = Number(req.headers["content-length"] ?? 0);
    if (len > MAX_BODY_BYTES) throw Object.assign(new Error("payload too large"), { status: 413 });
    const chunks: Buffer[] = [];
    let size = 0;
    for await (const chunk of req) {
      size += (chunk as Buffer).length;
      if (size > MAX_BODY_BYTES) throw Object.assign(new Error("payload too large"), { status: 413 });
      chunks.push(chunk as Buffer);
    }
    return Buffer.concat(chunks);
  }

  function checkToken(req: http.IncomingMessage): boolean {
    const token = opts.exportToken;
    if (!token || token.length < 16) return false;
    const h = req.headers.authorization ?? "";
    const m = /^Bearer (.+)$/.exec(h);
    if (!m) return false;
    const a = createHash("sha256").update(m[1]).digest();
    const b = createHash("sha256").update(token).digest();
    return timingSafeEqual(a, b);
  }

  async function handleApi(req: http.IncomingMessage, res: http.ServerResponse, url: URL) {
    const route = `${req.method} ${url.pathname}`;
    switch (route) {
      case "GET /api/health":
        await pool.query("SELECT 1");
        return send(res, 200, { ok: true });

      case "GET /api/charset": {
        res.writeHead(200, { "content-type": "application/json; charset=utf-8", "cache-control": "public, max-age=3600", ...SECURITY_HEADERS });
        return res.end(charsetJson);
      }

      case "GET /api/prompts": {
        const writer = url.searchParams.get("writer");
        const n = Math.min(30, Math.max(1, Number(url.searchParams.get("n") ?? 10) || 10));
        const recent = new Set(
          (url.searchParams.get("recent") ?? "").split(",").map((s) => s.trim()).filter((s) => known.has(s)).slice(0, 20),
        );
        let writerSamples = Number(url.searchParams.get("done") ?? 0) || 0;
        if (isUuid(writer)) {
          if (!promptLimiter.take(writer)) return send(res, 429, { error: "slow down" });
          const info = await db.writerInfo(pool, writer.toLowerCase());
          writerSamples = Math.max(writerSamples, info.count);
          for (const l of info.recent.slice(0, 8)) recent.add(l);
        }
        const items = selectPrompts(prompts, { n, counts, writerSamples, recent, words, wordShare: opts.wordShare ?? 0 });
        return send(res, 200, {
          prompts: items.map((p) => ({ id: p.id, kind: p.kind, label: p.label, display: p.display, hint: p.hint, tier: p.tier, group: p.group })),
        });
      }

      case "POST /api/samples": {
        const body = await readBody(req);
        let parsed: unknown;
        try { parsed = JSON.parse(body.toString("utf8")); } catch { return send(res, 400, { error: "invalid JSON" }); }
        const list = Array.isArray(parsed) ? parsed : (parsed as { samples?: unknown })?.samples;
        if (!Array.isArray(list) || list.length === 0) return send(res, 400, { error: "expected {samples:[...]}" });
        if (list.length > MAX_BATCH) return send(res, 413, { error: `max ${MAX_BATCH} samples per batch` });
        const ok: Sample[] = [];
        const rejected: { id: unknown; error: string }[] = [];
        for (const raw of list) {
          const v = validateSample(raw, known);
          if (v.ok) ok.push(v.sample);
          else rejected.push({ id: (raw as { id?: unknown })?.id ?? null, error: v.error });
        }
        const writers = new Set(ok.map((s) => s.writer_id));
        for (const w of writers) {
          const n = ok.filter((s) => s.writer_id === w).length;
          if (!sampleLimiter.take(w, n) || !globalLimiter.take("all", n))
            return send(res, 429, { error: "rate limited, retry later" }, { "retry-after": "30" });
        }
        const inserted = await db.insertSamples(pool, ok, (l) => tierOf.get(l) ?? null);
        for (const s of ok) if (!s.is_test && inserted.includes(s.id)) counts.set(s.label, (counts.get(s.label) ?? 0) + 1);
        // Already-present ids (client retries) count as accepted.
        return send(res, 200, { accepted: ok.map((s) => s.id), inserted: inserted.length, rejected });
      }

      case "POST /api/writer": {
        const body = await readBody(req);
        let parsed: unknown;
        try { parsed = JSON.parse(body.toString("utf8")); } catch { return send(res, 400, { error: "invalid JSON" }); }
        const v = validateProfile(parsed);
        if (!v.ok) return send(res, 400, { error: v.error });
        if (!promptLimiter.take(v.writer_id)) return send(res, 429, { error: "slow down" });
        await db.upsertProfile(pool, v.writer_id, v.profile);
        return send(res, 200, { ok: true });
      }

      case "GET /api/stats": {
        if (!statsCache || Date.now() - statsCache.at > 15_000) {
          const t = await db.totals(pool);
          const fresh = await db.labelCounts(pool);
          counts = fresh;
          const tiers: Record<string, { labels: number; covered: number; at_least_10: number; at_least_50: number; samples: number }> = {};
          for (const p of prompts) {
            const k = `tier${p.tier}`;
            const c = fresh.get(p.label) ?? 0;
            const e = (tiers[k] ??= { labels: 0, covered: 0, at_least_10: 0, at_least_50: 0, samples: 0 });
            e.labels++; e.samples += c;
            if (c > 0) e.covered++;
            if (c >= 10) e.at_least_10++;
            if (c >= 50) e.at_least_50++;
          }
          const labels = prompts.map((p) => ({ label: p.label, display: p.display, hint: p.hint, tier: p.tier, group: p.group, count: fresh.get(p.label) ?? 0 }));
          statsCache = { at: Date.now(), body: JSON.stringify({ total_samples: t.samples, writers: t.writers, tiers, labels, generated_at: new Date().toISOString() }) };
        }
        res.writeHead(200, { "content-type": "application/json; charset=utf-8", "cache-control": "public, max-age=15", ...SECURITY_HEADERS });
        return res.end(statsCache.body);
      }

      case "GET /api/export": {
        if (!checkToken(req)) return send(res, 401, { error: "unauthorized" }, { "www-authenticate": "Bearer" });
        const includeTest = url.searchParams.get("include_test") === "1";
        const since = url.searchParams.get("since") ?? undefined;
        if (since && Number.isNaN(Date.parse(since))) return send(res, 400, { error: "bad since" });
        res.writeHead(200, { "content-type": "application/x-ndjson; charset=utf-8", "cache-control": "no-store" });
        for await (const row of db.exportRows(pool, { includeTest, since })) {
          if (!res.write(JSON.stringify(row) + "\n")) await new Promise((r) => res.once("drain", r));
        }
        return res.end();
      }
    }
    return send(res, 404, { error: "not found" });
  }

  function serveStatic(req: http.IncomingMessage, res: http.ServerResponse, url: URL) {
    let p = url.pathname;
    if (p === "/") p = "/index.html";
    else if (p === "/stats" || p === "/stats/") p = "/stats.html";
    else if (p === "/try" || p === "/try/") p = "/try.html";
    const f = staticFiles.get(p);
    if (!f || (req.method !== "GET" && req.method !== "HEAD")) {
      res.writeHead(404, { "content-type": "text/plain", ...SECURITY_HEADERS });
      return res.end("not found");
    }
    const headers: Record<string, string> = {
      "content-type": f.type,
      etag: f.etag,
      "cache-control": f.immutable ? "public, max-age=31536000, immutable" : "no-cache",
      vary: "accept-encoding",
      ...SECURITY_HEADERS,
    };
    if (req.headers["if-none-match"] === f.etag) { res.writeHead(304, headers); return res.end(); }
    const ae = String(req.headers["accept-encoding"] ?? "");
    let body = f.body;
    if (f.br && /\bbr\b/.test(ae) && f.br.length < f.body.length) { body = f.br; headers["content-encoding"] = "br"; }
    else if (f.gz && /\bgzip\b/.test(ae) && f.gz.length < f.body.length) { body = f.gz; headers["content-encoding"] = "gzip"; }
    headers["content-length"] = String(body.length);
    res.writeHead(200, headers);
    res.end(req.method === "HEAD" ? undefined : body);
  }

  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url ?? "/", "http://localhost");
    try {
      if (url.pathname.startsWith("/api/")) await handleApi(req, res, url);
      else serveStatic(req, res, url);
    } catch (e) {
      const err = e as Error & { status?: number };
      // Never log request headers / IPs; only the route and error message.
      if (!err.status) console.error(`${req.method} ${url.pathname} failed:`, err.message);
      if (!res.headersSent) send(res, err.status ?? 500, { error: err.status ? err.message : "server error" });
      else res.destroy();
    }
  });
  server.on("close", () => clearInterval(refresh));
  return server;
}
