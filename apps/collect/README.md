# apps/collect — crowdsourced Gujarati handwriting (strokes)

A small web tool where volunteers write prompted Gujarati characters with a finger, Apple Pencil/stylus or mouse,
and can try the latest recognizer in the browser. It stores the **raw pen strokes** used to train it (`ml/`).

Pages (one language at a time, EN / ગુ toggle, default from the browser language): **Write** `/` (intro → consent by pressing
Start → prompted writing; returning writers skip the intro), **Try** `/try` (draw anything, live top-5 from the latest model,
"Correct? ✓ / ✗" saves a confirmed sample), **Progress** `/stats` (total + coverage grid).

- Live: **https://contribute.shivvtrivedi.com** (Cloudflare → Railway) and **https://collect-production-4664ee44.up.railway.app** · progress: [`/stats`](https://collect-production-4664ee44.up.railway.app/stats)
- Railway project `gujarati-handwriting` (workspace "Shiv Trivedi's Projects"): services `collect` (this app) + `Postgres`.
- Sample format: [`shared/STROKE_FORMAT.md`](../../shared/STROKE_FORMAT.md) (`gujhw.sample.v1`, maps to the iOS/Android contribute files).

![phone screenshot](docs/screenshot.png)

More: `docs/{iphone-se,iphone-13,pixel-7,desktop}-{intro,write,try,stats}.png` (+ `-intro-gu`, `-write-profile`, `-try-picker`, landscape).

## How it works

| piece | file |
|---|---|
| HTTP server (plain `node:http`, only dep is `pg`; TypeScript run via Node ≥22.18 type stripping) | `src/app.ts`, `src/server.ts` |
| Postgres schema + automatic migrations on startup (advisory-locked) | `src/db.ts` |
| Sample / profile validation | `src/schema.ts` |
| Prompt selection (fewest-samples weighting, tier-1 boost for new writers, no repeats, word hook) | `src/prompts.ts` |
| Charset + romanized hints (bundled copy of `shared/charset.json`) | `src/charset.ts`, `charset.json` |
| Frontend (vanilla JS, no build step, self-hosted subset Noto Sans Gujarati, 68 KB) | `public/` |
| Shared: i18n strings, ids, consent, upload queue, nav | `public/common.js` |
| Drawing pad (pointer capture, palm rejection, display smoothing) used by Write and Try | `public/pad.js` |
| Rasterizer — exact JS port of `ml/gujhw/raster.py` (contract v1) + softmax/top-k | `public/raster.js` |
| Try page (lazy onnxruntime-web, model cache, feedback/picker) | `public/try.js`, `public/try.html` |
| Published models (`latest.json` + versioned dirs) | `public/models/` |

Frontend: Pointer Events + `getCoalescedEvents()`, `touch-action: none`, palm rejection once a pen is seen, quadratic smoothing
for display only. Each submit is queued in `localStorage` and uploaded in batches with exponential-backoff retry
(server de-duplicates by sample id, so retries are safe). Shortcuts: **Enter** next, **Backspace / Ctrl+Z** undo, **Esc** clear.
After 5 samples an optional one-tap row asks "Native Gujarati writer? Yes / Learning / No" (input device is auto-detected); ✕ dismisses it.

### API

| | |
|---|---|
| `GET /api/prompts?writer=<uuid>&n=12&recent=a,b` | next prompts `{prompts:[{id,label,display,hint,tier,group,kind}]}` |
| `POST /api/samples` `{samples:[…]}` | ≤25 samples, ≤200 KB body; returns `{accepted, inserted, rejected}`; per-writer rate limit (burst 240, 2/s) |
| `POST /api/writer` | optional anonymous profile (enums only) |
| `GET /api/charset` | labels + display + romanized hints (for the /try picker) |
| `GET /api/stats` | public totals, writers, per-tier coverage, per-label counts (test samples excluded) |
| `GET /api/export[?include_test=1&since=ISO]` | NDJSON stream, `Authorization: Bearer $EXPORT_TOKEN` |
| `GET /api/health` | DB ping |

Add `?test=1` to the page URL to flag your samples `is_test` (excluded from stats and exports by default).

## Try page and model publishing

- Inference runs fully in the browser: `onnxruntime-web` (wasm backend, single thread) is lazy-loaded only on `/try` from
  `/vendor/ort/` (self-hosted; the Docker build copies the 3 runtime files out of the npm package, ~2.9 MB brotli).
- Input = `public/raster.js` (identical to the Python reference); predictions run 120 ms after each stroke.
- Models are served from `/models/<version>/` (immutable caching) with `/models/latest.json` (no-cache) pointing at the current one:
  `{version, date, num_classes, metrics, files: {model, labels, meta: {path, sha256, bytes}}, versions}`. The client keeps the model
  in the Cache API keyed by versioned URL, verifies sha256, and drops other versions.
- Feedback: ✓ saves the drawing with the top-1 label; ✗ opens a picker (the other 4 candidates + a search over the 499 labels by
  character or romanization). Saved as a normal sample with `source: "try"` and `prediction: {model_version, top}`. Unanswered drawings
  are never sent. Answering is the consent action (a one-line notice is shown if the user hasn't consented yet).

Publish a new model (after `ml/` exports `model/gujarati_hw.int8.onnx`, `labels.json`, `meta.json`):

```sh
cd apps/collect
node scripts/publish_model.ts               # next version (v0, v1, …), keeps the last 3, then `railway up -s collect --ci`
node scripts/publish_model.ts --no-deploy   # just update public/models/ (e.g. to test locally first)
```

It refuses to republish an unchanged model (sha256) unless `--force`. Current: **v0** (499 classes, 2.1 MB int8).

## Mobile behaviour

- Writing screen is locked to the viewport (`100dvh`, document `overflow: hidden` while writing, `overscroll-behavior: none`):
  no rubber-banding, pull-to-refresh or address-bar jumps. `touch-action: none` + iOS `gesture*`/`dblclick` handlers block
  pinch- and double-tap-zoom on the writing screen (the intro and stats pages stay zoomable).
- No text selection / callout / magnifier on the pad or buttons; all tap targets ≥ 44 px; inputs ≥ 16 px (no iOS focus zoom).
- Landscape phones get a two-column layout (prompt + controls left, pad right). Rotating mid-character keeps the strokes
  (rescaled into the new pad; a stroke in progress is ended first). Re-layout on `resize`, `orientationchange`, `visualViewport`.
- Palm rejection: once a stylus is seen, touches are ignored; a second pointer during a stroke is ignored; two fingers landing
  together (pinch) discard the accidental mark; a pen landing during a finger stroke takes over.
- Uploads: `localStorage` queue, retried with backoff, on `online`, and when the tab becomes visible again; when it is hidden
  (`visibilitychange`/`pagehide`) a `sendBeacon` pushes pending samples.
- PWA: `manifest.webmanifest`, icons (192/512/maskable), `apple-touch-icon`, `theme-color` — "Add to Home Screen" works on iOS/Android
  (no service worker, so nothing goes stale after deploys).
- UI checks (dev only; run from a directory with `playwright` + browsers installed):
  `node scripts/ui/pages.js <url> <outdir>` (WebKit iPhone SE/13, Chromium Pixel 7 + desktop: intro fits, language toggle, write,
  profile row, returning writer, /try prediction on real fixture strokes, ✗ → picker → saved sample, stats) and
  `node scripts/ui/mobile.js <url> <outdir>` (tap targets, scroll lock, rotation, palm rejection, offline flush, landscape).

## Local development

```sh
cd apps/collect
npm install
# any Postgres works; e.g. a throwaway cluster:
initdb -D /tmp/pg -U postgres -A trust && pg_ctl -D /tmp/pg -o "-p 55432 -k ''" start
createdb -h localhost -p 55432 -U postgres collect
DATABASE_URL=postgres://postgres@localhost:55432/collect EXPORT_TOKEN=dev-token-0123456789 npm run dev
open http://localhost:8080
```

Tests (`node:test`): `npm test` runs the unit tests (schema, prompt weighting, romanization, rate limiting), the
rasterizer parity test against `shared/raster_fixtures.json`, and the model test: the published int8 model run with
onnxruntime-web in Node must predict the labels of `test/fixtures/try_strokes.json` and match `ml/predict.py`'s top-5
(probabilities within 2e-3; skipped without `ml/.venv`). Regenerate those fixtures with
`ml/.venv/bin/python apps/collect/scripts/make_try_fixtures.py`.
With `TEST_DATABASE_URL=postgres://postgres@localhost:55432/collect_test npm test` the API integration tests also run
(they drop and recreate the tables in that database). `npm run typecheck` runs `tsc`.

If `shared/charset.json` changes, run `npm run sync-charset` (a test fails if the bundled copy is stale) and redeploy.

## Deploy

```sh
cd apps/collect
railway up -s collect --ci        # builds the Dockerfile (node:24-alpine) and deploys
railway logs -s collect
```

Custom domain: `contribute.shivvtrivedi.com` is attached to the `collect` service (verified, Railway certificate issued). Cloudflare DNS:
`CNAME contribute → 4ezssp5q.up.railway.app` and `TXT _railway-verify.contribute → railway-verify=962773e4…` (full value:
`railway domain status contribute.shivvtrivedi.com -s collect`).

Service variables: `DATABASE_URL=${{Postgres.DATABASE_URL}}` (private network) and `EXPORT_TOKEN`.
The export token lives **only** in Railway and in the gitignored `apps/collect/.env.local`
(`EXPORT_TOKEN=…`, `COLLECT_URL=…`). To rotate: generate a new one, `railway variable set EXPORT_TOKEN --stdin -s collect`, update `.env.local`.

## Exporting training data

```sh
ml/.venv/bin/python tools/collect_export/export.py            # reads token + URL from apps/collect/.env.local
ml/.venv/bin/python tools/collect_export/export.py --import-app path/to/ios-or-android-export.json
```

Writes to `data/raw/collected/` (gitignored): `samples.ndjson` (canonical rows), `<label>/<id>.png`
(64×64 contract rasterization via `ml/gujhw/raster.py`, dark ink on white), `labels.json` + `split.json`
(the `ml/gujhw/datasets.py` layout; split is **by writer**, ~15 % of writers in val), `index.csv` (id, label, **writer_id**, split, profile…),
and `contract_64.npz` (exact contract-domain arrays + writer ids).

## Privacy

- Stored per sample: strokes (x, y, time, pressure), canvas size, pointer type, coarse browser family (e.g. "iOS Safari") and device class,
  prompt + timestamps, a random per-device writer id and per-visit session id. Optional profile answers are fixed enums.
- **Not** stored: names, emails, free text, IP addresses, raw user-agent strings. The app never logs request headers or IPs
  (only route + error message on failures). Rate limiting is keyed on the anonymous writer id, in memory only.
- The custom domain is currently proxied through Cloudflare (orange cloud), so Cloudflare also sees visitor IPs; its Web Analytics
  auto-injected beacon is blocked by the app's CSP. Use DNS-only (grey cloud) or disable Web Analytics for this hostname to avoid both.
- Railway's edge proxy may keep its own HTTP access logs (including IPs) per Railway's policies; the app has no access to change that.
- Consent is by action: pressing Start (or answering ✓/✗ on /try) under a one-line notice with expandable details; the data is intended to be shared as an open dataset. To delete a writer's data:
  `DELETE FROM samples WHERE writer_id = '…'; DELETE FROM writers WHERE writer_id = '…';` (the writer id is in their browser's `localStorage["gujhw.writer"]`).
