// /try: run the latest published recognizer fully in the browser (onnxruntime-web, wasm) on the pad strokes.
// Model files: /models/latest.json -> /models/<version>/... (versioned, cached in the Cache API).
// Confirmed answers (✓, or the label picked after ✗) are saved as samples with source="try".
import { rasterize, topK } from "/raster.js";

const G = window.GUJ, $ = (id) => document.getElementById(id);
const main = $("trymain"), padwrap = $("padwrap"), canvas = $("pad"), resultEl = $("result");
const top1El = $("top1"), top1Hint = $("top1hint"), top1P = $("top1p"), altsEl = $("alts"), statusEl = $("status");
const feedbackEl = $("feedback"), consentEl = $("tryconsent"), modelLine = $("modelline");
const pad = window.GUJ_PAD.createPad(canvas, { placeholder: () => G.t("pad.placeholder"), onStrokeEnd: schedulePredict, onStart: () => G.toast && hideToast() });
G.lockGestures(main);
const hideToast = () => { const t = $("toast"); if (t) t.hidden = true; };

let session = null, ort = null, labels = [], latest = null, charset = [], hintOf = new Map();
let lastTop = [], answered = false, predictTimer = null, predictSeq = 0;
const fmtP = (p) => (p >= 0.995 ? "99%" : p < 0.01 ? "<1%" : Math.round(p * 100) + "%");
const pct = (p) => (G.lang === "gu" ? G.guDigits(fmtP(p)) : fmtP(p));

// ---------- layout ----------
const px = (el, prop) => parseFloat(getComputedStyle(el)[prop]) || 0;
function layout() {
  const vw = window.innerWidth, vh = window.innerHeight;
  const landscape = vw > vh && vh < 560;
  main.classList.toggle("landscape", landscape);
  const innerW = main.clientWidth - px(main, "paddingLeft") - px(main, "paddingRight");
  const innerH = main.clientHeight - px(main, "paddingTop") - px(main, "paddingBottom");
  let s;
  if (landscape) s = Math.min(innerH - px(padwrap, "marginTop") - px(padwrap, "marginBottom"), innerW * 0.58);
  else {
    // Reserve room for the full result block (top-1, alternatives, feedback, consent line) so nothing jumps later.
    const reserve = Math.max(resultEl.offsetHeight, G.hasConsent() ? 184 : 228);
    const other = $("tryhint").offsetHeight + reserve + modelLine.offsetHeight + px(padwrap, "marginTop") + px(padwrap, "marginBottom") + px(resultEl, "marginTop");
    s = Math.min(innerW, innerH - other - 8);
  }
  s = Math.max(140, Math.floor(s));
  padwrap.style.height = padwrap.style.width = s + "px";
  pad.setSize(s);
}
let lq = false;
const queueLayout = () => { if (!lq) { lq = true; requestAnimationFrame(() => { lq = false; layout(); }); } };
window.addEventListener("resize", queueLayout);
window.addEventListener("orientationchange", () => setTimeout(layout, 250));
if (window.visualViewport) window.visualViewport.addEventListener("resize", queueLayout);
if (document.fonts) document.fonts.ready.then(layout);

// ---------- model loading (lazy, versioned, cached) ----------
async function sha256hex(buf) {
  const d = await crypto.subtle.digest("SHA-256", buf);
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
}
async function fetchCached(cache, file) {
  let res = cache ? await cache.match(file.path) : null;
  let fromCache = !!res;
  if (!res) {
    res = await fetch(file.path);
    if (!res.ok) throw new Error(`${file.path}: ${res.status}`);
  }
  const buf = await res.clone().arrayBuffer();
  if (crypto.subtle && file.sha256 && (await sha256hex(buf)) !== file.sha256) {
    if (cache) await cache.delete(file.path);
    if (fromCache) return fetchCached(null, file); // stale/corrupt cache entry: refetch once
    throw new Error(`${file.path}: checksum mismatch`);
  }
  if (cache && !fromCache) await cache.put(file.path, res);
  return buf;
}
async function loadModel() {
  latest = await (await fetch("/models/latest.json", { cache: "no-store" })).json();
  const cache = window.caches ? await caches.open("gujhw-models").catch(() => null) : null;
  if (cache) {
    const keep = new Set(Object.values(latest.files).map((f) => new URL(f.path, location.href).href));
    for (const req of await cache.keys()) if (!keep.has(req.url)) await cache.delete(req);
  }
  const [modelBuf, labelBuf] = await Promise.all([fetchCached(cache, latest.files.model), fetchCached(cache, latest.files.labels)]);
  labels = JSON.parse(new TextDecoder().decode(labelBuf));
  ort = await import("/vendor/ort/ort.wasm.bundle.min.mjs");
  ort.env.wasm.wasmPaths = "/vendor/ort/";
  ort.env.wasm.numThreads = 1;
  session = await ort.InferenceSession.create(new Uint8Array(modelBuf), { executionProviders: ["wasm"] });
  showModelLine();
}
function showModelLine() {
  if (!latest) return;
  const d = new Date(latest.date + "T00:00:00Z");
  const date = d.toLocaleDateString(G.lang === "gu" ? "gu-IN" : "en-US", { month: "short", year: "numeric", timeZone: "UTC" });
  modelLine.textContent = G.t("try.model", { v: latest.version, date, n: latest.num_classes });
}
async function loadCharset() {
  try {
    charset = await (await fetch("/api/charset")).json();
    hintOf = new Map(charset.map((c) => [c.label, c]));
  } catch {}
}

// ---------- prediction ----------
function schedulePredict() {
  clearTimeout(predictTimer);
  predictTimer = setTimeout(predict, 120);
}
async function predict() {
  const seq = ++predictSeq;
  answered = false;
  if (!pad.strokes.length) { showEmpty(); return; }
  if (!session) return; // shown once loaded
  const x = rasterize(pad.strokes);
  const out = await session.run({ image: new ort.Tensor("float32", x, [1, 1, 64, 64]) });
  if (seq !== predictSeq) return;
  lastTop = topK(out.logits.data, 5).map(([i, p]) => [labels[i], p]);
  render();
}
const displayOf = (l) => hintOf.get(l)?.display ?? l;
function render() {
  statusEl.hidden = true;
  const [l, p] = lastTop[0];
  top1El.textContent = displayOf(l);
  top1Hint.textContent = hintOf.get(l)?.hint ?? "";
  top1P.textContent = pct(p);
  altsEl.replaceChildren(...lastTop.slice(1).map(([al, ap]) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "chip"; b.lang = "gu";
    b.append(displayOf(al), Object.assign(document.createElement("small"), { textContent: pct(ap) }));
    b.addEventListener("click", () => save(al));
    return b;
  }));
  feedbackEl.hidden = answered;
  consentEl.hidden = answered || G.hasConsent();
  resultEl.classList.add("has");
}
function showEmpty() {
  lastTop = [];
  top1El.textContent = ""; top1Hint.textContent = ""; top1P.textContent = "";
  altsEl.replaceChildren();
  feedbackEl.hidden = true; consentEl.hidden = true;
  resultEl.classList.remove("has");
  statusEl.hidden = false;
  statusEl.textContent = session ? G.t("try.empty") : G.t("try.loading");
}

// ---------- feedback -> confirmed sample ----------
function save(label) {
  if (!lastTop.length || !pad.strokes.length) return;
  G.giveConsent();
  const sample = {
    schema: "gujhw.sample.v1", id: G.uuid(), kind: "char", label, prompt_id: null,
    strokes: pad.strokes.map((st) => st.map((p) => p.slice())),
    canvas: { width: pad.side, height: pad.side, dpr: Math.round((window.devicePixelRatio || 1) * 100) / 100 },
    pointer_type: pad.pointerType, prompted_at: null, created_at: new Date().toISOString(),
    writer_id: G.writerId, session_id: G.sessionId, source: "try", client: G.client,
    prediction: { model_version: latest.version, top: lastTop.map(([l, p]) => [l, Math.round(p * 10000) / 10000]) },
  };
  if (G.isTest) sample.is_test = true;
  G.enqueue(sample);
  answered = true;
  closePicker();
  feedbackEl.hidden = true; consentEl.hidden = true;
  G.toast(G.t("try.saved"));
  queueLayout();
  setTimeout(() => { pad.clear(); showEmpty(); }, 900);
}
$("yes").addEventListener("click", () => lastTop.length && save(lastTop[0][0]));
$("no").addEventListener("click", openPicker);

// ---------- picker ----------
const picker = $("picker"), search = $("picker-search"), list = $("picker-list");
function chip(label, extra) {
  const b = document.createElement("button");
  b.type = "button"; b.className = "chip"; b.lang = "gu";
  b.append(displayOf(label));
  if (extra) b.append(Object.assign(document.createElement("small"), { textContent: extra }));
  b.addEventListener("click", () => save(label));
  return b;
}
function openPicker() {
  $("picker-top").replaceChildren(...lastTop.slice(1).map(([l]) => chip(l, hintOf.get(l)?.hint)));
  search.value = ""; filter();
  picker.hidden = false;
}
function closePicker() { picker.hidden = true; search.blur(); }
function filter() {
  const q = search.value.trim().toLowerCase();
  const norm = (s) => s.normalize("NFD").replace(/[̀-ͯ]/g, "");
  const items = charset.filter((c) => !q || c.label.includes(q) || norm(c.hint.toLowerCase()).startsWith(norm(q)) || norm(c.hint.toLowerCase()).includes(norm(q)) && q.length > 1);
  list.replaceChildren(...items.slice(0, 120).map((c) => chip(c.label)));
}
search.addEventListener("input", filter);
$("picker-cancel").addEventListener("click", closePicker);
picker.addEventListener("click", (e) => { if (e.target === picker) closePicker(); });

// ---------- tools ----------
$("undo").addEventListener("click", () => { pad.undo(); schedulePredict(); });
$("clear").addEventListener("click", () => { pad.clear(); predictSeq++; showEmpty(); });
document.addEventListener("keydown", (e) => {
  if (!picker.hidden) { if (e.key === "Escape") closePicker(); return; }
  if (e.key === "Escape") { pad.clear(); showEmpty(); }
  else if (e.key === "Backspace" || ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z")) { e.preventDefault(); pad.undo(); schedulePredict(); }
});
G.onLang(() => { pad.render(); showModelLine(); if (lastTop.length) render(); else showEmpty(); queueLayout(); });

// Read-only hooks for automated tests.
window.__gujhwDebug = () => pad.debug();
window.__gujhwTry = { get top() { return lastTop; }, get ready() { return !!session; }, get version() { return latest && latest.version; } };

layout();
showEmpty();
Promise.all([loadModel(), loadCharset()])
  .then(() => { showEmpty(); if (pad.strokes.length) predict(); })
  .catch((e) => { console.error(e); statusEl.hidden = false; statusEl.textContent = G.t("try.error"); });
