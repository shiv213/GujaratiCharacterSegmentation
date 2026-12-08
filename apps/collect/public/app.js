// Write page: prompts a character, captures strokes, queues samples. Format: shared/STROKE_FORMAT.md
(() => {
  "use strict";
  const G = window.GUJ, $ = (id) => document.getElementById(id);
  const SCHEMA = "gujhw.sample.v1";
  const html = document.documentElement;
  const intro = $("intro"), draw = $("draw"), padwrap = $("padwrap"), canvas = $("pad");
  const glyphEl = $("glyph"), hintEl = $("hint"), countEl = $("count"), controlsEl = $("controls"), promptEl = $("prompt");
  const instrEl = promptEl.querySelector(".instruction");
  const pad = window.GUJ_PAD.createPad(canvas, { placeholder: () => G.t("pad.placeholder") });
  G.lockGestures(draw);

  // ---------- intro (consent by action) ----------
  $("details").addEventListener("click", (e) => {
    const p = $("privacy"); p.hidden = !p.hidden;
    e.currentTarget.setAttribute("aria-expanded", String(!p.hidden));
  });
  $("start").addEventListener("click", () => { G.giveConsent(); showDraw(); });
  function showDraw() {
    html.classList.add("consented", "drawing");
    window.scrollTo(0, 0);
    layout();
    if (!current) nextPrompt();
  }

  // ---------- prompts ----------
  let buffer = [], current = null, promptedAt = null, fetching = null;
  let recent = G.get(G.LS.recent, []);
  const remember = (label) => { recent = [label, ...recent.filter((l) => l !== label)].slice(0, 12); G.set(G.LS.recent, recent); };
  function fetchPrompts() {
    if (fetching) return fetching;
    const avoid = [...new Set([...recent, ...buffer.map((p) => p.label), ...(current ? [current.label] : [])])].slice(0, 20);
    const q = new URLSearchParams({ writer: G.writerId, n: "12", done: String(G.get(G.LS.done, 0)), recent: avoid.join(",") });
    fetching = fetch(`/api/prompts?${q}`, { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d) => {
        const have = new Set(avoid);
        for (const p of d.prompts) if (!have.has(p.label)) { buffer.push(p); have.add(p.label); }
        const pool = G.get(G.LS.pool, []);
        G.set(G.LS.pool, [...d.prompts, ...pool].filter((p, i, a) => a.findIndex((x) => x.label === p.label) === i).slice(0, 120));
      })
      .catch(() => {})
      .finally(() => { fetching = null; });
    return fetching;
  }
  async function nextPrompt() {
    pad.clear();
    if (!buffer.length) {
      glyphEl.textContent = "…"; hintEl.textContent = " ";
      await fetchPrompts();
      if (!buffer.length) {
        const pool = G.get(G.LS.pool, []).filter((p) => !current || p.label !== current.label);
        if (pool.length) buffer.push(pool[Math.floor(Math.random() * pool.length)]);
      }
    }
    current = buffer.shift() || null;
    if (!current) { glyphEl.textContent = "⚠"; setTimeout(nextPrompt, 4000); return; }
    glyphEl.textContent = current.display;
    glyphEl.setAttribute("aria-label", `${current.label} (${current.hint})`);
    hintEl.textContent = current.hint || " ";
    fitGlyph();
    promptedAt = new Date().toISOString();
    if (buffer.length < 4) fetchPrompts();
  }

  // ---------- layout: hero glyph + largest square pad that fits ----------
  const px = (el, prop) => parseFloat(getComputedStyle(el)[prop]) || 0;
  function layout() {
    if (!html.classList.contains("consented")) return;
    const vw = window.innerWidth, vh = window.innerHeight;
    const landscape = vw > vh && vh < 560;
    draw.classList.toggle("landscape", landscape);
    const innerW = draw.clientWidth - px(draw, "paddingLeft") - px(draw, "paddingRight");
    const innerH = draw.clientHeight - px(draw, "paddingTop") - px(draw, "paddingBottom");
    const padMargins = px(padwrap, "marginTop") + px(padwrap, "marginBottom");
    const prof = $("profile");
    const profH = prof.hidden ? 0 : prof.offsetHeight + px(prof, "marginTop") + px(prof, "marginBottom");
    const textH = instrEl.offsetHeight + hintEl.offsetHeight + profH + px(promptEl, "paddingTop") + px(promptEl, "paddingBottom");
    let s, box, glyphW;
    if (landscape) {
      s = Math.max(140, Math.floor(Math.min(innerH - padMargins, innerW * 0.6)));
      box = Math.max(48, innerH - controlsEl.offsetHeight - px(controlsEl, "marginTop") - textH);
      glyphW = innerW - s - px(draw, "columnGap");
      controlsEl.style.maxWidth = "";
    } else {
      const fixed = controlsEl.offsetHeight + px(controlsEl, "marginTop") + padMargins + textH;
      // While the optional profile row is visible, the glyph (not the pad) gives up the space.
      const glyphTarget = profH ? Math.max(56, vh * 0.12) : Math.max(72, vh * 0.24);
      s = Math.max(140, Math.floor(Math.min(innerW, innerH - fixed - glyphTarget)));
      box = Math.max(60, Math.min(innerH - fixed - s, vh * 0.34));
      glyphW = innerW;
      controlsEl.style.maxWidth = Math.max(s, Math.min(innerW, 340)) + "px";
    }
    padwrap.style.height = s + "px";
    glyphEl.style.height = glyphEl.style.lineHeight = Math.floor(box) + "px";
    fitGlyph(box, glyphW);
    pad.setSize(s);
  }
  // font-size <= 0.62 x line box: Noto Sans Gujarati ink spans ~+1.0em / -0.4em, so marks never clip.
  let lastBox = 0, lastW = 0;
  function fitGlyph(box = lastBox, width = lastW) {
    lastBox = box; lastW = width;
    let fs = box * 0.62;
    glyphEl.style.fontSize = fs + "px";
    const w = glyphEl.scrollWidth;
    if (w > width * 0.96) { fs = fs * (width * 0.96) / w; glyphEl.style.fontSize = fs + "px"; }
    hintEl.style.marginTop = -Math.round(fs * 0.12) + "px";
  }
  let layoutQueued = false;
  const queueLayout = () => { if (!layoutQueued) { layoutQueued = true; requestAnimationFrame(() => { layoutQueued = false; layout(); }); } };
  window.addEventListener("resize", queueLayout);
  window.addEventListener("orientationchange", () => setTimeout(layout, 250));
  if (window.visualViewport) window.visualViewport.addEventListener("resize", queueLayout);
  if (document.fonts) document.fonts.ready.then(layout);
  G.onLang(() => { pad.render(); showCount(); layout(); });

  // ---------- count ----------
  function showCount(pop) {
    const n = G.get(G.LS.done, 0);
    countEl.textContent = n ? `✓ ${G.fmtNum(n)}` : "";
    countEl.title = G.t("count.title", { n });
    if (G.queueLength() && !navigator.onLine) countEl.title += " · " + G.t("queue.waiting", { n: G.queueLength() });
    if (pop) { countEl.classList.remove("pop"); void countEl.offsetWidth; countEl.classList.add("pop"); }
  }
  G.onQueue(() => showCount());

  // ---------- submit / skip ----------
  const MILESTONES = new Set([10, 25, 50, 100, 250, 500, 1000]);
  function shake() { canvas.classList.remove("shake"); void canvas.offsetWidth; canvas.classList.add("shake"); }
  canvas.addEventListener("animationend", () => canvas.classList.remove("shake"));
  function submit() {
    if (!current) return;
    pad.endActive();
    const { n, extent } = pad.bboxExtent();
    if (!n) { G.toast(G.t("toast.empty")); shake(); return; }
    if (current.group !== "sign" && (extent < pad.side * 0.08 || n < 4)) { G.toast(G.t("toast.small")); shake(); return; }
    const sample = {
      schema: SCHEMA, id: G.uuid(), kind: current.kind || "char", label: current.label, prompt_id: current.id,
      strokes: pad.strokes.map((st) => st.map((p) => p.slice())),
      canvas: { width: pad.side, height: pad.side, dpr: Math.round((window.devicePixelRatio || 1) * 100) / 100 },
      pointer_type: pad.pointerType, prompted_at: promptedAt, created_at: new Date().toISOString(),
      writer_id: G.writerId, session_id: G.sessionId, source: "web", client: G.client,
    };
    if (G.isTest) sample.is_test = true;
    G.enqueue(sample);
    remember(current.label);
    const done = G.get(G.LS.done, 0) + 1; G.set(G.LS.done, done);
    showCount(true);
    if (MILESTONES.has(done)) G.toast(G.t("toast.milestone", { n: done }), 2200);
    nextPrompt();
    if (done >= 5 && !G.get(G.LS.profile, null) && $("profile").hidden) { $("profile").hidden = false; layout(); }
  }
  function skip() { if (current) remember(current.label); nextPrompt(); }
  $("next").addEventListener("click", submit);
  $("undo").addEventListener("click", () => pad.undo());
  $("clear").addEventListener("click", () => pad.clear());
  $("skip").addEventListener("click", skip);
  document.addEventListener("keydown", (e) => {
    if (!html.classList.contains("consented") || e.target.closest("input, textarea")) return;
    if (e.key === "Enter") { e.preventDefault(); submit(); }
    else if (e.key === "Backspace" || ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z")) { e.preventDefault(); pad.undo(); }
    else if (e.key === "Escape") { e.preventDefault(); pad.clear(); }
  });

  // ---------- optional one-tap profile ----------
  for (const b of document.querySelectorAll("#profile .chips button")) {
    b.addEventListener("click", () => {
      const input = { pen: "stylus", touch: "finger", mouse: "mouse" }[pad.pointerType];
      G.set(G.LS.profile, "saved");
      G.set(G.LS.profilePending, { writer_id: G.writerId, native: b.dataset.v, ...(input ? { input } : {}) });
      $("profile").hidden = true; layout();
      G.flush();
      G.toast(G.t("toast.thanks"));
    });
  }
  $("profile-close").addEventListener("click", () => { G.set(G.LS.profile, "skipped"); $("profile").hidden = true; layout(); });

  // Read-only introspection for automated UI tests.
  window.__gujhwDebug = () => pad.debug();

  // ---------- boot ----------
  showCount();
  if (G.hasConsent()) showDraw();
})();
