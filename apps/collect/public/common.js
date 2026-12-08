// Shared by all pages: i18n (one language at a time), storage, anonymous ids, consent, upload queue, nav.
// Exposes window.GUJ. Plain script, no dependencies.
(() => {
  "use strict";
  const APP_VERSION = "web-2.0.0";

  // ---------- storage ----------
  const get = (k, d) => { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch { return d; } };
  const set = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); return true; } catch { return false; } };
  const LS = {
    writer: "gujhw.writer", consent: "gujhw.consent", done: "gujhw.done", queue: "gujhw.queue", lang: "gujhw.lang",
    profile: "gujhw.profile", profilePending: "gujhw.profilePending", recent: "gujhw.recent", pool: "gujhw.pool",
  };
  const uuid = () => {
    if (crypto.randomUUID) return crypto.randomUUID();
    const b = crypto.getRandomValues(new Uint8Array(16));
    b[6] = (b[6] & 0x0f) | 0x40; b[8] = (b[8] & 0x3f) | 0x80;
    const h = [...b].map((x) => x.toString(16).padStart(2, "0")).join("");
    return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
  };
  let writerId = get(LS.writer, null);
  if (!writerId) { writerId = uuid(); set(LS.writer, writerId); }
  const sessionId = uuid();

  function clientInfo() {
    const ua = navigator.userAgent;
    const iPadDesktop = /Macintosh/.test(ua) && navigator.maxTouchPoints > 1;
    const ios = /iPhone|iPad|iPod/.test(ua) || iPadDesktop;
    const os = ios ? "iOS" : /Android/.test(ua) ? "Android" : /CrOS/.test(ua) ? "ChromeOS" : /Windows/.test(ua) ? "Windows" : /Macintosh/.test(ua) ? "macOS" : /Linux/.test(ua) ? "Linux" : "Other";
    let br;
    if (ios) br = /CriOS/.test(ua) ? "Chrome" : /FxiOS/.test(ua) ? "Firefox" : /EdgiOS/.test(ua) ? "Edge" : "Safari";
    else br = /SamsungBrowser/.test(ua) ? "Samsung Internet" : /Edg\//.test(ua) ? "Edge" : /OPR\//.test(ua) ? "Opera" : /Firefox\//.test(ua) ? "Firefox" : /Chrome\//.test(ua) ? "Chrome" : /Safari\//.test(ua) ? "Safari" : "Other";
    const device = /iPad/.test(ua) || iPadDesktop || (/Android/.test(ua) && !/Mobile/.test(ua)) ? "tablet" : /iPhone|iPod|Mobile/.test(ua) ? "phone" : "desktop";
    return { ua_family: `${os} ${br}`, device_class: device, app_version: APP_VERSION };
  }

  // ---------- i18n ----------
  const STR = {
    en: {
      "nav.write": "Write", "nav.try": "Try", "nav.progress": "Progress", "lang.switch": "ગુજરાતીમાં જુઓ", "lang.other": "ગુ",
      "intro.title": "Teach computers Gujarati handwriting",
      "intro.lead": "Write a few letters with your finger or pen. Each one helps build a free Gujarati handwriting keyboard.",
      "intro.start": "Start writing",
      "consent.line": "Your drawings are saved anonymously to train an open Gujarati keyboard.",
      "consent.details": "Details",
      "privacy.1": "We save only your pen strokes (position and timing), the device type, and any optional answer.",
      "privacy.2": "No login, names, emails or IP addresses. A random ID on this device groups your drawings.",
      "privacy.3": "The drawings may be shared as an open dataset.",
      "write.instruction": "Write this", "write.skip": "Skip", "write.next": "Next", "write.undo": "Undo last stroke", "write.clear": "Clear",
      "pad.placeholder": "write here", "pad.label": "Drawing area",
      "toast.empty": "Write the character first", "toast.small": "Write it a bit bigger", "toast.thanks": "Thanks!",
      "toast.milestone": "{n} written — thank you!", "count.title": "{n} written by you", "queue.waiting": "{n} waiting to upload",
      "profile.q": "Native Gujarati writer?", "profile.yes": "Yes", "profile.learning": "Learning", "profile.no": "No", "profile.close": "Dismiss",
      "try.hint": "Write any Gujarati letter", "try.loading": "Loading model…", "try.error": "Couldn't load the model. Check your connection and reload.",
      "try.correct": "Correct?", "try.yes": "Yes", "try.no": "No", "try.which": "Which one did you write?", "try.search": "Search, e.g. ka or ક",
      "try.saved": "Saved — thank you!", "try.model": "Model {v} · {date} · {n} characters", "try.consent": "Answering saves this drawing anonymously to train the model.",
      "try.empty": "Prediction appears here", "try.cancel": "Cancel",
      "stats.title": "samples collected", "stats.writers": "{n} writers", "stats.writer1": "1 writer", "stats.coverage": "{a} of {b} characters have 10+ samples",
      "stats.legend.few": "fewer", "stats.legend.many": "more", "stats.cta": "Help fill the gaps",
    },
    gu: {
      "nav.write": "લખો", "nav.try": "અજમાવો", "nav.progress": "પ્રગતિ", "lang.switch": "View in English", "lang.other": "EN",
      "intro.title": "કમ્પ્યુટરને ગુજરાતી હસ્તલેખન શીખવો",
      "intro.lead": "આંગળી કે પેનથી થોડા અક્ષરો લખો. દરેક અક્ષર મફત ગુજરાતી હસ્તલેખન કીબોર્ડ બનાવવામાં મદદ કરે છે.",
      "intro.start": "લખવાનું શરૂ કરો",
      "consent.line": "તમારા લખેલા અક્ષરો અનામી રીતે સચવાય છે અને ઓપન ગુજરાતી કીબોર્ડને તાલીમ આપવા વપરાય છે.",
      "consent.details": "વિગતો",
      "privacy.1": "ફક્ત તમારા પેન સ્ટ્રોક (સ્થાન અને સમય), ઉપકરણનો પ્રકાર અને વૈકલ્પિક જવાબ સાચવીએ છીએ.",
      "privacy.2": "લૉગિન, નામ, ઈમેલ કે IP સરનામું નહીં. આ ઉપકરણ પરનો રેન્ડમ ID તમારા અક્ષરોને જોડે છે.",
      "privacy.3": "આ અક્ષરો ઓપન ડેટાસેટ તરીકે શેર થઈ શકે છે.",
      "write.instruction": "આ લખો", "write.skip": "છોડો", "write.next": "આગળ", "write.undo": "છેલ્લો સ્ટ્રોક પાછો", "write.clear": "સાફ કરો",
      "pad.placeholder": "અહીં લખો", "pad.label": "લખવાની જગ્યા",
      "toast.empty": "પહેલાં અક્ષર લખો", "toast.small": "થોડું મોટું લખો", "toast.thanks": "આભાર!",
      "toast.milestone": "{n} લખ્યા — આભાર!", "count.title": "તમે {n} લખ્યા", "queue.waiting": "{n} અપલોડ બાકી",
      "profile.q": "ગુજરાતી તમારી માતૃભાષા છે?", "profile.yes": "હા", "profile.learning": "શીખું છું", "profile.no": "ના", "profile.close": "બંધ કરો",
      "try.hint": "કોઈ પણ ગુજરાતી અક્ષર લખો", "try.loading": "મૉડલ લોડ થાય છે…", "try.error": "મૉડલ લોડ ન થયું. કનેક્શન તપાસીને ફરી ખોલો.",
      "try.correct": "સાચું?", "try.yes": "હા", "try.no": "ના", "try.which": "તમે કયો અક્ષર લખ્યો?", "try.search": "શોધો, દા.ત. ka કે ક",
      "try.saved": "સાચવ્યું — આભાર!", "try.model": "મૉડલ {v} · {date} · {n} અક્ષરો", "try.consent": "જવાબ આપવાથી આ અક્ષર અનામી રીતે મૉડલની તાલીમ માટે સચવાશે.",
      "try.empty": "અનુમાન અહીં દેખાશે", "try.cancel": "રદ કરો",
      "stats.title": "નમૂના એકત્ર થયા", "stats.writers": "{n} લેખકો", "stats.writer1": "૧ લેખક", "stats.coverage": "{b} માંથી {a} અક્ષરોના 10+ નમૂના છે",
      "stats.legend.few": "ઓછા", "stats.legend.many": "વધુ", "stats.cta": "ખૂટતા અક્ષરો લખો",
    },
  };
  const guDigits = (s) => String(s).replace(/\d/g, (d) => "૦૧૨૩૪૫૬૭૮૯"[d]);
  let lang = get(LS.lang, null) || ((navigator.languages || [navigator.language || "en"]).some((l) => /^gu\b/i.test(l)) ? "gu" : "en");
  const listeners = [];
  const fmtNum = (n) => (lang === "gu" ? guDigits(Number(n).toLocaleString("en-IN")) : Number(n).toLocaleString("en-US"));
  function t(key, vars) {
    let s = (STR[lang] && STR[lang][key]) ?? STR.en[key] ?? key;
    if (vars) for (const [k, v] of Object.entries(vars)) s = s.replaceAll(`{${k}}`, typeof v === "number" ? fmtNum(v) : v);
    return s;
  }
  function applyI18n(root = document) {
    document.documentElement.lang = lang;
    for (const el of root.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
    for (const el of root.querySelectorAll("[data-i18n-aria]")) el.setAttribute("aria-label", t(el.dataset.i18nAria));
    for (const el of root.querySelectorAll("[data-i18n-title]")) el.title = t(el.dataset.i18nTitle);
    for (const el of root.querySelectorAll("[data-i18n-placeholder]")) el.placeholder = t(el.dataset.i18nPlaceholder);
    const btn = document.getElementById("lang");
    if (btn) { btn.textContent = t("lang.other"); btn.setAttribute("aria-label", t("lang.switch")); btn.title = t("lang.switch"); }
  }
  function setLang(l) {
    lang = l; set(LS.lang, l); applyI18n();
    for (const f of listeners) f(l);
  }

  // ---------- consent (by action: pressing Start / answering on /try) ----------
  const hasConsent = () => ["v1", "v2"].includes(get(LS.consent, null));
  const giveConsent = () => set(LS.consent, "v2");
  // Runs synchronously in <head>: returning writers never see the intro flash.
  document.documentElement.lang = lang;
  if (hasConsent()) document.documentElement.classList.add("consented");

  // ---------- upload queue (optimistic, persisted, retried; server de-duplicates by id) ----------
  const MAX_QUEUE = 250, MAX_BATCH_BYTES = 150 * 1024;
  let queue = get(LS.queue, []);
  let flushing = false, backoff = 0, retryTimer = null, offline = false;
  const queueListeners = [];
  const notifyQueue = () => { for (const f of queueListeners) f(queue.length, offline); };
  function persistQueue() {
    while (!set(LS.queue, queue) && queue.length > 1) queue.splice(0, Math.ceil(queue.length / 10));
    notifyQueue();
  }
  function enqueue(s) {
    queue.push(s);
    if (queue.length > MAX_QUEUE) queue.splice(0, queue.length - MAX_QUEUE);
    persistQueue();
    flush();
  }
  function takeBatch() {
    const batch = []; let bytes = 2;
    for (const s of queue) {
      const n = JSON.stringify(s).length + 1;
      if (batch.length && (bytes + n > MAX_BATCH_BYTES || batch.length >= 20)) break;
      batch.push(s); bytes += n;
    }
    return batch;
  }
  function scheduleRetry() {
    clearTimeout(retryTimer);
    backoff = Math.min(60000, backoff ? backoff * 2 : 2000);
    retryTimer = setTimeout(flush, backoff);
  }
  const post = (url, body) => fetch(url, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  async function flush() {
    if (flushing) return;
    flushing = true;
    try {
      const pending = get(LS.profilePending, null);
      if (pending) {
        const r = await post("/api/writer", pending);
        if (r.ok || r.status === 400) localStorage.removeItem(LS.profilePending);
      }
      while (queue.length) {
        const batch = takeBatch();
        let res;
        try { res = await post("/api/samples", { samples: batch }); } catch { offline = true; notifyQueue(); scheduleRetry(); return; }
        if (res.ok) {
          const d = await res.json();
          const done = new Set([...(d.accepted || []), ...(d.rejected || []).map((x) => x.id)]);
          if (d.rejected && d.rejected.length) console.warn("rejected samples", d.rejected);
          queue = queue.filter((s) => !done.has(s.id));
          if (!done.size) queue = queue.slice(batch.length);
        } else if (res.status === 400 || res.status === 413) {
          queue = queue.filter((s) => !batch.includes(s));
        } else { offline = res.status >= 500; notifyQueue(); scheduleRetry(); return; }
        offline = false; backoff = 0;
        persistQueue();
      }
    } catch { scheduleRetry(); } finally { flushing = false; }
  }
  function beaconFlush() {
    if (!queue.length || !navigator.sendBeacon) return;
    const batch = []; let bytes = 0;
    for (const s of queue) { const n = JSON.stringify(s).length; if (bytes + n > 60000) break; batch.push(s); bytes += n; }
    if (batch.length) navigator.sendBeacon("/api/samples", new Blob([JSON.stringify({ samples: batch })], { type: "application/json" }));
  }
  window.addEventListener("online", () => { backoff = 0; flush(); });
  window.addEventListener("pagehide", beaconFlush);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") beaconFlush();
    else { backoff = 0; flush(); }
  });

  // ---------- gestures: block pinch / double-tap zoom and rubber-banding inside an app surface ----------
  function lockGestures(root) {
    for (const ev of ["gesturestart", "gesturechange", "gestureend"]) document.addEventListener(ev, (e) => { if (!root.hidden) e.preventDefault(); });
    document.addEventListener("dblclick", (e) => { if (!root.hidden) e.preventDefault(); }, { passive: false });
    root.addEventListener("touchmove", (e) => { if (!e.target.closest(".scrollable")) e.preventDefault(); }, { passive: false });
  }

  // ---------- toast ----------
  let toastTimer = null;
  function toast(msg, ms = 1800) {
    const el = document.getElementById("toast");
    if (!el) return;
    el.textContent = msg; el.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => { el.hidden = true; }, ms);
  }

  // ---------- nav ----------
  function initNav() {
    const page = document.body.dataset.page;
    for (const a of document.querySelectorAll(".nav a[data-nav]")) {
      if (a.dataset.nav === page) a.setAttribute("aria-current", "page");
    }
    const btn = document.getElementById("lang");
    if (btn) btn.addEventListener("click", () => setLang(lang === "gu" ? "en" : "gu"));
    applyI18n();
  }

  window.GUJ = {
    APP_VERSION, LS, get, set, uuid, writerId, sessionId, client: clientInfo(),
    t, get lang() { return lang; }, onLang: (f) => listeners.push(f), applyI18n, guDigits, fmtNum,
    hasConsent, giveConsent, enqueue, flush, queueLength: () => queue.length, onQueue: (f) => queueListeners.push(f),
    lockGestures, toast, isTest: new URLSearchParams(location.search).get("test") === "1",
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initNav); else initNav();
  if (queue.length) setTimeout(flush, 500);
})();
