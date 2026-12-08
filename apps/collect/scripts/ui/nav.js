// Nav must fit inside the viewport (with side padding) on every page, size and language, with no overlaps
// and >= 44px tap targets. usage: node nav.js <url> <outDir>
const { chromium, webkit, devices } = require("playwright");
const [, , URL, OUT] = process.argv;
const SIZES = [["320", 320, 568, webkit, devices["iPhone SE"]], ["iphone-se", 375, 667, webkit, devices["iPhone SE"]], ["iphone-13", 390, 844, webkit, devices["iPhone 13"]],
  ["430", 430, 932, webkit, devices["iPhone 13"]], ["pixel-7", 412, 915, chromium, devices["Pixel 7"]], ["desktop", 1440, 900, chromium, {}]];
(async () => {
  const fails = [];
  const bs = { webkit: await webkit.launch(), chromium: await chromium.launch() };
  for (const [name, w, h, B, dev] of SIZES) {
    for (const lang of ["en", "gu"]) {
      for (const [page, path, consented] of [["intro", "/", false], ["write", "/", true], ["try", "/try", true], ["stats", "/stats", true]]) {
        const ctx = await bs[B.name()].newContext({ ...dev, viewport: { width: w, height: h } });
        await ctx.addInitScript(([lang, consented]) => {
          localStorage.setItem("gujhw.lang", JSON.stringify(lang));
          if (consented) { localStorage.setItem("gujhw.consent", JSON.stringify("v2")); localStorage.setItem("gujhw.done", "1234"); }
        }, [lang, consented]);
        const p = await ctx.newPage();
        await p.goto(URL + path + "?test=1", { waitUntil: "networkidle" });
        await p.evaluate(() => document.fonts.ready);
        await p.waitForTimeout(200);
        const r = await p.evaluate(() => {
          const els = [...document.querySelectorAll(".nav .brand, .nav nav a, .nav .count, .nav .lang")].filter((e) => e.offsetWidth && e.textContent.trim() !== "" || e.matches(".brand"));
          const rects = els.map((e) => { const b = e.getBoundingClientRect(); return { n: e.className || e.textContent.trim(), l: b.left, r: b.right, w: b.width, h: b.height, tap: !e.matches(".count") }; });
          const overlaps = [];
          for (let i = 1; i < rects.length; i++) if (rects[i].l < rects[i - 1].r - 0.5) overlaps.push(`${rects[i - 1].n}/${rects[i].n}`);
          return { vw: innerWidth, rects, overlaps, maxRight: Math.max(...rects.map((x) => x.r)), minLeft: Math.min(...rects.map((x) => x.l)), docW: document.documentElement.scrollWidth };
        });
        const small = r.rects.filter((x) => x.tap && (x.w < 44 || x.h < 44)).map((x) => `${x.n}:${Math.round(x.w)}x${Math.round(x.h)}`);
        const ok = r.maxRight <= r.vw - 8 && r.minLeft >= 8 && !r.overlaps.length && !small.length && r.docW <= r.vw;
        if (!ok) fails.push(`${name} ${lang} ${page}: right ${r.maxRight.toFixed(1)}/${r.vw} left ${r.minLeft.toFixed(1)} overlaps ${r.overlaps} small ${small} docW ${r.docW}`);
        if (["intro", "try"].includes(page) || name === "320") await p.screenshot({ path: `${OUT}/nav-${name}-${lang}-${page}.png`, clip: { x: 0, y: 0, width: w, height: 70 } });
        await ctx.close();
      }
    }
  }
  for (const b of Object.values(bs)) await b.close();
  console.log(fails.length ? fails.join("\n") + `\nFAILURES: ${fails.length}` : "ALL PASSED");
  process.exit(fails.length ? 1 : 0);
})();
