// Screenshot intro / write / try (with a real prediction) / stats on phones + desktop and sanity-check them.
// usage: node pages.js <url> <outDir> [fixtures.json]   (run from a dir where `playwright` is installed)
const { chromium, webkit, devices } = require("playwright");
const fs = require("fs");
const [, , URL, OUT, FIX] = process.argv;
const fixtures = JSON.parse(fs.readFileSync(FIX || `${__dirname}/../../test/fixtures/try_strokes.json`, "utf8"));
const TARGETS = [
  ["iphone-se", "webkit", { ...devices["iPhone SE"], viewport: { width: 375, height: 667 } }],
  ["iphone-13", "webkit", devices["iPhone 13"]],
  ["pixel-7", "chromium", devices["Pixel 7"]],
  ["desktop", "chromium", { viewport: { width: 1440, height: 900 } }],
];
const fails = [];
const check = (c, m) => { console.log(c ? "  ok  " : "  FAIL", m); if (!c) fails.push(m); };

// Replays a fixture (320px pad space) onto the live pad with real pointer input, scaled to the pad.
async function drawFixture(page, fx, useTouch) {
  const b = await page.locator("#pad").boundingBox();
  const k = (b.width - 4) / 320;
  const P = ([x, y]) => [b.x + 2 + x * k, b.y + 2 + y * k];
  if (useTouch) {
    const cdp = await page.context().newCDPSession(page);
    for (const st of fx.strokes) {
      const [x0, y0] = P(st[0]);
      await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x: x0, y: y0, id: 1 }] });
      for (const p of st.slice(1)) { const [x, y] = P(p); await cdp.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [{ x, y, id: 1 }] }); }
      await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
    }
  } else {
    for (const st of fx.strokes) {
      await page.mouse.move(...P(st[0])); await page.mouse.down();
      for (const p of st.slice(1)) await page.mouse.move(...P(p));
      await page.mouse.up();
    }
  }
}

(async () => {
  const browsers = { webkit: await webkit.launch(), chromium: await chromium.launch() };
  for (const [name, bname, opts] of TARGETS) {
    console.log(`== ${name} (${bname})`);
    const ctx = await browsers[bname].newContext({ ...opts, locale: "en-US" });
    const page = await ctx.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (m) => { if (m.type() === "error" && !/Refused to apply a stylesheet|cloudflareinsights/.test(m.text())) errors.push(m.text()); });
    const vh = page.viewportSize().height;

    // intro (fresh visitor): fits without scrolling
    await page.goto(URL + "/?test=1", { waitUntil: "networkidle" });
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: `${OUT}/${name}-intro.png` });
    const st = await page.evaluate(() => { const b = document.getElementById("start").getBoundingClientRect(); const f = document.querySelector(".intro .fine").getBoundingClientRect(); return { start: b.bottom, fine: f.bottom, scroll: document.querySelector(".intro").scrollHeight - document.querySelector(".intro").clientHeight }; });
    check(st.fine <= vh && st.scroll <= 0, `${name} intro fits (consent line bottom ${Math.round(st.fine)}/${vh}, overflow ${st.scroll})`);
    // gu toggle
    await page.click("#lang");
    await page.screenshot({ path: `${OUT}/${name}-intro-gu.png` });
    const gu = await page.evaluate(() => ({ h1: document.querySelector("h1").textContent, lang: document.documentElement.lang, hasLatin: /[A-Za-z]{3}/.test(document.querySelector(".intro").innerText) }));
    check(gu.lang === "gu" && !gu.hasLatin, `${name} Gujarati mode shows only Gujarati (${gu.h1})`);
    await page.click("#lang");

    // write
    await page.click("#start");
    await page.waitForFunction(() => document.getElementById("glyph").textContent !== "…");
    await page.waitForTimeout(300);
    await drawFixture(page, fixtures[0], false);
    await page.screenshot({ path: `${OUT}/${name}-write.png` });
    const g = await page.evaluate(() => { const r = (s) => document.querySelector(s).getBoundingClientRect(); return { pad: r("#pad").height, controls: r("#controls").bottom, glyph: r("#glyph").height, scroll: document.documentElement.scrollHeight - innerHeight }; });
    check(g.controls <= vh && g.pad >= 250 && g.scroll <= 0, `${name} write fits (pad ${Math.round(g.pad)}, glyph box ${Math.round(g.glyph)}, controls bottom ${Math.round(g.controls)}/${vh})`);
    // profile row after 5
    const req = page.waitForRequest((r) => r.url().endsWith("/api/samples"));
    await page.click("#next");
    check(JSON.parse((await req).postData()).samples[0].source === "web", `${name} write sample posted`);
    for (let i = 0; i < 4; i++) { await drawFixture(page, fixtures[(i + 1) % fixtures.length], false); await page.click("#next"); await page.waitForTimeout(150); }
    check(await page.isVisible("#profile"), `${name} one-tap profile row shown after 5`);
    await page.screenshot({ path: `${OUT}/${name}-write-profile.png` });
    // returning user skips intro
    await page.goto(URL + "/?test=1", { waitUntil: "networkidle" });
    check(!(await page.isVisible("#intro")) && (await page.isVisible("#pad")), `${name} returning writer goes straight to writing`);

    // try: draw a fixture, wait for prediction
    await page.goto(URL + "/try?test=1", { waitUntil: "networkidle" });
    await page.waitForFunction(() => window.__gujhwTry && window.__gujhwTry.ready, null, { timeout: 30000 });
    const fx = fixtures[name === "pixel-7" ? 2 : name === "desktop" ? 6 : name === "iphone-13" ? 7 : 0];
    await drawFixture(page, fx, bname === "chromium" && name !== "desktop");
    await page.waitForFunction(() => window.__gujhwTry.top.length > 0, null, { timeout: 5000 });
    await page.waitForTimeout(300);
    const top = await page.evaluate(() => window.__gujhwTry.top);
    check(top[0][0] === fx.label, `${name} /try predicts ${fx.label}: got ${top.map((t) => t[0] + " " + t[1].toFixed(2)).join(", ")}`);
    await page.screenshot({ path: `${OUT}/${name}-try.png` });
    const tg = await page.evaluate(() => { const r = (s) => document.querySelector(s).getBoundingClientRect(); return { pad: r("#pad").height, model: r("#modelline").bottom, line: document.getElementById("modelline").textContent, fb: !document.getElementById("feedback").hidden }; });
    check(tg.model <= vh + 1 && tg.pad >= 240 && tg.fb, `${name} try fits (pad ${Math.round(tg.pad)}, model line "${tg.line}" bottom ${Math.round(tg.model)}/${vh})`);
    // ✗ -> picker -> pick -> saved with source=try + prediction
    await page.click("#no");
    await page.waitForSelector("#picker:not([hidden])");
    await page.fill("#picker-search", "ka");
    await page.waitForTimeout(150);
    await page.screenshot({ path: `${OUT}/${name}-try-picker.png` });
    const req2 = page.waitForRequest((r) => r.url().endsWith("/api/samples"));
    await page.locator("#picker-list .chip").first().click();
    const s2 = JSON.parse((await req2).postData()).samples[0];
    check(s2.source === "try" && s2.prediction && s2.prediction.top.length === 5 && s2.label === "ક", `${name} picker saves try sample (label ${s2.label}, model ${s2.prediction && s2.prediction.model_version})`);

    // stats
    await page.goto(URL + "/stats", { waitUntil: "networkidle" });
    await page.waitForTimeout(300);
    await page.screenshot({ path: `${OUT}/${name}-stats.png` });
    check(errors.length === 0, `${name} no console errors ${errors.join(" | ")}`);
    await ctx.close();
  }
  for (const b of Object.values(browsers)) await b.close();
  console.log(fails.length ? `FAILURES: ${fails.length}` : "ALL PASSED");
  process.exit(fails.length ? 1 : 0);
})();
