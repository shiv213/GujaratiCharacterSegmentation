// Mobile hardening checks. usage: node mobile.js <url> <docsDir>
const { chromium, webkit, devices } = require("playwright");
const [, , URL, DOCS] = process.argv;
const out = [];
const log = (...a) => { out.push(a.join(" ")); console.log(...a); };
const fail = [];
const check = (cond, msg) => { if (!cond) fail.push(msg); log(cond ? "  ok  " : "  FAIL", msg); };

async function audit(page, label) {
  // tap targets, input font sizes, scroll lock
  return page.evaluate(() => {
    const vis = (e) => { const r = e.getBoundingClientRect(); const cs = getComputedStyle(e); return r.width > 0 && r.height > 0 && cs.visibility !== "hidden" && !e.closest("[hidden]"); };
    const small = [];
    for (const e of document.querySelectorAll("button, a, input[type=checkbox]")) {
      if (!vis(e)) continue;
      if (e.matches("input[type=checkbox]")) continue; // whole label is the target
      if (e.closest(".fine, .privacy")) continue; // inline text links (Details) are padded to 44px tall but narrow
      const r = e.getBoundingClientRect();
      if (r.height < 44 || r.width < 44) small.push(`${e.id || e.className || e.tagName}:${Math.round(r.width)}x${Math.round(r.height)}`);
    }
    const inputs = [...document.querySelectorAll("input:not([type=checkbox]), select, textarea")].filter(vis).filter((e) => parseFloat(getComputedStyle(e).fontSize) < 16).map((e) => e.id);
    const de = document.documentElement;
    return { small, inputs, scrollable: de.scrollHeight - innerHeight, htmlOverflow: getComputedStyle(document.body).position === "fixed" && getComputedStyle(document.body).overflow === "hidden" ? "hidden" : "visible", padTouch: getComputedStyle(document.getElementById("pad")).touchAction,
      drawTouch: getComputedStyle(document.getElementById("draw")).touchAction, overscroll: getComputedStyle(de).overscrollBehaviorY,
      userSelect: getComputedStyle(document.getElementById("draw")).webkitUserSelect || getComputedStyle(document.getElementById("draw")).userSelect };
  });
}

async function geometry(page) {
  return page.evaluate(() => {
    const r = (s) => { const b = document.querySelector(s).getBoundingClientRect(); return { t: Math.round(b.top), b: Math.round(b.bottom), l: Math.round(b.left), r: Math.round(b.right) }; };
    return { vw: innerWidth, vh: innerHeight, pad: r("#pad"), controls: r("#controls"), glyph: r("#glyph"), hint: r("#hint"), landscape: document.getElementById("draw").classList.contains("landscape") };
  });
}
const inside = (g) => g.pad.t >= 0 && g.pad.b <= g.vh && g.pad.r <= g.vw && g.controls.b <= g.vh && g.controls.r <= g.vw && g.pad.b - g.pad.t >= 200;

async function drawMouse(page) {
  const b = await page.locator("#pad").boundingBox();
  const pt = (x, y) => [b.x + x * b.width, b.y + y * b.height];
  await page.mouse.move(...pt(0.25, 0.3)); await page.mouse.down();
  for (let i = 0; i <= 24; i++) { const a = Math.PI * (1 + 1.6 * i / 24); await page.mouse.move(...pt(0.42 + 0.17 * Math.cos(a), 0.5 + 0.17 * Math.sin(a))); }
  await page.mouse.up();
  await page.mouse.move(...pt(0.65, 0.25)); await page.mouse.down(); await page.mouse.move(...pt(0.65, 0.78), { steps: 12 }); await page.mouse.up();
}
const strokeCount = (page) => page.evaluate(() => window.__gujhwDebug ? window.__gujhwDebug().strokes : -1);

async function start(page) {
  await page.goto(URL + "/?test=1", { waitUntil: "networkidle" });
  await page.click("#start");
  await page.waitForFunction(() => document.getElementById("glyph").textContent !== "…");
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(250);
}
async function setGlyph(page) {
  await page.evaluate(() => { document.getElementById("glyph").textContent = "કૈ"; document.getElementById("hint").textContent = "kai"; window.dispatchEvent(new Event("resize")); });
  await page.waitForTimeout(150);
}

(async () => {
  const wk = await webkit.launch();
  const cr = await chromium.launch();
  const targets = [
    // name, browser, device, portrait size, landscape size
    ["iphone-se", wk, devices["iPhone SE"], { width: 375, height: 667 }, { width: 667, height: 375 }],
    ["iphone-13", wk, devices["iPhone 13"], { width: 390, height: 844 }, { width: 844, height: 390 }],
    ["pixel-7", cr, devices["Pixel 7"], { width: 412, height: 915 }, { width: 915, height: 412 }],
  ];
  for (const [name, browser, dev, portrait, land] of targets) {
    log(`\n== ${name} (${browser === wk ? "WebKit" : "Chromium"})`);
    const ctx = await browser.newContext({ ...dev, viewport: portrait });
    const page = await ctx.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    // ignore Playwright's own screenshot style injection (blocked by our CSP in WebKit) and the deliberately failed uploads
    page.on("console", (m) => { const t = m.text(); if (m.type() === "error" && !/Refused to apply a stylesheet|cloudflareinsights|internal error|INTERNET_DISCONNECTED|Failed to load resource/.test(t)) errors.push(t); });

    // intro
    await page.goto(URL + "/?test=1", { waitUntil: "networkidle" });
    await page.screenshot({ path: `${DOCS}/mobile-${name}-intro.png` });
    const ia = await audit(page);
    check(ia.small.length === 0, `${name} intro tap targets >= 44px ${ia.small.join(" ")}`);
    const manifest = await page.evaluate(async () => { const l = document.querySelector('link[rel=manifest]'); const r = await fetch(l.href); const j = await r.json(); const ic = await fetch(document.querySelector('link[rel=apple-touch-icon]').href); return { ok: r.ok, icons: j.icons.length, display: j.display, apple: ic.ok && ic.headers.get("content-type") }; });
    check(manifest.ok && manifest.icons === 3 && manifest.display === "standalone" && manifest.apple === "image/png", `${name} manifest + apple-touch-icon ${JSON.stringify(manifest)}`);

    // drawing screen, portrait
    await page.click("#start");
    await page.waitForFunction(() => document.getElementById("glyph").textContent !== "…");
    await page.evaluate(() => document.fonts.ready); await page.waitForTimeout(250);
    await setGlyph(page);
    await drawMouse(page);
    await page.screenshot({ path: `${DOCS}/mobile-${name}-draw.png` });
    const da = await audit(page);
    check(da.small.length === 0, `${name} draw tap targets >= 44px ${da.small.join(" ")}`);
    check(da.scrollable <= 0 && da.htmlOverflow === "hidden", `${name} document locked (scroll ${da.scrollable}, overflow ${da.htmlOverflow})`);
    check(da.padTouch === "none" && da.drawTouch === "none", `${name} touch-action none on pad/draw screen`);
    check(da.overscroll === "none", `${name} overscroll-behavior none`);
    check(da.userSelect === "none", `${name} user-select none (${da.userSelect})`);
    let g = await geometry(page);
    check(inside(g) && !g.landscape, `${name} portrait fits: pad ${g.pad.b - g.pad.t}px, controls bottom ${g.controls.b}/${g.vh}`);

    // orientation change mid-drawing: strokes preserved + rescaled
    const before = await page.evaluate(() => window.__gujhwDebug());
    await page.setViewportSize(land);
    await page.waitForTimeout(500);
    const after = await page.evaluate(() => window.__gujhwDebug());
    g = await geometry(page);
    check(after.strokes === before.strokes && after.strokes === 2, `${name} strokes kept across rotation (${before.strokes} -> ${after.strokes})`);
    const k = after.side / before.side;
    check(Math.abs(after.first[0] - before.first[0] * k) < 0.2 && after.maxCoord <= after.side + 1, `${name} strokes rescaled to new pad (side ${before.side} -> ${after.side})`);
    check(inside(g) && g.landscape, `${name} landscape ${land.width}x${land.height} fits: pad ${g.pad.b - g.pad.t}px, controls bottom ${g.controls.b}/${g.vh}, glyph ${g.glyph.b - g.glyph.t}px`);
    await page.screenshot({ path: `${DOCS}/mobile-${name}-landscape.png` });
    const la = await audit(page);
    check(la.small.length === 0 && la.scrollable <= 0, `${name} landscape tap targets/no scroll ${la.small.join(" ")} ${la.scrollable}`);
    // submit after rotation -> canvas reported = new size
    const reqP = page.waitForRequest((r) => r.url().endsWith("/api/samples") && r.method() === "POST");
    await page.click("#next");
    const sample = JSON.parse((await reqP).postData()).samples[0];
    const mx = Math.max(...sample.strokes.flat().map((p) => Math.max(p[0], p[1])));
    check(sample.canvas.width === after.side && mx <= sample.canvas.width + 1, `${name} submitted canvas ${sample.canvas.width} matches pad, max coord ${mx}`);

    // back to portrait, profile sheet (after 5)
    await page.setViewportSize(portrait); await page.waitForTimeout(300);
    for (let i = 0; i < 4; i++) { await drawMouse(page); await page.click("#next"); await page.waitForTimeout(250); }
    await page.waitForSelector("#profile:not([hidden])");
    await page.screenshot({ path: `${DOCS}/mobile-${name}-profile.png` });
    const pa = await audit(page);
    check(pa.small.length === 0, `${name} profile tap targets >= 44px ${pa.small.join(" ")}`);
    const pg = await geometry(page);
    check(inside(pg), `${name} write still fits with the profile row (pad ${pg.pad.b - pg.pad.t}px)`);
    await page.setViewportSize(land); await page.waitForTimeout(300);
    await page.screenshot({ path: `${DOCS}/mobile-${name}-profile-landscape.png` });
    await page.click("#profile-close");
    await page.setViewportSize(portrait); await page.waitForTimeout(200);

    // offline queue + visibilitychange flush
    // outage simulated by failing uploads (no 'online' event, so only visibilitychange can trigger the retry)
    const block = (r) => r.abort("internetdisconnected");
    await page.route("**/api/samples", block);
    await drawMouse(page); await page.click("#next"); await page.waitForTimeout(600);
    const q1 = await page.evaluate(() => JSON.parse(localStorage.getItem("gujhw.queue") || "[]").length);
    await page.unroute("**/api/samples", block);
    const flushReq = page.waitForRequest((r) => r.url().endsWith("/api/samples"), { timeout: 5000 }).then(() => true).catch(() => false);
    await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange"))); // visible -> flush()
    const flushed = await flushReq;
    await page.waitForTimeout(800);
    const q2 = await page.evaluate(() => JSON.parse(localStorage.getItem("gujhw.queue") || "[]").length);
    check(q1 === 1 && flushed && q2 === 0, `${name} offline sample queued (${q1}) and flushed on visibilitychange (${q2} left)`);
    // hidden -> beacon
    await page.route("**/api/samples", block);
    await drawMouse(page); await page.click("#next"); await page.waitForTimeout(400);
    await page.unroute("**/api/samples", block);
    const beacon = page.waitForRequest((r) => r.url().endsWith("/api/samples"), { timeout: 4000 }).then(() => true).catch(() => false);
    await page.evaluate(() => { Object.defineProperty(document, "visibilityState", { value: "hidden", configurable: true }); document.dispatchEvent(new Event("visibilitychange")); });
    check(await beacon, `${name} beacon sent when page hidden`);

    // palm rejection / multi-touch (Chromium: real touch events via CDP)
    if (browser === cr) {
      await page.evaluate(() => { delete document.visibilityState; });
      await page.click("#clear");
      const cdp = await ctx.newCDPSession(page);
      const b = await page.locator("#pad").boundingBox();
      const P = (x, y, id) => ({ x: b.x + x * b.width, y: b.y + y * b.height, id });
      const T = (type, pts) => cdp.send("Input.dispatchTouchEvent", { type, touchPoints: pts });
      // finger 1 draws a long stroke; finger 2 (palm) lands mid-stroke and moves -> must be ignored
      await T("touchStart", [P(0.2, 0.2, 1)]);
      for (let i = 1; i <= 10; i++) await T("touchMove", [P(0.2 + i * 0.05, 0.2, 1)]);
      await page.waitForTimeout(200);
      await T("touchStart", [P(0.7, 0.2, 1), P(0.5, 0.9, 2)]);
      for (let i = 1; i <= 6; i++) await T("touchMove", [P(0.7, 0.2 + i * 0.05, 1), P(0.5 + i * 0.03, 0.9, 2)]);
      await T("touchEnd", [P(0.5, 0.9, 2)]);
      await T("touchEnd", []);
      let d = await page.evaluate(() => window.__gujhwDebug());
      check(d.strokes === 1 && d.points >= 16, `${name} second pointer during a stroke ignored (strokes ${d.strokes}, points ${d.points})`);
      // two fingers at once (pinch) -> the accidental young stroke is discarded
      await T("touchStart", [P(0.4, 0.5, 3)]);
      await T("touchStart", [P(0.4, 0.5, 3), P(0.6, 0.6, 4)]);
      for (let i = 1; i <= 5; i++) await T("touchMove", [P(0.4 - i * 0.03, 0.5, 3), P(0.6 + i * 0.03, 0.6, 4)]);
      await T("touchEnd", []);
      d = await page.evaluate(() => window.__gujhwDebug());
      check(d.strokes === 1, `${name} pinch does not leave a mark (strokes ${d.strokes})`);
      const zoom = await page.evaluate(() => window.visualViewport ? visualViewport.scale : 1);
      check(zoom === 1, `${name} page not zoomed after pinch on pad (scale ${zoom})`);
    }
    check(errors.length === 0, `${name} no console errors ${errors.join(" | ")}`);
    await ctx.close();
  }
  await wk.close(); await cr.close();
  log(`\n${fail.length ? "FAILURES: " + fail.length : "ALL PASSED"}`);
  process.exit(fail.length ? 1 : 0);
})();
