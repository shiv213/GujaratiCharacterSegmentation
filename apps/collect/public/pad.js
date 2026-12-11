// Drawing pad shared by /write and /try. Captures raw Pointer Events (+ coalesced events) as
// [x, y, t_ms, pressure] in CSS px of the pad content box; smoothing is for display only.
// Palm rejection: touches ignored once a pen is seen; a second pointer during a stroke is ignored;
// two fingers landing together (pinch) drop the accidental mark; a pen landing during a finger stroke wins.
(() => {
  "use strict";
  function createPad(canvas, opts = {}) {
    const ctx = canvas.getContext("2d");
    const placeholder = opts.placeholder || (() => "");
    let strokes = [], active = null, activeId = null, activeType = null, activeStart = 0;
    let t0 = null, penSeen = false, lastPointerType = "unknown", side = 0, dpr = 1, rafPending = false, rect = null;

    function render() {
      rafPending = false;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, side, side);
      ctx.strokeStyle = "rgba(120,100,70,.10)"; ctx.lineWidth = 1; ctx.setLineDash([6, 6]);
      ctx.beginPath(); ctx.moveTo(side / 2, side * 0.06); ctx.lineTo(side / 2, side * 0.94);
      ctx.moveTo(side * 0.06, side / 2); ctx.lineTo(side * 0.94, side / 2); ctx.stroke(); ctx.setLineDash([]);
      if (!strokes.length) {
        const txt = placeholder();
        if (txt) {
          ctx.fillStyle = "rgba(120,100,70,.38)"; ctx.font = `${Math.round(Math.max(14, side * 0.045))}px "Noto Sans Gujarati", system-ui`;
          ctx.textAlign = "center"; ctx.fillText(txt, side / 2, side * 0.92);
        }
      }
      const w = Math.max(3, side * 0.018);
      ctx.strokeStyle = ctx.fillStyle = "#1d1b4b"; ctx.lineWidth = w; ctx.lineCap = "round"; ctx.lineJoin = "round";
      for (const st of strokes) {
        if (st.length === 1) { ctx.beginPath(); ctx.arc(st[0][0], st[0][1], w / 2, 0, Math.PI * 2); ctx.fill(); continue; }
        ctx.beginPath(); ctx.moveTo(st[0][0], st[0][1]);
        for (let i = 1; i < st.length - 1; i++) {
          const mx = (st[i][0] + st[i + 1][0]) / 2, my = (st[i][1] + st[i + 1][1]) / 2;
          ctx.quadraticCurveTo(st[i][0], st[i][1], mx, my);
        }
        const l = st[st.length - 1]; ctx.lineTo(l[0], l[1]); ctx.stroke();
      }
    }
    const schedule = () => { if (!rafPending) { rafPending = true; requestAnimationFrame(render); } };

    function endActive() {
      if (activeId === null) return;
      try { canvas.releasePointerCapture(activeId); } catch {}
      activeId = null; active = null;
    }
    function discardActive() {
      if (activeId === null) return;
      const i = strokes.indexOf(active);
      if (i >= 0) strokes.splice(i, 1);
      if (!strokes.length) t0 = null;
      endActive(); schedule();
    }
    /** Set the pad's CSS size (incl. 2px border). Existing strokes are rescaled into the new size. */
    function setSize(cssSide) {
      canvas.style.width = canvas.style.height = cssSide + "px";
      const inner = canvas.clientWidth;
      if (side && inner !== side && strokes.length) {
        endActive();
        const k = inner / side;
        for (const st of strokes) for (const p of st) { p[0] = Math.round(p[0] * k * 10) / 10; p[1] = Math.round(p[1] * k * 10) / 10; }
      }
      side = inner;
      dpr = Math.min(3, window.devicePixelRatio || 1);
      canvas.width = Math.round(side * dpr);
      canvas.height = Math.round(side * dpr);
      render();
    }
    function point(e) {
      const x = e.clientX - rect.left - canvas.clientLeft;
      const y = e.clientY - rect.top - canvas.clientTop;
      const t = Math.max(0, e.timeStamp - t0);
      const p = e.pointerType === "mouse" && !e.pressure ? 0.5 : e.pressure;
      return [Math.round(x * 10) / 10, Math.round(y * 10) / 10, Math.round(t), Math.round((p || 0) * 100) / 100];
    }
    canvas.addEventListener("pointerdown", (e) => {
      if (e.pointerType === "pen") penSeen = true;
      if (penSeen && e.pointerType === "touch") return;
      if (e.button > 0) return;
      if (activeId !== null) {
        const young = active && active.length < 4 && e.timeStamp - activeStart < 150;
        if (e.pointerType === "pen" && activeType !== "pen") discardActive();
        else { if (young && e.pointerType === "touch") discardActive(); return; }
      }
      e.preventDefault();
      activeId = e.pointerId; activeType = e.pointerType; activeStart = e.timeStamp;
      lastPointerType = e.pointerType || "unknown";
      try { canvas.setPointerCapture(e.pointerId); } catch {}
      rect = canvas.getBoundingClientRect();
      if (t0 === null) t0 = e.timeStamp;
      active = [point(e)];
      strokes.push(active);
      if (opts.onStart) opts.onStart();
      schedule();
    });
    canvas.addEventListener("pointermove", (e) => {
      if (e.pointerId !== activeId || !active) return;
      e.preventDefault();
      const evs = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
      for (const ce of evs.length ? evs : [e]) {
        const p = point(ce), last = active[active.length - 1];
        if (p[0] !== last[0] || p[1] !== last[1]) active.push(p);
      }
      schedule();
    });
    const up = (e) => {
      if (e.pointerId !== activeId) return;
      activeId = null; active = null; schedule();
      if (opts.onStrokeEnd) opts.onStrokeEnd();
    };
    canvas.addEventListener("pointerup", up);
    canvas.addEventListener("pointercancel", up);
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    canvas.addEventListener("touchstart", (e) => e.preventDefault(), { passive: false });

    return {
      setSize, render, endActive,
      clear() { strokes = []; active = null; activeId = null; t0 = null; render(); },
      undo() { if (activeId === null && strokes.length) { strokes.pop(); if (!strokes.length) t0 = null; schedule(); return true; } return false; },
      get strokes() { return strokes; },
      get side() { return side; },
      get dpr() { return dpr; },
      get pointerType() { return ["touch", "pen", "mouse"].includes(lastPointerType) ? lastPointerType : "unknown"; },
      get drawing() { return activeId !== null; },
      bboxExtent() {
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity, n = 0;
        for (const st of strokes) for (const p of st) { n++; minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]); minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]); }
        return { n, extent: n ? Math.max(maxX - minX, maxY - minY) : 0 };
      },
      debug() {
        const pts = strokes.flat();
        return { strokes: strokes.length, points: pts.length, side, first: pts[0] || null, maxCoord: pts.reduce((m, p) => Math.max(m, p[0], p[1]), 0) };
      },
    };
  }
  window.GUJ_PAD = { createPad };
})();
