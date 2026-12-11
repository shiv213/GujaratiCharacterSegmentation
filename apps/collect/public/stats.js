(() => {
  "use strict";
  const G = window.GUJ, $ = (id) => document.getElementById(id);
  let data = null;
  const level = (n) => (n === 0 ? 0 : n < 10 ? 1 : n < 50 ? 2 : n < 200 ? 3 : 4);
  function draw() {
    if (!data) return;
    $("total").textContent = G.fmtNum(data.total_samples);
    $("writers").textContent = (data.writers === 1 ? G.t("stats.writer1") : G.t("stats.writers", { n: data.writers }));
    const labels = data.labels;
    $("coverage").textContent = G.t("stats.coverage", { a: labels.filter((l) => l.count >= 10).length, b: labels.length });
    $("grid").replaceChildren(...labels.map((l) => {
      const c = document.createElement("span");
      c.className = "cell l" + level(l.count);
      c.textContent = l.display;
      c.title = `${l.label} · ${l.hint} · ${l.count}`;
      return c;
    }));
  }
  async function load() { try { data = await (await fetch("/api/stats")).json(); draw(); } catch {} }
  G.onLang(draw);
  load();
  setInterval(load, 60000);
})();
