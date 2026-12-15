let variants,
  exposed = false,
  rows,
  cursor = null,
  hostFrame = 0;
function restoreMode() {
  const choice = el("variant").value;
  if (!variants || !variants[choice]) return;
  const item = variants[choice];
  engine = item.engine;
  window.ILM = expose(engine, codec, item.checkpoint);
  Object.assign(info, item);
}
function hideProbe() {
  exposed = false;
  rows = null;
  cursor = null;
  if (hostFrame) cancelAnimationFrame(hostFrame);
  hostFrame = 0;
  el("lens").hidden = true;
}
function heat(id, values, high) {
  const c = el(id);
  const n = values.length;
  const h = Math.max(5, Math.min(19, Math.ceil(145 / n)));
  c.height = h * n;
  const ctx = c.getContext("2d");
  for (let j = 0; j < n; j++) {
    const row = values[j];
    for (let k = 0; k < 64; k++) {
      const end = row[k] < 0 ? [188, 71, 27] : [0, 105, 85];
      const scale = Math.min(1, Math.abs(row[k]) / high);
      const rgb = end.map((x) => Math.round(255 + scale * (x - 255)));
      ctx.fillStyle = "rgb(" + rgb.join(",") + ")";
      ctx.fillRect(k * 11, j * h, 10, h - 1);
    }
  }
}
function viewRows() {
  if (!rows || !state) return;
  const p = state.p.cells;
  const start = rows[0].i;
  const end = rows.at(-1).i + 1;
  const track = el("sampleInk");
  const tiles = [];
  for (let i = Math.max(0, start - 7); i < Math.min(p.length, end + 7); i++) {
    const frame = document.createElement("span"),
      within = i >= start && i < end;
    if (within && !exposed) {
      frame.className = "hide";
      frame.textContent = String(i + 1);
    } else {
      if (within) frame.className = "disclose";
      frame.append(PocketInput.canvas(p[i]));
    }
    frame.title = t("原文第 " + (i + 1) + " 格", "Source cell " + (i + 1));
    tiles.push(frame);
  }
  track.replaceChildren(...tiles);
  track.scrollLeft = Math.max(0, (track.scrollWidth - track.clientWidth) / 2);
  el("see").textContent = exposed ? t("重新遮挡", "Cover again") : t("揭开并核对", "Reveal and compare");
  el("see").setAttribute("aria-pressed", String(exposed));
  el("windowLabel").textContent =
    t("遮住第 ", "Cover ") + (start + 1) + (end - start > 1 ? "–" + end : "") + t(" 格", "");
  el("c3").textContent = exposed
    ? t("揭开后的参照", "Change on the visible page")
    : t("两次预测之差", "Difference between forecasts");
  const channels = ["predicted", "erased", exposed ? "revealed" : "difference"];
  // Unit directions keep the comparison invariant to scale. Use a single
  // symmetric color range across all three panels.
  const arrays = channels.map((name) =>
    rows.map((row) => {
      const v = row[name],
        length = Math.hypot(...v);
      return v.map((i) => i / Math.max(1e-6, length));
    }),
  );
  let high = 0.01;
  for (const a of arrays) for (const row of a) for (const z of row) high = Math.max(high, Math.abs(z));
  arrays.forEach((a, k) => heat(["heatA", "heatB", "heatC"][k], a, high));
  el("floor").textContent = "−" + high.toFixed(2);
  el("ceiling").textContent = "+" + high.toFixed(2);
  const similarity = (u, v) =>
    u.reduce((r, x, i) => r + x * v[i], 0) /
    (Math.max(1e-6, Math.hypot(...u)) * Math.max(1e-6, Math.hypot(...v)));
  const score =
    rows.reduce((s, x) => s + (exposed ? x.cosine : similarity(x.predicted, x.erased)), 0) / rows.length;
  el("match").textContent =
    (exposed
      ? t("预测与参照的平均余弦 ", "Forecast vs. visible · mean cosine ")
      : t("两次预测的平均余弦 ", "Two forecasts · mean cosine ")) + score.toFixed(3);
  el("explanation").textContent = t(
    "每行对应一格，64 列表示方向分量。橙色为负，绿色为正，白色接近零。每行单独归一化。余弦越接近 1，两向量越同向。这项分数无法判断答案对错。",
    "Each row represents one cell. The 64 columns show a unit direction from negative (orange) through zero (white) to positive (green). A cosine near 1 means similar directions. It does not measure answer accuracy.",
  );
  el("lens").dataset.mode = el("variant").value;
  el("lens").dataset.visible = String(exposed);
  el("lens").dataset.offset = start;
}
function showProbe() {
  if (!state || !result) return;
  const p = state.p.cells,
    q = state.q.cells;
  const span = Math.min(p.length, Number(el("breadth").value));
  const slider = el("offset");
  slider.max = p.length - span + 1;
  if (cursor === null) cursor = Math.floor((p.length - span) / 2);
  cursor = Math.max(0, Math.min(cursor, p.length - span));
  slider.value = cursor + 1;
  const positions = Array.from({ length: span }, (_, i) => cursor + i);
  el("lens").hidden = false;
  rows = engine.inspect(q, p, positions, exposed);
  viewRows();
}
function refreshProbe() {
  if (hostFrame) cancelAnimationFrame(hostFrame);
  hostFrame = requestAnimationFrame(() => {
    hostFrame = 0;
    try {
      showProbe();
    } catch (e) {
      hideProbe();
      warn(e);
    }
  });
}
el("offset").oninput = () => {
  cursor = Number(el("offset").value) - 1;
  refreshProbe();
};
el("breadth").onchange = refreshProbe;
el("see").onclick = () => {
  exposed = !exposed;
  refreshProbe();
};
el("numbers").onclick = () => {
  if (!rows || !result) return;
  const fields = {
    checkpoint: info.checkpoint,
    queryLength: state.q.cells.length,
    passageLength: state.p.cells.length,
    addressing: "zero-based",
    rows,
  };
  const s = JSON.stringify(fields, (k, x) => (x instanceof Float32Array ? Array.from(x) : x));
  download(new Blob([s + "\n"], { type: "application/json" }), "visual-directions.json");
};
el("variant").onchange = () => {
  if (ready) {
    restoreMode();
    localize();
    read();
  }
};
async function prepare(data) {
  variants = {};
  for (const name of ["effect", "detached"]) {
    const pack = { ...data, ...data.variants[name] };
    const item = await PocketEngine.restore(pack);
    variants[name] = {
      engine: item,
      format: pack.format,
      checkpoint: pack.checkpoint,
      weights: pack.weights + pack.head_bytes,
      data_sha256: pack.checkpoint,
    };
  }
  el("variant").disabled = false;
  if (new URLSearchParams(location.search).get("model") === "detached") el("variant").value = "detached";
  restoreMode();
}
