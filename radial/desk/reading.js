"use strict";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
let english = params.get("lang") === "en";
const t = (zh, en) => (english ? en : zh);
const labels = Array.from(document.querySelectorAll("[data-en]"), (x) => [x, x.textContent, x.dataset.en]);
const placeholders = Array.from(document.querySelectorAll("[data-place]"), (x) => [
  x,
  x.placeholder,
  x.dataset.place,
]);
const set = (id, text) => {
  $(id).textContent = text;
};
const show = (id, ok) => {
  $(id).hidden = !ok;
};
const bytes = (b) => Uint8Array.from(atob(b), (x) => x.charCodeAt(0));
const img = (b) => "data:image/png;base64," + b;
const perc = (p) => (p * 100).toFixed(1) + "%";
const el = (name, content) => {
  const node = document.createElement(name);
  if (content !== undefined) node.textContent = content;
  return node;
};
const glyph = (g) => (g === null ? "□" : g === " " ? "␣" : g === "\n" ? "↵" : g === "\t" ? "⇥" : g);
const read64 = (file) =>
  new Promise((ok, bad) => {
    const f = new FileReader();
    f.onload = () => ok(f.result.split(",")[1]);
    f.onerror = () => bad(f.error);
    f.readAsDataURL(file);
  });
let service,
  info,
  selected = 0,
  source = null,
  response,
  portrait = null,
  busy = false,
  startAt = 0;
let letters, features, locations;
const amount = 60;
function tip(error) {
  show("alert", !!error);
  set("alert", error ? error.message || String(error) : "");
}
function stage(on) {
  busy = on;
  for (const node of document.querySelectorAll(
    "#source button,#source input,#source textarea,#source select,#edit button,#edit input,#again,#locale",
  )) {
    node.disabled = on;
  }
  $("run").disabled = on || !service;
  $("replace").disabled = on || !info || info.capture.cells < 2;
  $("revert").disabled = on || !info?.changed?.length;
  show("progress", on);
  if (on) set("progress", t("正在读取笔画…", "Reading marks…"));
}
function action() {
  const op = $("task").value,
    gen = ["en", "zh", "ask"].includes(op);
  show("query", ["ask", "select"].includes(op));
  show("language", gen);
  show("confidence", $("rule").value === "suggest");
  set("minLabel", $("minimum").value + "%");
  set(
    "action",
    {
      inspect: t("开始阅读", "Read"),
      select: t("选取原文", "Find a passage"),
      ask: t("生成回答", "Answer"),
      en: t("翻译成英文", "Translate to English"),
      zh: t("翻译成中文", "Translate to Chinese"),
    }[op],
  );
}
function locale() {
  document.documentElement.lang = t("zh-Hans", "en");
  document.title = t("EquiSymbol · 字形流", "EquiSymbol · Glyph stream");
  for (const [x, zh, en] of labels) x.textContent = t(zh, en);
  for (const [x, zh, en] of placeholders) x.placeholder = t(zh, en);
  set("locale", t("English", "中文"));
  if (service) {
    set("engine", t("本机就绪", "Local"));
    set("id", "EquiSymbol  ·  " + service.mode + "  /  " + service.code.slice(0, 8));
  }
  action();
  if (info) render();
  if (response) answer(response);
}
$("locale").onclick = () => {
  english = !english;
  locale();
};
function empty() {
  info = null;
  response = null;
  selected = 0;
  startAt = 0;
  letters = null;
  features = null;
  locations = null;
  show("analysis", false);
  show("empty", true);
  show("reply", false);
  $("raw").replaceChildren();
  $("cells").replaceChildren();
  set("summary", "");
  tip("");
}
function unload() {
  if (portrait) URL.revokeObjectURL(portrait);
  portrait = null;
  source = null;
  $("scan").removeAttribute("src");
  show("typed", true);
  show("picked", false);
  show("type", true);
}
$("clear").onclick = () => {
  empty();
  unload();
  $("typed").value = "";
  $("question").value = "";
  $("typed").focus();
};
$("typed").oninput = empty;
$("type").onchange = empty;
$("task").onchange = () => {
  show("reply", false);
  response = null;
  action();
};
$("question").oninput = () => {
  show("reply", false);
  response = null;
  tip("");
};
$("rule").onchange = () => {
  action();
  if (info) run({ inspect: true });
};
$("minimum").oninput = action;
$("minimum").onchange = () => {
  if (info) run({ inspect: true });
};
function fileSource(name, value, picture) {
  empty();
  unload();
  source = value;
  show("typed", false);
  show("picked", true);
  show("type", false);
  set("filename", name);
  show("scan", !!picture);
  if (picture) {
    portrait = URL.createObjectURL(picture);
    $("scan").src = portrait;
  }
}
async function loadFile(f) {
  if (!f || busy) return;
  try {
    if (f.size > 14_000_000) throw Error(t("文件过大，请用较小的图像。", "Choose a smaller file."));
    if (/\.txt$/i.test(f.name)) {
      empty();
      unload();
      $("typed").value = await f.text();
    } else {
      const kind = /\.eqg$/i.test(f.name) ? "eqg" : /\.html?$/i.test(f.name) ? "sheet" : "image";
      fileSource(f.name, { [kind]: await read64(f) }, kind === "image" ? f : null);
    }
    await run({ inspect: true });
  } catch (e) {
    tip(e);
  }
}
$("openFile").onclick = () => $("uploadFile").click();
$("uploadFile").onchange = async (e) => {
  const [f] = e.target.files;
  e.target.value = "";
  await loadFile(f);
};
$("useSample").onclick = async () => {
  try {
    const r = await fetch("/ink");
    if (!r.ok) throw Error(t("样本读取失败。", "Cannot read the sample."));
    await loadFile(new File([await r.blob()], "ink-only.html"));
  } catch (e) {
    tip(e);
  }
};
document.addEventListener("paste", (e) => {
  const f = Array.from(e.clipboardData?.files || []).find((x) => x.type.startsWith("image/"));
  if (f) {
    e.preventDefault();
    loadFile(f);
  }
});
document.addEventListener("dragover", (e) => {
  e.preventDefault();
  $("drop").classList.add("drag");
});
document.addEventListener("dragleave", () => $("drop").classList.remove("drag"));
document.addEventListener("drop", (e) => {
  e.preventDefault();
  $("drop").classList.remove("drag");
  loadFile(e.dataTransfer?.files[0]);
});
function download(to, name, file, b64, mime = "application/octet-stream") {
  if (!b64) return;
  const button = el("button");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#disk");
  svg.append(use);
  button.append(svg, el("span", name));
  button.title = file;
  button.onclick = () => {
    const href = URL.createObjectURL(new Blob([bytes(b64)], { type: mime }));
    const a = el("a");
    a.href = href;
    a.download = file;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(href), 30000);
  };
  $(to).append(button);
}
function tile(p, k, focus = false) {
  const record = p.items[k];
  return img((focus && record.src) || p.tiles[record.tile]);
}
function graph() {
  const canvas = $("vector"),
    g = canvas.getContext("2d");
  const offset = selected * 384;
  const slice = features.subarray(offset, offset + 384);
  const max = Math.max(...slice.map(Math.abs), 0.0000001);
  g.clearRect(0, 0, 384, 108);
  g.fillStyle = "#afbcac";
  g.fillRect(0, 54, 384, 1);
  for (let i = 0; i < 384; i++) {
    const h = -Math.round((50 * slice[i]) / max);
    g.fillStyle = i < 128 ? "#9f492d" : "#185b45";
    g.fillRect(i, 54, 1, h);
  }
}
function focusCell(k) {
  selected = k;
  const rec = info.capture.items[k];
  $("focus").src = tile(info.capture, k, true);
  const address = locations.slice(4 * k, 4 * k + 4);
  const read = info.assigned[k];
  const fromSource =
    read !== null &&
    read === info.exact[k] &&
    info.policy !== "optical" &&
    (!info.changed.includes(k) || info.policy === "exact");
  set(
    "match",
    (fromSource ? t("原字 ", "Letter ") + glyph(read) + " · " : "") +
      t("视觉候选 ", "Vision ") +
      glyph(letters[k]) +
      "  " +
      perc(info.probability[k]),
  );
  set("coords", Array.from(address).join("  /  "));
  let note = t("位置 ", "Position ") + (k + 1) + "  ·  " + (rec.size || [32, 32]).join(" × ") + " px";
  if (info.changed.includes(k)) note += "  ·  " + t("向量已改", "Edited values");
  set("position", note);
  $("from").value = String(k === 0 ? Math.min(2, letters.length) : k);
  for (const c of $("cells").children) c.setAttribute("aria-pressed", String(Number(c.dataset.pos) === k));
  graph();
}
function grid() {
  const box = $("cells");
  box.replaceChildren();
  const count = info.capture.cells,
    stop = Math.min(count, startAt + amount);
  const changed = new Set(info.changed);
  const selection = response?.data;
  for (let i = startAt; i < stop; i++) {
    const c = el("button");
    c.type = "button";
    c.className = "cell";
    c.dataset.pos = i;
    const read = info.assigned[i];
    if (read === null) c.classList.add("bare");
    else if (
      info.policy === "optical" ||
      read !== info.exact[i] ||
      (changed.has(i) && info.policy !== "exact")
    )
      c.classList.add("guess");
    if (selection?.route === "select" && i >= selection.left && i < selection.right)
      c.classList.add("highlight");
    const pic = el("img");
    pic.alt = "";
    pic.src = tile(info.capture, i);
    c.append(pic, el("span", glyph(read)));
    c.setAttribute("aria-label", String(i + 1) + " " + glyph(read));
    c.title = i + 1 + "  ·  " + glyph(letters[i]) + " " + perc(info.probability[i]);
    c.onclick = () => focusCell(i);
    box.append(c);
  }
  show("pager", count > amount);
  set("range", startAt + 1 + "–" + stop + " / " + count);
  $("previous").disabled = !startAt;
  $("next").disabled = stop >= count;
  focusCell(selected);
}
$("previous").onclick = () => {
  selected = startAt = Math.max(0, startAt - amount);
  grid();
};
$("next").onclick = () => {
  startAt += amount;
  selected = startAt;
  grid();
};
function render() {
  show("analysis", true);
  show("empty", false);
  letters = Array.from(info.candidate);
  locations = bytes(info.code);
  const data = bytes(info.observation);
  const records = new DataView(data.buffer, 76, info.capture.cells * 384 * 4);
  features = Float32Array.from({ length: info.capture.cells * 384 }, (_, i) =>
    records.getFloat32(i * 4, true),
  );
  if (letters.length !== info.capture.cells || locations.length !== 4 * letters.length)
    throw Error(t("字形与读法数量不同。", "Unaligned readings."));
  if (selected >= letters.length) selected = startAt = 0;
  set(
    "summary",
    letters.length +
      t(" 个位置", " positions") +
      "  ·  " +
      info.assigned.filter((x) => x === null).length +
      t(" 个纯图", " open"),
  );
  $("from").max = String(letters.length);
  set(
    "edited",
    info.changed.length
      ? t("已修改位置 ", "Changed positions ") + info.changed.map((x) => x + 1).join(", ")
      : "",
  );
  set("spelling", info.assigned.map((x) => (x === null ? "□" : x)).join(""));
  grid();
  $("downloads").replaceChildren();
  download("downloads", t("原字形", "Glyphs"), "source.eqg", info.capture.eqg);
  download("downloads", t("纯图网页", "Ink sheet"), "source.html", info.capture.html, "text/html");
  download("downloads", t("视觉向量", "Observations"), "source.eqr", info.observation);
}
$("openMatrix").onclick = () => $("matrixFile").click();
$("matrixFile").onchange = async (e) => {
  const [file] = e.target.files;
  e.target.value = "";
  if (!file || !info) return;
  try {
    if (file.size > 6500000) throw Error(t("向量文件过大。", "The matrix is too large."));
    await run({ inspect: true, override: await read64(file) });
  } catch (e) {
    tip(e);
  }
};
$("replace").onclick = () => {
  const n = Number($("from").value) - 1;
  if (!Number.isInteger(n) || n < 0 || n >= info.capture.cells || n === selected) {
    tip(t("请指定另一个位置。", "Choose another position."));
    return;
  }
  run({ inspect: true, substitute: { at: selected, from: n } });
};
$("revert").onclick = () => run({ inspect: true, reset: true });
function answer(r) {
  const a = r.data,
    p = a.answer;
  show("reply", true);
  show("answer", true);
  set("time", r.total.toFixed(2) + " s");
  if (a.route === "select") {
    set("legend", t("实际选中的原图", "Selected original marks"));
    startAt = amount * Math.floor(a.left / amount);
    selected = a.left;
    grid();
    set(
      "answerLog",
      t("位置 ", "Positions ") + (a.left + 1) + "–" + a.right + "  ·  " + perc(a.probability),
    );
  } else {
    set("legend", t("编码前的输出 · 保留字节片段", "Before coding · byte fragments retained"));
    const names = {
      native: "EquiSymbol",
      illustrated: t("EquiSymbol 图文", "EquiSymbol illustrated"),
      partner: "EquiSymbol + Qwen",
    };
    set(
      "answerLog",
      names[a.route] +
        "  ·  " +
        a.feedback.length +
        t(" 步", " steps") +
        "  ·  " +
        a.stop +
        (a.dropped ? t("  ·  截去开头 ", "  ·  Left-trimmed ") + a.dropped : ""),
    );
  }
  const returned = $("returned");
  returned.replaceChildren();
  for (let i = 0; i < p.cells; i++) {
    const preview = el("img");
    preview.src = tile(p, i, true);
    preview.alt = "";
    returned.append(preview);
  }
  set(
    "answerText",
    a.spelling
      ? Array.from(a.spelling)
          .map((x) => (x === "\ufffc" ? "□" : x))
          .join("")
      : t("无文字读法", "No textual reading"),
  );
  $("files").replaceChildren();
  download("files", t("回答字形", "Answer"), "answer.eqg", p.eqg);
  download("files", t("回答纯图", "Answer sheet"), "answer.html", p.html, "text/html");
  if (a.before) {
    download("files", t("解码前字形", "Before coding"), "raw.eqg", a.before.eqg);
    download("files", t("解码前纯图", "Raw sheet"), "raw.html", a.before.html, "text/html");
  }
  show("again", p.cells > 0);
}
$("again").onclick = () => {
  if (response) {
    fileSource("answer.eqg", { eqg: response.data.answer.eqg });
    $("task").value = "inspect";
    action();
    run({ inspect: true });
  }
};
async function run(opts = {}) {
  if (busy || !service) return;
  tip("");
  const input = source || { [$("type").value]: $("typed").value };
  const task = opts.inspect ? "inspect" : $("task").value;
  if (!source && !$("typed").value) {
    tip(t("请先输入文字或图片。", "Supply text or a picture."));
    return;
  }
  if (task === "select" && !$("question").value.trim()) {
    tip(t("输入一个关于原文的问题。", "Ask a question about the source."));
    return;
  }
  const body = {
    op: "reading-layer",
    task,
    input,
    read: $("rule").value,
    threshold: Number($("minimum").value) / 100,
    question: ["ask", "select"].includes(task) ? $("question").value : "",
    policy: $("ruleout").value,
    partner: $("writer").value === "partner",
  };
  if (opts.override) body.observation = opts.override;
  else if (info?.changed.length && !opts.reset) body.observation = info.observation;
  if (opts.substitute) body.substitute = opts.substitute;
  response = null;
  show("reply", false);
  show("answer", false);
  if (!info) show("empty", false);
  $("raw").replaceChildren();
  set("time", "");
  set("legend", "");
  stage(true);
  let got = false;
  function handle(x) {
    if (x.event === "error") throw new Error(x.error);
    if (x.event === "glyphs") {
      got = true;
      info = x.details;
      render();
      set("progress", task === "inspect" ? "" : t("正在生成…", "Generating…"));
    }
    if (x.event === "strokes") {
      show("reply", true);
      set("legend", t("收到字形，正在解码…", "Receiving visual marks…"));
      for (const b of x.tiles) {
        const field = el("img");
        field.src = img(b);
        field.alt = "";
        $("raw").append(field);
      }
    }
    if (x.event === "answer") {
      response = x;
      answer(x);
    }
  }
  try {
    const r = await fetch("/api/glyph", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!r.ok) throw Error((await r.json()).error || "HTTP " + r.status);
    const pipe = r.body.getReader(),
      decoder = new TextDecoder();
    let pending = "";
    while (true) {
      const { done, value } = await pipe.read();
      pending += decoder.decode(value, { stream: !done });
      const lines = pending.split("\n");
      pending = lines.pop();
      for (const line of lines) if (line.trim()) handle(JSON.parse(line));
      if (done) {
        if (pending.trim()) handle(JSON.parse(pending));
        break;
      }
    }
    if (!got || (task !== "inspect" && !response))
      throw Error(t("没有收到完整的结果。", "The stream ended early."));
  } catch (e) {
    tip(e);
    if (!info) show("empty", true);
  } finally {
    stage(false);
  }
}
$("run").onclick = () => run();
$("typed").onkeydown = $("question").onkeydown = (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    run();
  }
};
async function connect() {
  locale();
  try {
    const r = await fetch("/api/model");
    const d = await r.json();
    const ex = d.desk.extensions;
    service = ex.reading_layer;
    if (!service) throw Error(t("本机还没有装入字形阅读层。", "This server has no reading layer loaded."));
    $("status").classList.add("ok");
    show("books", !!ex.page_glyphs);
    show("assisted", !!ex.glyph_chat);
    locale();
    stage(false);
    if (params.get("example") === "ink") $("useSample").click();
  } catch (e) {
    tip(e);
    set("engine", t("未连接", "Offline"));
  }
}
connect();
