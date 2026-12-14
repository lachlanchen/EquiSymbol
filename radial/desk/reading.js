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
  $(id).toggleAttribute("hidden", !ok);
};
const bytes = (b) => Uint8Array.from(atob(b), (x) => x.charCodeAt(0));
const img = (b) => "data:image/png;base64," + b;
const perc = (p) => (p == null ? "" : (p * 100).toFixed(1) + "%");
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
let pointers = {};
let pictured = null;
const allowPicture = () => $("task").value === "select" && Object.hasOwn(pointers, $("pointer").value);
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
const pageReaders = ["lines", "camera", "cuts", "scalar", "illustrated"];
const isLineRule = () => pageReaders.includes($("rule").value);
const tensorKind = (policy) =>
  ["scalar", "illustrated"].includes(policy) ? policy : pageReaders.includes(policy) ? "scan" : "cells";
function desiredSensor() {
  const requested = params.get("sensor");
  if (requested === "cuts" && service?.mode === "cuts") return "cuts";
  if (["scalar", "illustrated"].includes(requested) && service?.open_print?.[requested]) return requested;
  return "lines";
}
const shortAnswer = (op) => op === "answer-en" || op === "answer-zh";
let lastPageRule = params.get("view") === "page" ? "lines" : null;
function pageControls(image) {
  show("lineReading", image);
  show("lineScalar", image && service?.open_print?.scalar);
  show("lineIllustrated", image && service?.open_print?.illustrated);
  show("lineOriginal", image);
  show("lineCrops", image && service?.mode === "cuts");
  if (!image && isLineRule()) $("rule").value = "suggest";
  if (image && lastPageRule) $("rule").value = lastPageRule;
  action();
}
function action() {
  const op = $("task").value,
    gen = ["en", "zh", "ask"].includes(op) || shortAnswer(op);
  show("query", ["ask", "select"].includes(op) || shortAnswer(op));
  const extract = op === "select" && Object.keys(pointers).length > 0;
  show("pointOptions", extract);
  const canAsk = allowPicture();
  show("questionTools", canAsk);
  show("questionPicked", canAsk && !!pictured);
  show("question", !canAsk || !pictured);
  const picked = $("pointer").value;
  show("attentionCheck", extract && ["native", "partner"].includes(picked));
  show("pointNote", extract && ["native", "partner", "image"].includes(picked));
  show("glyphNote", extract && picked === "glyphs");
  show("completeNote", extract && picked === "complete");
  show("strokeCheck", extract && !!pointers[picked]?.stroke_vote);
  set(
    "readingRule",
    extract && picked !== "joint"
      ? t("页面分行与读法预览", "Layout and reading preview")
      : t("送给模型的读法", "Readings sent to the model"),
  );
  show("lineConfidence", isLineRule());
  show("lineNote", isLineRule());
  set("lineValue", $("lineMinimum").value + "%");
  show("language", gen);
  const paired = $("writer").value === "language";
  const photo = !!source?.image;
  if (!photo) $("inputView").value = "reading";
  show("include", photo);
  show("originalOnly", photo);
  show("languageView", paired);
  show("ruleout", !paired);
  show("ruleTag", !paired);
  if (paired)
    set(
      "viewNote",
      $("inputView").value === "photo"
        ? t(
            "只使用照片和提问。调整字形读法不会影响这次回答。",
            "Only the photo and question enter the model. Reading edits have no effect here.",
          )
        : t(
            "未编码的字形以原顺序作为图像输入。回答先绘出字形，再读回为文字。",
            "Unencoded shapes enter as pictures in reading order. The reply appears as marks before conversion to text.",
          ),
    );
  show("confidence", $("rule").value === "suggest");
  set("minLabel", $("minimum").value + "%");
  set(
    "action",
    {
      inspect: t("开始阅读", "Read"),
      select: t("选取原文", "Find a passage"),
      ask: t("生成回答", "Answer"),
      "answer-zh": t("阅读后简答", "Answer briefly"),
      "answer-en": t("阅读后简答", "Answer briefly"),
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
  pageControls(false);
  show("paintPaper", true);
  show("backPaper", false);
  show("savePaper", false);
  $("savePaper").removeAttribute("href");
  $("scan").removeAttribute("src");
  show("photoTip", false);
  show("boxLayer", false);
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
$("pointer").onchange =
  $("compareFocus").onchange =
  $("strokeVote").onchange =
    () => {
      response = null;
      show("reply", false);
      show("answer", false);
      action();
    };
$("task").onchange = () => {
  show("reply", false);
  response = null;
  action();
};
$("inputView").onchange =
  $("writer").onchange =
  $("ruleout").onchange =
    () => {
      response = null;
      show("reply", false);
      action();
    };
$("question").oninput = () => {
  show("reply", false);
  response = null;
  tip("");
};
$("rule").onchange = () => {
  if (source?.image) lastPageRule = isLineRule() ? $("rule").value : null;
  action();
  if (info && tensorKind(info.policy) !== tensorKind($("rule").value)) {
    empty();
    run({ inspect: true });
  } else if (info) run({ inspect: true });
};
$("lineMinimum").oninput = action;
$("lineMinimum").onchange = () => {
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
  pageControls(!!value.image);
  show("paintPaper", false);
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
// A local typesetter. Only the raster goes to the reader.
async function paint(text) {
  if (busy) return;
  if (!text.trim() || Array.from(text).length > 4000) {
    tip(t("请输入 1 到 4,000 个字形。", "Enter between 1 and 4,000 characters."));
    return;
  }
  stage(true);
  try {
    const page = document.createElement("canvas");
    const ctx = page.getContext("2d");
    const font = '32px "DejaVu Sans", "Noto Sans CJK SC", sans-serif';
    await document.fonts.ready;
    ctx.font = font;
    const rows = [];
    let y = 62;
    const wrap = (line) => {
      rows.push({ line, y });
      y += 49;
    };
    for (const paragraph of text.replaceAll("\r\n", "\n").split("\n")) {
      let line = "";
      // Wrap Latin words together and allow line breaks between East Asian characters.
      const parts = paragraph.match(/[!-~]+|[^!-~]/gu) ?? [];
      for (let part of parts) {
        if (line && ctx.measureText(line + part).width > 990) {
          wrap(line.trimEnd());
          line = "";
          if (!part.trim()) continue;
        }
        if (ctx.measureText(part).width <= 990) {
          line += part;
          continue;
        }
        for (const ch of part) {
          if (ctx.measureText(line + ch).width > 990) {
            wrap(line);
            line = "";
          }
          line += ch;
        }
      }
      if (line) wrap(line.trimEnd());
      y += 21;
    }
    if (y > 7500) throw Error(t("请把过长的页面分开。", "Split this page into smaller sections."));
    page.width = 1070;
    page.height = Math.ceil(y);
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, page.width, page.height);
    ctx.fillStyle = "#151515";
    ctx.font = font;
    for (const row of rows) ctx.fillText(row.line, 40, row.y);
    const picture = await new Promise((ok) => page.toBlob(ok, "image/png"));
    if (!picture) throw Error(t("无法生成页面。", "Could not render this page."));
    lastPageRule = desiredSensor();
    $("lineMinimum").value = lastPageRule === "illustrated" && service?.open_print?.union ? "90" : "0";
    fileSource("page.png", { image: await read64(picture) }, picture);
    $("savePaper").href = portrait;
    show("savePaper", true);
    show("backPaper", true);
  } catch (e) {
    stage(false);
    tip(e);
    return;
  }
  stage(false);
  await run({ inspect: true });
}
$("paintPaper").onclick = () => paint($("typed").value);
$("backPaper").onclick = () => {
  empty();
  unload();
  $("typed").focus();
};
$("paperSample").onclick = async () => {
  // Preserve any existing work in this tab.
  if (source || $("typed").value) {
    window.open("/read?example=paper" + (english ? "&lang=en" : ""), "_blank", "noopener");
    return;
  }
  $("typed").value =
    "The camera keeps a picture of each letter. A second model decides where a sentence continues across a line break.\n一页书里，有些字没有编码。我们仍然能保留它们的图像，再把原字形放进回答里。";
  await paint($("typed").value);
};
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
$("loadQuestion").onclick = () => $("questionFile").click();
$("questionFile").onchange = async (e) => {
  const [file] = e.target.files;
  e.target.value = "";
  if (!file || busy) return;
  stage(true);
  try {
    if (file.size > 14000000) throw Error(t("图片太大，请用较小的文件。", "Choose a smaller picture."));
    const key = /\.eqg$/i.test(file.name) ? "eqg" : /\.html?$/i.test(file.name) ? "sheet" : "image";
    pictured = { [key]: await read64(file) };
    set("questionName", file.name);
    tip("");
    $("pointer").onchange();
  } catch (e) {
    tip(e);
  } finally {
    stage(false);
  }
};
$("clearQuestion").onclick = () => {
  pictured = null;
  set("questionName", "");
  $("pointer").onchange();
  $("question").focus();
};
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
function locatePhoto() {
  show("boxLayer", !!info.plane);
  show("photoTip", !!info.plane);
  if (!info.plane) {
    if (portrait) $("scan").src = portrait;
    return;
  }
  const [w, h] = info.plane.size;
  $("scan").src = img(info.plane.preview);
  $("boxLayer").setAttribute("viewBox", "0 0 " + w + " " + h);
}
$("boxLayer").onclick = (e) => {
  if (!info?.plane || busy) return;
  const bounds = $("boxLayer").getBoundingClientRect();
  const [w, h] = info.plane.size;
  const x = ((e.clientX - bounds.left) * w) / bounds.width;
  const y = ((e.clientY - bounds.top) * h) / bounds.height;
  let index = -1,
    best = Infinity;
  info.capture.items.forEach((item, i) => {
    if (!item.box) return;
    const [l, t, r, b] = item.box;
    const dx = Math.max(l - x, x - r, 0),
      dy = Math.max(t - y, y - b, 0);
    const score = dx * dx + dy * dy;
    if (score < best) {
      index = i;
      best = score;
    }
  });
  if (index < 0) return;
  selected = index;
  startAt = amount * Math.floor(index / amount);
  grid();
};
function focusCell(k) {
  selected = k;
  const rec = info.capture.items[k];
  $("focus").src = tile(info.capture, k, true);
  if (info.plane) {
    const [l, t, r, b] = rec.box ?? [0, 0, 0, 0];
    for (const [name, num] of Object.entries({ x: l, y: t, width: r - l, height: b - t }))
      $("boxMark").setAttribute(name, num);
  }
  const width = info.digits || 4;
  const address = locations.slice(width * k, width * (k + 1));
  const read = info.assigned[k];
  const fromSource =
    read !== null &&
    read === info.exact[k] &&
    info.policy !== "optical" &&
    !info.layout &&
    (!info.changed.includes(k) || info.policy === "exact");
  set(
    "match",
    (fromSource ? t("原字 ", "Letter ") + glyph(read) + " · " : "") +
      t("视觉候选 ", "Vision ") +
      glyph(letters[k]) +
      "  " +
      perc(info.probability[k]),
  );
  set("coords", info.probability[k] === null ? "—" : Array.from(address).join("  /  "));
  let note = t("位置 ", "Position ") + (k + 1) + "  ·  " + (rec.size || [32, 32]).join(" × ") + " px";
  if (info.changed.includes(k)) note += "  ·  " + t("向量已改", "Edited values");
  if (info.layout) {
    const j = info.layout.positions.indexOf(k);
    note += j < 0 ? t("  ·  接行处", "  ·  Joined lines") : t("  ·  读法位置 ", "  ·  Reading ") + (j + 1);
    if (rec.box) note += "  ·  " + rec.box.join(" ");
    const signal = info.layout.signals.find((b) => b.at === k);
    if (signal && info.layout.method === "learned") {
      set(
        "match",
        [t("换段", "Paragraph"), t("空格", "Space"), t("连写", "Continue")][signal.choice] +
          "  " +
          perc(signal.distribution[signal.choice]),
      );
    } else if (info.probability[k] === null) {
      set("match", t("原图 · 未指定编码", "Original image · no assigned character"));
    } else if (!info.changed.includes(k) && info.reader !== "scalar") {
      set(
        "match",
        (rec.score == null ? t("图像 ", "Image ") : t("行内候选 ", "Line ")) +
          glyph(rec.suggested ?? null) +
          (rec.score == null ? "" : "  " + perc(rec.score)) +
          t("  ·  单字 ", "  ·  Tile ") +
          glyph(letters[k]),
      );
    }
    $("spelling").querySelector(".pinned")?.classList.remove("pinned");
    $("spelling")
      .querySelector('[data-cell="' + k + '"]')
      ?.classList.add("pinned");
  }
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
    const skipped = info.layout?.omitted.includes(i);
    if (skipped) c.classList.add("omitted");
    if (
      selection?.route === "select" &&
      (selection.original_positions
        ? selection.original_positions.includes(i)
        : i >= selection.left && i < selection.right)
    )
      c.classList.add("highlight");
    const pic = el("img");
    pic.alt = "";
    pic.src = tile(info.capture, i);
    c.append(pic, el("span", skipped ? "⤷" : glyph(read)));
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
function showReading() {
  const reading = info.layout;
  show("flowSummary", !!reading);
  if (!reading) {
    if (!info.assigned.includes(null)) {
      set("spelling", info.assigned.join(""));
      return;
    }
  }
  const breaks = new Set((reading?.signals || []).map((s) => s.at));
  const output = document.createDocumentFragment();
  const order = reading?.positions ?? Array.from(info.assigned.keys());
  for (const [k, i] of order.entries()) {
    const letter = reading ? reading.characters[k] : info.assigned[k];
    const unit = el("span", letter ?? "");
    unit.dataset.cell = i;
    if (breaks.has(i)) unit.dataset.break = "";
    if (letter === null) {
      const image = el("img");
      image.alt = t("未编码原图", "Original mark");
      image.src = tile(info.capture, i);
      unit.className = "unknown";
      unit.append(image);
    }
    unit.title = t("原位置 ", "Original position ") + (i + 1);
    output.append(unit);
  }
  $("spelling").replaceChildren(output);
  if (!reading) return;
  const counts = [0, 0, 0];
  for (const b of reading.signals) counts[reading.method === "learned" ? b.choice : 0]++;
  set(
    "flowSummary",
    counts[0] +
      t(" 处换行", " breaks") +
      " · " +
      counts[1] +
      t(" 处空格", " spaces") +
      " · " +
      counts[2] +
      t(" 处连写", " joins") +
      t("。点选文字可看原图。", " · Select a letter to inspect the scan."),
  );
}
$("spelling").onclick = (e) => {
  const node = e.target.closest("[data-cell]");
  if (!node || busy || !info) return;
  selected = Number(node.dataset.cell);
  startAt = amount * Math.floor(selected / amount);
  grid();
};
function render() {
  show("analysis", true);
  show("empty", false);
  set("id", "EquiSymbol  ·  " + info.reader + "  /  " + info.fit.slice(0, 8));
  letters = Array.from(info.candidate);
  locations = bytes(info.code);
  const data = bytes(info.observation);
  const records = new DataView(data.buffer, 76, info.capture.cells * 384 * 4);
  features = Float32Array.from({ length: info.capture.cells * 384 }, (_, i) =>
    records.getFloat32(i * 4, true),
  );
  if (letters.length !== info.capture.cells || locations.length !== (info.digits || 4) * letters.length)
    throw Error(t("字形与读法数量不同。", "Unaligned readings."));
  if (selected >= letters.length) selected = startAt = 0;
  set(
    "summary",
    letters.length +
      t(" 个位置", " positions") +
      "  ·  " +
      (info.layout?.image_only?.length ?? info.assigned.filter((x) => x === null).length) +
      t(" 个纯图", " open"),
  );
  $("from").max = String(letters.length);
  set(
    "edited",
    info.changed.length
      ? t("已修改位置 ", "Changed positions ") + info.changed.map((x) => x + 1).join(", ")
      : "",
  );
  showReading();
  locatePhoto();
  grid();
  $("downloads").replaceChildren();
  download("downloads", t("原字形", "Glyphs"), "source.eqg", info.capture.eqg);
  download("downloads", t("纯图网页", "Ink sheet"), "source.html", info.capture.html, "text/html");
  download("downloads", t("视觉向量", "Observations"), "source.eqr", info.observation);
  if (info.raw) {
    download("downloads", t("全部切片", "All camera cuts"), "camera.eqg", info.raw.eqg);
    download("downloads", t("切片网页", "Camera sheet"), "camera.html", info.raw.html, "text/html");
  }
  if (info.layout) {
    const { eqg, ...index } = info.layout;
    download("downloads", t("读法字形", "Reading"), "reading.eqg", eqg);
    index.rectangles = info.capture.items.map((c) => c.box);
    index.threshold = info.threshold;
    if (info.digits) index.radix = service.open_print.radix;
    if (info.plane.space) index.coordinate_space = info.plane.space;
    index.changed = info.changed;
    index.observations = info.matrix;
    index.plane = { size: info.plane.size, turns: info.plane.turns, deskew: info.plane.deskew };
    const data = new TextEncoder().encode(JSON.stringify(index));
    let binary = "";
    for (const n of data) binary += String.fromCharCode(n);
    download("downloads", t("位置表", "Positions"), "reading.json", btoa(binary), "application/json");
  }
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
function showVotes(trace) {
  const box = $("strokeRows");
  show("strokeResults", !!trace);
  box.replaceChildren();
  if (!trace) return;
  set(
    "strokeSummary",
    t(
      "笔画模型复核 " + trace.votes + " 处，改变 " + trace.changes + " 处读法",
      "Stroke model · " + trace.votes + " votes, " + trace.changes + " changes",
    ),
  );
  const rows = document.createDocumentFragment();
  for (const record of trace.readings) {
    const q = record.section === "question";
    const k = (q ? record.position : record.original) + 1;
    const line = el("p");
    const changed = record.changed ? glyph(record.earlier) + " → " : "";
    line.append(
      el("span", (q ? t("问题 ", "Question ") : t("原页 ", "Page ")) + k + " · "),
      el("strong", changed + glyph(record.reading)),
      el("span", " · " + perc(record.score)),
    );
    rows.append(line);
  }
  box.append(rows);
}
function answer(r) {
  const a = r.data,
    p = a.answer;
  show("reply", true);
  show("answer", true);
  set("time", r.total.toFixed(2) + " s");
  showVotes(a.selection?.stroke_vote);
  if (a.route === "select") {
    set("legend", t("实际选中的原图", "Selected original marks"));
    const name = {
      image: t("视觉层", "Visual reader"),
      glyphs: t("字形直读", "Glyphs only"),
      complete: t("整段核对", "Complete reading"),
      native: "EquiSymbol",
      partner: t("EquiSymbol + 千问注意力", "EquiSymbol + Qwen attention"),
    }[a.reader];
    const cmp = a.comparison;
    const path = cmp
      ? cmp.same
        ? t(" · 移除语言注意力后位置相同", " · Same span without language attention")
        : t(" · 移除语言注意力后选择 ", " · Without language attention, positions ") +
          (cmp.positions[0] + 1) +
          "–" +
          (cmp.positions.at(-1) + 1)
      : "";
    selected = a.original_positions?.[0] ?? a.left;
    startAt = amount * Math.floor(selected / amount);
    grid();
    set(
      "answerLog",
      (name ? name + " · " : "") +
        t("原位置 ", "Original positions ") +
        (selected + 1) +
        "–" +
        (a.original_positions ? a.original_positions.at(-1) + 1 : a.right) +
        "  ·  " +
        (a.selection?.complete
          ? a.selection.complete.probability_bounds.map(perc).join("–") +
            t(" 选段概率范围", " span probability range")
          : perc(a.probability) + (a.reader ? t(" 选段概率", " span probability") : "")) +
        path,
    );
  } else {
    set("legend", t("编码前的输出 · 保留字节片段", "Before coding · byte fragments retained"));
    const names = {
      native: "EquiSymbol",
      illustrated: t("EquiSymbol 图文", "EquiSymbol illustrated"),
      partner: t("EquiSymbol + Qwen · 图文", "EquiSymbol + Qwen · illustrated"),
      "language-reading": t("字形读法 + Qwen", "Glyph reading + Qwen"),
      "language-combined": t("字形和原照 + Qwen", "Glyphs and photo + Qwen"),
      "language-photo": t("原照 + Qwen", "Photo + Qwen"),
    };
    set(
      "answerLog",
      names[a.route] +
        "  ·  " +
        a.feedback.length +
        t(" 步", " steps") +
        "  ·  " +
        a.stop +
        (a.input_view?.unknown?.length
          ? t(" · 保留图像 ", " · Marks kept as images ") + a.input_view.unknown.length
          : "") +
        (a.dropped ? t("  ·  截去开头 ", "  ·  Left-trimmed ") + a.dropped : ""),
    );
  }
  show("estimate", !!a.selection && a.reader !== "glyphs");
  const returned = $("returned");
  returned.replaceChildren();
  for (let i = 0; i < p.cells; i++) {
    const preview = el("img");
    preview.src = tile(p, i, true);
    preview.alt = "";
    returned.append(preview);
  }
  if (!a.spelling) {
    set(
      "answerText",
      a.reader === "glyphs"
        ? t("原图回答 · 未推测读法", "Original marks · no reading assigned")
        : t("无文字读法", "No textual reading"),
    );
  } else {
    const characters = Array.from(a.spelling);
    const text = $("answerText");
    text.replaceChildren();
    for (const [i, c] of characters.entries()) {
      // Only an aligned missing spelling can be replaced by its original image.
      if (c === "\ufffc" && characters.length === p.cells && p.items[i].text === null) {
        const g = el("img");
        g.src = tile(p, i, true);
        g.alt = t("未编码原图", "Original mark");
        text.append(g);
      } else text.append(c);
    }
  }
  $("files").replaceChildren();
  download("files", t("回答字形", "Answer"), "answer.eqg", p.eqg);
  download("files", t("回答纯图", "Answer sheet"), "answer.html", p.html, "text/html");
  show("checkedQuestion", !!a.pictured_question);
  $("seenQuestion").replaceChildren();
  if (a.pictured_question) {
    const q = a.pictured_question.marks;
    for (let i = 0; i < q.cells; i++) {
      const letter = el("img");
      letter.alt = "";
      letter.src = tile(q, i, true);
      $("seenQuestion").append(letter);
    }
    set(
      "questionReading",
      a.reader === "glyphs"
        ? t("问题原图", "Original question")
        : t("推测读法　", "Estimated reading · ") + a.estimated_question,
    );
    download("files", t("问题原字形", "Question marks"), "question.eqg", q.eqg);
  }
  if (a.edges) {
    download("files", t("选区编码", "Span code"), "answer.edge", a.edges);
    const bytes = new TextEncoder().encode(JSON.stringify(a.selection));
    let binary = "";
    for (const byte of bytes) binary += String.fromCharCode(byte);
    download("files", t("选区位置表", "Span record"), "answer.json", btoa(binary), "application/json");
  }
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
  if (
    (task === "select" || shortAnswer(task)) &&
    !(allowPicture() && pictured) &&
    !$("question").value.trim()
  ) {
    tip(t("输入一个关于原文的问题。", "Ask a question about the source."));
    return;
  }
  const body = {
    op: "reading-layer",
    task,
    input,
    read: $("rule").value,
    threshold: Number($(isLineRule() ? "lineMinimum" : "minimum").value) / 100,
    question: ["ask", "select"].includes(task) || shortAnswer(task) ? $("question").value : "",
    policy: $("writer").value === "language" ? "path" : $("ruleout").value,
    ...($("writer").value === "language" ? { language_input: $("inputView").value } : {}),
    partner: $("writer").value === "partner",
  };
  if (task === "select" && $("pointer").value !== "joint") {
    body.reader = $("pointer").value;
    if (pointers[body.reader]?.stroke_vote && $("strokeVote").checked) body.stroke_vote = true;
    if (allowPicture() && pictured) {
      body.question_input = pictured;
      body.question = "";
    }
    body.compare_attention = ["native", "partner"].includes(body.reader) && $("compareFocus").checked;
  }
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
// Only the inputs are provided here. Every submission invokes the selected model.
const problems = {
  solar: [
    "A solar eclipse occurs when the Moon passes between the Earth and the Sun.",
    "What passes between Earth and the Sun?",
  ],
  river: ["长江发源于青藏高原，流入东海。", "长江流入哪里？"],
};
function questionExample(name) {
  const key = $("pointer").value;
  if (source || $("typed").value || $("question").value || pictured) {
    const target = new URL(location.href);
    target.searchParams.set("example", name);
    target.searchParams.set("pointer", key);
    target.searchParams.set("lang", english ? "en" : "zh");
    window.open(target.href, "_blank", "noopener");
    return;
  }
  $("task").value = "select";
  if (!Object.hasOwn(pointers, params.get("pointer")) && pointers.glyphs) $("pointer").value = "glyphs";
  [$("typed").value, $("question").value] = problems[name];
  $("type").value = "text";
  action();
}
for (const name of Object.keys(problems)) $(name).onclick = () => questionExample(name);
async function connect() {
  locale();
  try {
    const r = await fetch("/api/model");
    const d = await r.json();
    const ex = d.desk.extensions;
    service = ex.reading_layer;
    pointers = ex.quote || {};
    for (const key of ["native", "partner", "image", "glyphs", "complete"])
      show("point" + key[0].toUpperCase() + key.slice(1), !!pointers[key]);
    const chosen = params.get("pointer");
    if (Object.hasOwn(pointers, chosen)) {
      $("pointer").value = chosen;
      $("strokeVote").checked = !!pointers[chosen].stroke_vote && params.get("strokes") === "1";
      $("task").value = "select";
    }
    if (!service) throw Error(t("本机还没有装入字形阅读层。", "This server has no reading layer loaded."));
    $("status").classList.add("ok");
    show("books", !!ex.page_glyphs);
    show("examples", !!pointers.glyphs);
    if (params.get("sensor")) lastPageRule = desiredSensor();
    show("assisted", !!ex.glyph_chat);
    show("partnerWords", !!d.desk.partner && d.desk.basis === "direct");
    locale();
    stage(false);
    if (pointers.glyphs && Object.hasOwn(problems, params.get("example")))
      questionExample(params.get("example"));
    if (params.get("example") === "ink") $("useSample").click();
    if (params.get("example") === "paper") $("paperSample").click();
  } catch (e) {
    tip(e);
    set("engine", t("未连接", "Offline"));
  }
}
connect();
