"use strict";
const $ = (id) => document.getElementById(id);
const key = document.querySelector('meta[name="key"]').content;
const options = JSON.parse(
  document.querySelector('meta[name="options"]').content,
);
const words = {
  studio: ["Glyph Studio", "字形工作台"],
  onDevice: ["On this computer", "本机运行"],
  answer: ["Ask a page", "页面问答"],
  translate: ["Translate", "翻译"],
  read: ["Read only", "只读"],
  work: ["Show steps", "列式"],
  number: ["Final number", "报数"],
  sample: ["Try a two-column notice", "试读一张双栏通知"],
  input: ["What to read", "阅读材料"],
  clear: ["Clear all", "全部清空"],
  page: ["Passage", "正文"],
  problem: ["Word problem", "文字题"],
  sentence: ["English text", "英文原文"],
  question: ["Question", "问题"],
  open: ["Open a file", "打开文件"],
  reset: ["Type instead", "改为输入"],
  drawings: ["Add a glyph without a name", "插入没有编码的图形"],
  drawingHelp: [
    "Optional. Type {1} where the first drawing goes. Use {2} for another, or repeat {1}. Choose up to eight pictures, each at most 512 pixels per side.",
    "可选。在文中输入 {1} 代表第一张图，{2} 代表第二张。同一编号可重复。最多八张图，每边不超过 512 像素。",
  ],
  attach: ["Choose drawings", "选择小图"],
  remove: ["Remove drawings", "移除小图"],
  layout: ["Type of print", "识读方式"],
  rows: ["Single column", "单栏横排"],
  columns: ["Detect two columns", "自动识别双栏"],
  strokes: ["Fine strokes · experimental", "细笔画 · 实验"],
  letters: ["Accented Latin · experimental", "带附加符号的拉丁字母 · 实验"],
  spaces: ["Latin word spacing · experimental", "拉丁字母词间距 · 实验"],
  temporary: [
    "Use temporary addresses for unlisted shapes",
    "为未收录图形分配临时地址",
  ],
  temporaryTip: [
    "The model recognises repeated shapes. It may have no word for them.",
    "模型可以匹配相同图形，未必知道它们的意思。",
  ],
  hint: [
    "You can type, paste a screenshot or drop a file. No picture required.",
    "可以直接打字、粘贴截图或拖入文件。无需上传图片。",
  ],
  hintQ: [
    "What would you like to find on this page?",
    "想从这段文字中找到什么？",
  ],
  hintP: [
    "Type or paste the whole problem, including its question.",
    "输入整道题，包括问题。",
  ],
  hintT: [
    "Type an English sentence or drop a short printed passage.",
    "输入一句英文，或拖入一小段英文印刷文字。",
  ],
  answerTip: [
    "The writer quotes one continuous part of the page. It can leave the answer blank.",
    "模型从页面引用一段连续的原文。也可能留空。",
  ],
  readTip: [
    "Compare the source with the model’s reading, then use the glyphs in another task.",
    "对照原图和模型识读，再将字形用于其他任务。",
  ],
  translateTip: [
    "English to Chinese. Check names and numbers against the original.",
    "英译中。请对照原文检查名称和数字。",
  ],
  mathTip: [
    "Experimental. The model writes its own calculation without a calculator. Check every step.",
    "实验功能。模型自行列式作答，不调用计算器。请核对各步。",
  ],
  run_answer: ["Find a quotation", "查找引文"],
  run_translate: ["Write in Chinese", "写出中文"],
  run_read: ["Read the glyphs", "识读字形"],
  run_work: ["Write the steps", "写出算式"],
  run_number: ["Write the number", "写出数字"],
  output: ["Reading", "识读结果"],
  inspect: ["Inspect the glyphs", "查看字形"],
  log: ["Save trace", "保存记录"],
  from: ["First", "起始"],
  to: ["Last", "末尾"],
  openSelection: ["Extract glyphs", "提取字形"],
  selectHelp: [
    "Select a range by number, or drag across the ink. Both endpoints are included.",
    "按序号选取，或在字形上拖动。包含起止两个字形。",
  ],
  showTrace: ["Model decisions and source addresses", "模型决策与原图位置"],
  note: [
    "Files stay on this device. Check the original before relying on an answer.",
    "文件保留在本机。使用答案前，请先核对原文。",
  ],
  details: [
    "Text, pictures, .eqr, .eqg and native IDs in .json",
    "支持文字、图片、.eqr、.eqg 及 .json 原生编号",
  ],
  idle: [
    "The answer and its source will appear together.",
    "答案和依据会同时显示在这里。",
  ],
  idleFree: [
    "The output will appear here as a strip of glyphs.",
    "生成的字形流会显示在这里。",
  ],
  inkHelp: ["See the original ink", "查看原始字形"],
  inkDetail: [
    "Both tracks travel together. Compare each crop with the shape the model used.",
    "原图和模型采用的字形分别保存在两层，可以逐字对照。",
  ],
  reuse: ["Keep the shape", "保留原形"],
  reuseDetail: [
    "Save a glyph stream or pass it back to the reader, even when a mark has no text equivalent.",
    "保存字形流或将它交给模型再次阅读。没有文字编码的图形也可以保留。",
  ],
  busy: ["Reading…", "识读中…"],
  failed: [
    "The local reader is unavailable. Check the terminal.",
    "暂时无法访问本机模型，请查看终端。",
  ],
  occupied: [
    "A request is running. Try again when it finishes.",
    "本机正在处理请求，请稍候再试。",
  ],
  missing: ["Enter a passage or choose a file.", "请输入正文或选择文件。"],
  missingQ: ["Add the question you want to ask.", "请输入要问的问题。"],
  big: [
    "Choose a nonempty file up to 16 MiB.",
    "请选择不超过 16 MiB 的非空文件。",
  ],
  badRange: [
    "Choose whole glyphs in reading order.",
    "请按阅读顺序选择完整字形。",
  ],
  cell: ["glyphs", "个字形"],
  matches: ["matching locations", "处相同读法"],
  gap: ["unavailable marks", "个字形未能使用"],
  answerInk: ["Written glyphs", "模型写出的字形"],
  source: ["Input", "输入"],
  citation: ["Original crop", "原图截取"],
  slice: ["Selection", "选段"],
  outputTab: ["Output", "输出"],
  original: ["Source ink", "原始字形"],
  reading: ["Model reading", "模型采用的字形"],
  unnamed: ["unnamed", "个未编码"],
  local: ["temporary shapes", "种临时图形"],
  folded: [
    "The writing task changed spacing or letter forms. Choose Read only to see the typed forms.",
    "写作任务对输入的间距或字形做了调整。选择只读可保留键入的字形。",
  ],
  typedMarks: [
    "typed shapes have no name here. Keep the glyph stream to reuse the drawings.",
    "个输入字形没有对应读法。请保存字形流，以便再次使用原形。",
  ],
  typedCodes: [
    "characters appear as boxed codes. An image can supply the actual shapes.",
    "个字符显示为带边框的编码。可用图片补充原形。",
  ],
  sameInk: [
    "Some characters have the same printed shape. The model sees them as one.",
    "有些字符的印刷图形相同，模型视为同一个字形。",
  ],
  returned: ["returned", "个已写出"],
  noMap: [
    "This picture has no verified page coordinates. You can still check the original crop.",
    "原图坐标未核实。仍可查看原始字形。",
  ],
  writeFail: [
    "The model stopped without a complete reply.",
    "模型未能给出完整回答。",
  ],
  declined: [
    "The writer returned no quotation. Check the text or try a different question.",
    "模型没有给出引文。请核对原文，或换一种问法。",
  ],
  limit: [
    "The reply reached its writing limit. It may be incomplete.",
    "回答达到长度上限，内容可能不完整。",
  ],
  ambiguous: [
    "Several locations match. The citation uses the first. Select another to compare.",
    "页面有多处相同读法。引文默认展示第一处，可选择其他位置对照。",
  ],
  photo: ["Source location", "原图位置"],
  position: ["Match", "位置"],
  locationHelp: [
    "Gold marks the cells that support this reading.",
    "金色标记显示所选字形的原始位置。",
  ],
  save: ["Save glyphs", "保存字形流"],
  saveInk: ["Original PNG", "原图 PNG"],
  saveMarks: ["Reading PNG", "识读 PNG"],
  ids: ["Native IDs", "原生编号"],
  one: ["Single layer", "单层字形"],
  useP: ["Use as input", "用作输入"],
  useQ: ["Use as question", "用作问题"],
  unprintable: [
    "Preview too large. Save the glyphs to inspect the original.",
    "预览过大。可保存字形流后查看。",
  ],
  ground: ["Selected from the page", "来自页面"],
  reopened: ["Reopened as glyphs", "已按字形重新读入"],
  prior: [
    "Previous result. Run again to read the changed inputs.",
    "上次结果。输入已改变，请重新识读。",
  ],
  press: [
    "Experimental camera for small printed Chinese. Verify the transcription.",
    "适合细小中文印刷字。请核对识读结果。",
  ],
  latin: [
    "Use horizontal German, Spanish or Vietnamese print. Check the accent marks.",
    "适合横排德语、西班牙语或越南语印刷文字。请核对附加符号。",
  ],
  choose: ["Choose one or more pictures.", "请选择图片。"],
  short: ["Use up to eight small pictures.", "最多插入八张小图。"],
};
let lang = navigator.language.toLowerCase().startsWith("zh") ? 1 : 0;
const t = (k) => words[k][lang];
const status = (id, value) => {
  $(id).textContent = value;
};
function tag(name, txt = "", cls = "") {
  const e = document.createElement(name);
  if (txt) e.textContent = txt;
  if (cls) e.className = cls;
  return e;
}
function button(label, act, cls = "") {
  const e = tag("button", label, cls);
  e.type = "button";
  e.addEventListener("click", act);
  return e;
}
function warn(msg = "") {
  $("error").hidden = !msg;
  status("error", msg);
}
function promptFor(k) {
  if (k === "q") return "hintQ";
  return task === "translate" ? "hintT" : arithmetic() ? "hintP" : "hint";
}
function cat(k) {
  return k === "q"
    ? "question"
    : task === "translate"
      ? "sentence"
      : arithmetic()
        ? "problem"
        : "page";
}
const arithmetic = () => task === "number" || task === "work";
const starts = (data) => data.split(",", 2)[1];
async function dataURI(file) {
  if (!file.size || file.size > 16 * 1024 ** 2) throw Error(t("big"));
  return new Promise((resolve, reject) => {
    const io = new FileReader();
    io.onload = () => resolve(io.result);
    io.onerror = () => reject(Error(t("failed")));
    io.readAsDataURL(file);
  });
}
function picture(url, alt) {
  const im = new Image();
  im.alt = alt;
  im.src = url;
  return im;
}
function preview(raw) {
  return "data:image/png;base64," + raw;
}
async function read(file) {
  if (!file.size || file.size > 16 * 1024 ** 2) throw Error(t("big"));
  if (/\.txt$/i.test(file.name))
    return { kind: "text", value: await file.text() };
  if (/\.json$/i.test(file.name))
    return { kind: "tokens", value: await file.text() };
  const url = await dataURI(file);
  const thumb = file.type.startsWith("image/") ? url : null;
  return { kind: "file", value: starts(url), thumb };
}
function blobFrom(raw, type) {
  const binary = atob(raw),
    buf = new Uint8Array(binary.length);
  for (let i = 0; i < buf.length; i++) buf[i] = binary.charCodeAt(i);
  return new Blob([buf], { type });
}
function save(filename, blob) {
  const node = tag("a");
  node.download = filename;
  node.href = URL.createObjectURL(blob);
  node.click();
  setTimeout(() => URL.revokeObjectURL(node.href), 45000);
}
function saveJSON(name, object) {
  save(
    name,
    new Blob([JSON.stringify(object, null, 2)], { type: "application/json" }),
  );
}
let task = "answer",
  drawing = [],
  report = null,
  modified = false,
  selected = "source",
  chosen = 0,
  lock = false,
  revision = 0,
  extracted = null;
function dirty() {
  warn();
  if (report) {
    modified = true;
    status("info", t("prior"));
    $("info").classList.add("warn");
  }
}
function control(key) {
  const parent = $(key);
  parent.append($("entry").content.cloneNode(true));
  const find = (s) => parent.querySelector(s),
    area = find("textarea"),
    label = find("label"),
    entry = find(".file"),
    source = find("input");
  const open = find(".open"),
    reset = find(".reset");
  area.id = key + "-text";
  label.htmlFor = area.id;
  if (key === "q") area.rows = 2;
  let payload = null,
    version = 0;
  function wording() {
    label.textContent = t(cat(key));
    area.placeholder = t(promptFor(key));
    open.textContent = t("open");
    reset.textContent = t("reset");
  }
  function enter(data = null, name = "", focus = false) {
    version++;
    payload = data?.kind === "text" ? null : data;
    entry.replaceChildren();
    area.value = payload ? "" : data?.value || "";
    area.hidden = !!payload;
    entry.hidden = !payload;
    reset.hidden = !payload;
    if (payload) {
      if (payload.thumb) entry.append(picture(payload.thumb, name));
      entry.append(tag("figcaption", name));
    }
    if (key === "p") clearDrawings();
    if (focus && !payload) area.focus();
    dirty();
    sync();
  }
  async function load(file) {
    if (!file || lock) return;
    const n = ++version;
    try {
      let data = await read(file);
      if (n === version && !lock) enter(data, file.name);
    } catch (e) {
      warn(e.message);
    }
  }
  reset.onclick = () => enter(null, "", true);
  open.onclick = () => source.click();
  source.onchange = () => {
    load(source.files[0]);
    source.value = "";
  };
  area.oninput = () => {
    version++;
    dirty();
  };
  parent.onpaste = (e) => {
    const f = e.clipboardData.files[0];
    if (f) {
      e.preventDefault();
      load(f);
    }
  };
  parent.ondragover = (e) => {
    e.preventDefault();
    find(".field").classList.add("drag");
  };
  parent.ondragleave = () => find(".field").classList.remove("drag");
  parent.ondrop = (e) => {
    e.preventDefault();
    parent.ondragleave();
    load(e.dataTransfer.files[0]);
  };
  function get() {
    let v = payload
      ? { kind: payload.kind, value: payload.value }
      : { kind: "text", value: area.value };
    if (!v.value.trim()) throw Error(t(key === "p" ? "missing" : "missingQ"));
    if (key === "p" && !$("symbols").hidden && drawing.length)
      v.drawings = drawing.map((x) => ({ kind: x.kind, value: x.value }));
    return v;
  }
  return {
    wording,
    enter,
    get,
    area,
    thumb: () => payload?.thumb || null,
    typed: () => payload === null,
  };
}
const page = control("p"),
  query = control("q");
function clearDrawings() {
  revision++;
  drawing = [];
  $("thumbs").replaceChildren();
  $("forget").hidden = true;
}
$("forget").onclick = () => {
  clearDrawings();
  dirty();
};
$("attach").onclick = () => $("draw").click();
$("draw").onchange = async () => {
  const files = Array.from($("draw").files);
  $("draw").value = "";
  if (!files.length || files.length > 8) return warn(t("short"));
  try {
    const seq = ++revision;
    const v = await Promise.all(files.map(read));
    if (seq !== revision) return;
    if (v.some((a) => !a.thumb)) throw Error(t("choose"));
    if (lock || !page.typed()) return;
    drawing = v;
    $("thumbs").replaceChildren();
    $("forget").hidden = false;
    v.forEach((a, i) => {
      let f = tag("figure");
      f.append(
        picture(a.thumb, "{" + (i + 1) + "}"),
        tag("figcaption", "{" + (i + 1) + "}"),
      );
      $("thumbs").append(f);
    });
    $("temporary").checked = true;
    dirty();
    sync();
  } catch (e) {
    warn(e.message);
  }
};
function sync() {
  const regular = task === "answer" || task === "read";
  $("symbols").hidden = !regular || !page.typed();
  $("toggle").hidden = task !== "answer" || !options.temporary;
  $("q").hidden = task !== "answer";
  page.wording();
  query.wording();
  for (const b of $("tabs").children) {
    b.setAttribute("aria-pressed", b.dataset.mode === task);
    b.textContent = t(b.dataset.mode);
  }
  let select = $("layout"),
    before = select.value || "rows";
  select.replaceChildren();
  for (let name of options.layouts) {
    if (!regular && !["rows", "columns"].includes(name)) continue;
    select.add(new Option(t(name), name, false, before === name));
  }
  const extra =
    select.value === "strokes"
      ? "press"
      : ["spaces", "letters"].includes(select.value)
        ? "latin"
        : null;
  const use = task === "answer" && $("temporary").checked;
  const hint = t(arithmetic() ? "mathTip" : task + "Tip");
  status(
    "tip",
    [hint, extra ? t(extra) : "", use ? t("temporaryTip") : ""]
      .filter(Boolean)
      .join(" "),
  );
  status("run", t(lock ? "busy" : "run_" + task));
}
for (const k of options.modes) {
  const b = button(t(k), () => {
    if (task !== k) {
      task = k;
      dirty();
      sync();
      if (!report) idle();
    }
  });
  b.dataset.mode = k;
  $("tabs").append(b);
}
function idle() {
  previewSelection(null);
  $("proof").hidden = true;
  $("result").replaceChildren();
  $("location").replaceChildren();
  $("inspect").replaceChildren();
  status("info", "");
  $("info").classList.remove("warn");
  const v = tag("div", "", "empty");
  v.append(tag("div", t(task === "answer" ? "idle" : "idleFree"), "status"));
  for (let [a, b] of [
    ["inkHelp", "inkDetail"],
    ["reuse", "reuseDetail"],
  ]) {
    let row = tag("div", "", "step");
    row.append(tag("strong", t(a)), tag("span", t(b)));
    v.append(row);
  }
  $("result").append(v);
}
function clean() {
  revision++;
  report = null;
  modified = false;
  selected = "source";
  chosen = 0;
  $("symbols").open = false;
  $("temporary").checked = false;
  $("layout").value = "rows";
  page.enter();
  query.enter();
  idle();
  sync();
  warn();
}
$("clear").onclick = clean;
$("layout").onchange = $("temporary").onchange = () => {
  dirty();
  sync();
};
function block(state) {
  lock = state;
  for (const node of document.querySelectorAll(
    "button, textarea, select, input",
  ))
    node.disabled = state;
  sync();
}
function switchWords() {
  document.documentElement.lang = lang ? "zh" : "en";
  $("lang").lang = lang ? "en" : "zh";
  status("lang", lang ? "English" : "中文");
  for (let el of document.querySelectorAll("[data-t]"))
    el.textContent = t(el.dataset.t);
  sync();
  if (report) {
    const range = [$("from").value, $("to").value],
      cut = extracted;
    draw();
    inspect(selected, range, cut);
  } else idle();
}
$("lang").onclick = () => {
  lang = 1 - lang;
  switchWords();
};
$("sample").onclick = async () => {
  block(true);
  try {
    const res = await fetch("/tour.png");
    if (!res.ok) throw Error(t("failed"));
    const value = await dataURI(await res.blob());
    task = "answer";
    clean();
    page.enter(
      { kind: "file", value: starts(value), thumb: value },
      "tour.png",
    );
    query.enter({
      kind: "text",
      value: "Where does the afternoon tour start?",
    });
    $("layout").value = "columns";
  } catch (e) {
    warn(e.message);
  } finally {
    block(false);
  }
};
async function post(payload) {
  const res = await fetch("/read", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-EquiSymbol": key },
    body: JSON.stringify(payload),
    cache: "no-store",
  });
  if (!res.ok)
    throw Error(
      t(
        res.status === 409 ? "occupied" : res.status === 413 ? "big" : "failed",
      ),
    );
  const data = await res.json();
  if (data.error) throw Error(data.error);
  return data;
}
$("run").onclick = async () => {
  if (lock) return;
  warn();
  let args;
  try {
    args = { mode: task, p: page.get(), layout: $("layout").value };
    if (task === "answer") {
      args.q = query.get();
      args.temporary = $("temporary").checked;
    }
  } catch (e) {
    warn(e.message);
    return;
  }
  block(true);
  revision++;
  report = null;
  idle();
  status("result", t("busy"));
  try {
    const obj = await post(args);
    report = { ...obj, photo: page.thumb() };
    modified = false;
    chosen = 0;
    selected = report.citation
      ? "citation"
      : report.answer
        ? "answer"
        : "source";
    draw();
    inspect(selected);
    if (window.innerWidth <= 825)
      $("output").scrollIntoView({ behavior: "auto", block: "start" });
  } catch (e) {
    report = null;
    warn(e.message);
    idle();
  } finally {
    block(false);
  }
};
document.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !lock) {
    e.preventDefault();
    $("run").click();
  }
});
function summary(doc) {
  let v = [doc.cells + " " + t("cell")];
  if (doc.anonymous) v.push(doc.anonymous + " " + t("unnamed"));
  return v.join(" · ");
}
function reuse(doc, tgt) {
  const payload = {
    kind: "file",
    value: doc.packet,
    thumb: doc.marks ? preview(doc.marks) : null,
  };
  if (tgt === query) task = "answer";
  tgt.enter(payload, t("reopened") + " · " + summary(doc));
  if (task === "answer" && doc.anonymous) $("temporary").checked = true;
  sync();
  document
    .querySelector(".composer")
    .scrollIntoView({ behavior: "auto", block: "start" });
}
function actions(doc, id, all = false) {
  let a = tag("div", "", "controls"),
    name = id + "-" + doc.sha.slice(0, 10);
  const download = (label, ext, data, typ = "application/octet-stream") =>
    data &&
    a.append(button(t(label), () => save(name + ext, blobFrom(data, typ))));
  download("save", ".eqr", doc.packet);
  a.append(button(t("useP"), () => reuse(doc, page), "accent"));
  a.append(button(t("useQ"), () => reuse(doc, query)));
  if (all) {
    download("saveInk", "-source.png", doc.original, "image/png");
    download("saveMarks", "-reading.png", doc.marks, "image/png");
    download("one", ".eqg", doc.mark_stream);
    if (doc.ids)
      a.append(button(t("ids"), () => saveJSON(name + ".json", doc.ids)));
  }
  return a;
}
function photoStrip(doc, original = false) {
  const value = original ? doc.original : doc.marks;
  if (!value) return tag("p", t("unprintable"), "mini");
  const view = tag("div", "", "written");
  view.append(picture(preview(value), t(original ? "original" : "reading")));
  return view;
}
function sourceInk(doc) {
  const box = tag("div", "", "evidence");
  box.append(
    tag("h3", t("citation")),
    photoStrip(doc, true),
    actions(doc, "citation"),
  );
  return box;
}
function spelling(doc) {
  return doc.text.replaceAll("\ufffc", "◻").replaceAll("\ufffd", "◻");
}
function draw() {
  const r = report,
    o = $("result"),
    f = $("location"),
    g = $("inspect"),
    info = $("info");
  o.replaceChildren();
  f.replaceChildren();
  g.replaceChildren();
  info.classList.toggle("warn", modified);
  const d = r.trace,
    doc = d.operation === "read" ? r.source : r.answer;
  info.textContent = modified
    ? t("prior")
    : (doc ? summary(doc) + " · " : "") + Number(d.seconds).toFixed(2) + " s";
  if (doc) {
    const txt = tag("p", spelling(doc), "draft");
    txt.dir = "auto";
    o.append(
      tag("h3", t(d.operation === "read" ? "reading" : "answerInk")),
      photoStrip(doc),
      txt,
      actions(doc, d.operation === "read" ? "source" : "answer"),
    );
    if (d.status === "limit") o.append(tag("p", t("limit"), "warn"));
    if (d.translation?.complete === false)
      o.append(tag("p", t("writeFail"), "warn"));
  } else
    o.append(
      tag("p", t(d.status === "declined" ? "declined" : "writeFail"), "status"),
    );
  const lost =
    (d.barriers?.page || 0) +
    (d.barriers?.question || 0) +
    (d.translation?.unknown_english || 0);
  if (lost) o.append(tag("div", lost + " " + t("gap"), "warn"));
  for (const [name, detail] of Object.entries(d.typing || {})) {
    if (!detail) continue;
    const label = t(name === "page" ? "source" : "question");
    const note = (msg, cls = "mini") =>
      o.append(tag("p", label + " · " + msg, cls));
    if (detail.normalized) note(t("folded"), "warn");
    if (detail.outlined) note(detail.outlined + " " + t("typedMarks"));
    if (detail.codes) note(detail.codes + " " + t("typedCodes"), "warn");
    if (detail.collisions) note(t("sameInk"), "warn");
  }
  if (d.register)
    o.append(
      tag(
        "p",
        d.register.size +
          " " +
          t("local") +
          " · " +
          d.register.returned +
          " " +
          t("returned"),
        "label",
      ),
    );
  if (d.picture_unlocated) g.append(tag("p", t("noMap"), "mini"));
  if (r.citation) {
    const hits = d.writing.intervals;
    if (hits.length > 1) {
      o.append(tag("p", t("ambiguous"), "mini"));
      const select = tag("select"),
        label = tag("label", "", "controls");
      select.id = "occurrence";
      hits.forEach(([a, b], i) =>
        select.add(
          new Option(i + 1 + " · " + (a + 1) + "–" + b, i, false, chosen === i),
        ),
      );
      select.onchange = async () => {
        const next = Number(select.value),
          [a, b] = hits[next];
        block(true);
        try {
          const result = await crop(r.source, a, b);
          chosen = next;
          r.citation = result.slice;
          draw();
          inspect("citation");
        } catch (e) {
          select.value = chosen;
          warn(e.message);
        } finally {
          block(false);
        }
      };
      label.append(
        tag("span", hits.length + " " + t("matches"), "label"),
        select,
      );
      o.append(label);
    }
    g.prepend(sourceInk(r.citation));
    if (r.photo && d.picture) where(f, r.photo, d.picture, hits[chosen]);
  }
  $("log").onclick = () =>
    saveJSON(
      "trace.json",
      r.citation
        ? {
            ...d,
            displayed_citation: {
              match: chosen + 1,
              sha: r.citation.sha,
              bounds: d.writing.intervals[chosen],
            },
          }
        : d,
    );
  status("trace", JSON.stringify(d, null, 2));
}
function where(root, url, site, bounds) {
  const map = tag("div", "", "evidence"),
    view = tag("canvas");
  view.setAttribute("aria-label", t("photo"));
  const im = new Image();
  im.onload = () => {
    const [w, h] = site.size;
    if (w !== im.naturalWidth || h !== im.naturalHeight) {
      map.append(tag("p", t("noMap"), "mini"));
      return;
    }
    view.width = w;
    view.height = h;
    const ctx = view.getContext("2d");
    ctx.drawImage(im, 0, 0);
    for (const cell of site.cuts.slice(...bounds)) {
      if (!cell) continue;
      let [x, y, X, Y] = cell;
      ctx.fillStyle = "rgba(255,193,36,.43)";
      ctx.fillRect(x, y, X - x, Y - y);
      ctx.fillStyle = "#ab6100";
      ctx.fillRect(x, Y - 2, X - x, 2);
    }
    map.append(
      tag("h3", t("photo")),
      view,
      tag("p", t("locationHelp"), "mini"),
    );
  };
  im.src = url;
  root.append(map);
}
function crop(doc, start, end) {
  return post({
    mode: "slice",
    p: { kind: "file", value: doc.packet },
    start,
    end,
  });
}
function previewSelection(row) {
  extracted = row;
  const host = $("pick");
  if (!row) {
    host.replaceChildren();
    return;
  }
  host.replaceChildren(
    tag("h3", t("slice") + " · " + summary(row)),
    photoStrip(row, true),
    tag("p", spelling(row)),
    actions(row, "selection", true),
  );
}
function inspect(id, range = null, cut = null) {
  const doc = report[id];
  if (!doc) return;
  selected = id;
  $("proof").hidden = false;
  previewSelection(cut);
  $("origins").replaceChildren();
  $("chart").replaceChildren();
  for (let label of ["source", "question", "answer", "citation"]) {
    if (!report[label]) continue;
    const b = button(
      t(label === "answer" ? "outputTab" : label) + " · " + report[label].cells,
      () => inspect(label),
    );
    b.setAttribute("aria-pressed", label === id);
    b.dataset.stream = label;
    $("origins").append(b);
  }
  const a = $("from"),
    b = $("to");
  for (let el of [a, b]) el.max = doc.cells;
  const hit =
    id === "source" ? report.trace.writing?.intervals?.[chosen] : null;
  a.value = hit ? hit[0] + 1 : 1;
  b.value = hit ? hit[1] : doc.cells;
  if (range) {
    a.value = range[0];
    b.value = range[1];
  }
  const surfaces = [];
  function bounds() {
    const p = a.valueAsNumber,
      q = b.valueAsNumber;
    if (
      !Number.isInteger(p) ||
      !Number.isInteger(q) ||
      p < 1 ||
      q > doc.cells ||
      p > q
    )
      return null;
    return [p - 1, q];
  }
  function refresh(change = true) {
    if (change) previewSelection(null);
    const sel = bounds();
    for (let [ctx, im, mat] of surfaces) {
      ctx.clearRect(0, 0, im.width, im.height);
      ctx.drawImage(im, 0, 0);
      if (!sel || (sel[0] === 0 && sel[1] === doc.cells)) continue;
      for (let i = sel[0]; i < sel[1]; i++) {
        const [x, y, r, d] = mat[i];
        ctx.fillStyle = "rgba(255,193,36,.34)";
        ctx.fillRect(x, y, r - x, d - y);
        ctx.fillStyle = "#b56600";
        ctx.fillRect(x, d - 2, r - x, 2);
      }
    }
  }
  a.oninput = b.oninput = refresh;
  const names = [
    ["original", "ink_boxes", "original"],
    ["marks", "read_boxes", "reading"],
  ];
  for (const [pic, field, title] of names) {
    const box = tag("div"),
      pane = tag("div", "", "band");
    box.append(tag("h3", t(title)));
    if (!doc[pic]) {
      box.append(tag("span", t("unprintable"), "mini"));
      $("chart").append(box);
      continue;
    }
    const cv = tag("canvas"),
      mat = doc[field];
    cv.setAttribute("aria-label", t(title));
    pane.append(cv);
    box.append(pane);
    $("chart").append(box);
    const im = new Image();
    im.onload = () => {
      cv.width = im.naturalWidth;
      cv.height = im.naturalHeight;
      surfaces.push([cv.getContext("2d"), im, mat]);
      refresh(false);
      if (hit && mat[hit[0]]) {
        pane.scrollLeft = Math.max(0, mat[hit[0]][0] - 32);
        pane.scrollTop = Math.max(0, mat[hit[0]][1] - 56);
      }
    };
    im.src = preview(doc[pic]);
    let start = null;
    function index(e) {
      let rect = cv.getBoundingClientRect(),
        x = ((e.clientX - rect.left) * cv.width) / rect.width,
        y = ((e.clientY - rect.top) * cv.height) / rect.height;
      return mat.findIndex(
        ([l, t, r, d]) => x >= l && y >= t && x < r && y < d,
      );
    }
    function touch(here) {
      if (here < 0 || start == null || lock) return;
      a.value = Math.min(start, here) + 1;
      b.value = Math.max(start, here) + 1;
      refresh();
    }
    cv.onpointerdown = (e) => {
      if (lock || e.button !== 0) return;
      const p = index(e);
      if (p < 0) return;
      e.preventDefault();
      cv.setPointerCapture(e.pointerId);
      start = e.shiftKey ? a.valueAsNumber - 1 : p;
      touch(p);
    };
    cv.onpointermove = (e) => {
      if (start !== null) touch(index(e));
    };
    cv.onlostpointercapture = cv.onpointercancel = () => {
      start = null;
    };
    cv.onpointerup = (e) => {
      touch(index(e));
      start = null;
    };
  }
  $("chart").append(actions(doc, id, true));
  $("use").onclick = async () => {
    if (!bounds()) return warn(t("badRange"));
    const [x, y] = bounds();
    warn();
    block(true);
    try {
      previewSelection((await crop(doc, x, y)).slice);
    } catch (e) {
      warn(e.message);
    } finally {
      block(false);
    }
  };
}
clean();
switchWords();
