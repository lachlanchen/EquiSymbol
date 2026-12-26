"use strict";

/* One versioned tab. The examples supply inputs only. */
const $ = (id) => document.getElementById(id);
const session = Array.from(crypto.getRandomValues(new Uint8Array(16)), (i) =>
  i.toString(16).padStart(2, "0"),
).join("");
const ui = {
  mode: "ask",
  busy: false,
  ready: false,
  arm: "original",
  source: null,
  question: null,
  tab: null,
  version: 0,
  follow: false,
  model: null,
  zh: false,
};
const lang = (en, zh) => (ui.zh ? zh : en);
const imageURL = (s) => "data:image/png;base64," + s;
const say = (t) => {
  $("state").textContent = t;
};
const steps = [];
const retainedURLs = new Set();
let userScrolled = false;
const messages = $("messages");
function scroll() {
  if (!userScrolled) messages.scrollTop = messages.scrollHeight;
}
messages.addEventListener("scroll", () => {
  userScrolled = messages.scrollHeight - messages.scrollTop - messages.clientHeight > 70;
});
function node(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
}
function bytes(s) {
  const data = atob(s);
  const out = new Uint8Array(data.length);
  for (let i = 0; i < data.length; i++) out[i] = data.charCodeAt(i);
  return out;
}
function link(parent, label, name, blob, urls = retainedURLs) {
  const a = node("a", "", label);
  a.href = URL.createObjectURL(blob);
  urls.add(a.href);
  a.download = name;
  parent.append(a);
  return a;
}
function json(obj) {
  return new Blob([JSON.stringify(obj, null, 2)], { type: "application/json" });
}
async function payload(file) {
  if (!file || !file.size || file.size > (/\.json$/i.test(file.name) ? 46 : 32) * 1024 * 1024)
    throw Error(lang("Choose an image up to 32 MiB or a saved page file.", "打开不超过 32 MiB 的文件。"));
  if (/\.(txt|json)$/i.test(file.name)) {
    const text = await file.text();
    if (/\.txt$/i.test(file.name)) return { kind: "text", value: text };
    const value = JSON.parse(text);
    if (value && value.kind === "positioned") return { kind: "positioned", value: value.value };
    return { kind: "tokens", value };
  }
  const value = await new Promise((resolve, reject) => {
    const fr = new FileReader();
    fr.onload = () => resolve(String(fr.result).split(",")[1]);
    fr.onerror = () => reject(fr.error);
    fr.readAsDataURL(file);
  });
  return { kind: /\.eqg$/i.test(file.name) ? "glyphs" : "image", value };
}
function openImage(src) {
  $("large").src = src;
  $("zoom").showModal();
}
function picture(parent, s, alt) {
  const button = node("button", "preview");
  button.type = "button";
  const img = node("img");
  img.alt = alt;
  img.src = imageURL(s);
  img.addEventListener("load", scroll);
  button.onclick = () => openImage(img.src);
  button.append(img);
  parent.append(button);
  return img;
}

async function call(body, onEvent = () => {}) {
  const response = await fetch("/turn", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session, tab: ui.tab, version: ui.version, ...body }),
  });
  if (!response.ok || !response.body) throw Error("HTTP " + response.status);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "",
    answer;
  while (true) {
    const part = await reader.read();
    if (part.done) break;
    buffer += part.value;
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) {
      if (!line.length) continue;
      const d = JSON.parse(line);
      if (d.event === "error") throw Error(d.message);
      if (d.event === "done") {
        answer = d;
        ui.tab = d.tab;
        ui.version = d.version;
        ui.follow = d.follow;
        ui.historyArm = d.history_arm;
      } else onEvent(d);
    }
  }
  if (!answer || buffer.trim())
    throw Error(lang("Connection lost. Start a new chat.", "连接中断，请重新开始对话。"));
  return answer;
}
function controls() {
  const busy = ui.busy;
  const ask = ui.mode === "ask";
  const draw = ui.mode === "illustrate";
  const locate = ui.mode === "evidence";
  const page = Boolean(ui.source);
  const exists = ui.ready;
  for (const x of document.querySelectorAll("button,textarea,input,select")) {
    if (!x.matches("dialog button,.preview,#language")) x.disabled = busy || (!exists && x.id !== "reset");
  }
  $("arm").disabled = busy || !exists || locate;
  $("limit").disabled = busy || !exists || locate;
  for (const option of $("arm").options)
    option.disabled = !ask && !["original", "ink"].includes(option.value);
  $("arm").value = locate ? "ink" : ui.arm;
  $("sightbox").hidden = !ask;
  $("captionbox").hidden = !(draw && page && ui.model?.camera);
  $("bookbox").hidden = !(draw && !page && ui.model?.shelf);
  $("followbox").hidden = !(ui.follow && ask && ui.arm === ui.historyArm);
  $("detach").hidden = $("sheet").hidden = $("save_source").hidden = !page;
  $("empty").hidden = $("opt").hidden = page;
  $("qattachment").hidden = !ui.question;
  $("qproof").hidden = !$("question_ink").hasAttribute("src");
  $("query").placeholder = ui.question
    ? lang("Add an optional caption…", "可补充提问…")
    : lang("Type a question in any language…", "直接输入问题…");
  $("send").disabled = busy || !exists || (locate && !page);
  for (const x of document.querySelectorAll("[data-mode]"))
    x.setAttribute("aria-pressed", String(x.dataset.mode === ui.mode));
  $("hint").textContent = locate
    ? page
      ? lang("Short answer with a predicted crop.", "返回简短答案和模型选中的区域。")
      : lang("Open an image to find an answer.", "先在阅读材料中打开一页。")
    : draw
      ? page
        ? lang("Quote the page's own marks.", "从页面原图取字形。")
        : $("shelf").checked && ui.model?.shelf
          ? lang("Local reference index", "使用本地书库")
          : lang("Look up one Chinese character in the atlas.", "从字形图册中查询一个汉字。")
      : (ui.arm === "original" ? "" : ui.arm + " · ") +
        ($("sight").checked
          ? lang("The model sees your printed question.", "模型将看到印刷体的问题。")
          : lang("Read exact spellings when available.", "优先使用精确还原的文字。"));
}
function mode(name) {
  ui.mode = name;
  if (name === "illustrate" && !["original","ink"].includes(ui.arm)) ui.arm = "original";
  controls();
}
function language() {
  const zh = ui.zh;
  document.documentElement.lang = zh ? "zh-Hans" : "en";
  for (const e of document.querySelectorAll("[data-zh]")) {
    if (e.dataset.en === undefined) e.dataset.en = e.textContent;
    e.textContent = zh ? e.dataset.zh : e.dataset.en;
  }
  if (ui.ready) $("device").textContent = "Qwen3-VL · 8B";
  $("language").textContent = zh ? "English" : "中文";
  controls();
}
async function run(fn) {
  if (ui.busy) return;
  ui.busy = true;
  $("notice").textContent = "";
  controls();
  try {
    await fn();
    say("");
  } catch (err) {
    say("");
    $("notice").textContent = err.message;
  } finally {
    ui.busy = false;
    controls();
  }
}
function proof(src) {
  if (src) $("question_ink").src = imageURL(src);
  else $("question_ink").removeAttribute("src");
  $("qproof").hidden = !src;
}
let overlayIndex = 0;
async function overlay() {
  const sheet = ui.source;
  const sequence = ++overlayIndex;
  if (!sheet) return;
  const base = imageURL(sheet.preview);
  if (!sheet.regions?.length || !$("regions").checked) {
    $("paper").src = base;
    return;
  }
  const image = new Image();
  image.src = base;
  await image.decode();
  if (sequence !== overlayIndex || sheet !== ui.source) return;
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(image, 0, 0);
  const [w, h] = sheet.info.size;
  const x = canvas.width / w,
    y = canvas.height / h;
  ctx.strokeStyle = "#b32917";
  ctx.lineWidth = 1.25;
  for (const [left, top, right, bottom] of sheet.regions)
    ctx.strokeRect(left * x, top * y, (right - left) * x, (bottom - top) * y);
  $("paper").src = canvas.toDataURL();
}
function showPage(v) {
  ui.source = v;
  $("regions").checked = false;
  $("overlay").hidden = !v?.regions?.length;
  $("follow").checked = false;
  if (!v) {
    $("paper").removeAttribute("src");
    $("measurement").textContent = "";
    return;
  }
  $("measurement").textContent =
    (v.info.size ? v.info.size.join(" × ") + " px  ·  " : "") +
    v.n +
    (v.info.positioned ? lang(" regions", " 处区域") : lang(" glyphs", " 个字形"));
  overlay();
}
async function put(input, field = "page") {
  say(lang("Reading shapes…", "读取字形中…"));
  const d = await call(input ? { op: "put", field, input } : { op: "clear", field });
  if (field === "page") showPage(d.view);
  else {
    ui.question = d.view || null;
    if (ui.question) $("qimage").src = imageURL(ui.question.preview);
    else $("qimage").removeAttribute("src");
  }
  $("follow").checked = false;
  controls();
}
async function example(kind) {
  if (ui.question) await put(null, "question");
  if (kind === "parcel") {
    const path = lang("/marks-en.png", "/marks-zh.png");
    const f = await fetch(path);
    if (!f.ok) throw Error("HTTP " + f.status);
    await put(await payload(new File([await f.blob()], "example.png")));
  } else if (ui.source) await put(null);
  $("query").value =
    kind === "water"
      ? lang(
          "Show the earliest and latest forms of 水 in the atlas. What difference can you see?",
          "请展示图册中最早和最晚的水字，比较一个能看到的差别。",
        )
      : kind === "parcel"
        ? lang("Which mark was placed on the parcel at dispatch?", "发货时在包裹上盖了哪个图章？")
        : lang(
            "Where does the English word ‘library’ come from? Explain the root in one sentence.",
            "英语单词 library 是怎么来的？请用一句话解释词根。",
          );
  $("shelf").checked = kind === "origin" && Boolean(ui.model?.shelf);
  mode(kind === "origin" && !$("shelf").checked ? "ask" : "illustrate");
  $("follow").checked = false;
}
function closeMessages() {
  for (const u of retainedURLs) URL.revokeObjectURL(u);
  retainedURLs.clear();
  for (const s of steps) {
    s.user.remove();
    s.output.remove();
    for (const u of s.urls) URL.revokeObjectURL(u);
  }
  steps.length = 0;
  $("intro").hidden = false;
}
async function reset() {
  say(lang("Opening…", "连接中…"));
  const d = await call({ op: "hello" });
  ui.ready = true;
  ui.model = d.model;
  ui.question = null;
  ui.arm = "original";
  $("device").textContent = "Qwen3-VL · 8B";
  $("device").classList.add("ready");
  $("stats").textContent =
    d.model.parameters.toLocaleString("en-US") + lang(" parameters in this reader.", " 个参数。");
  closeMessages();
  proof(null);
  showPage(null);
  $("qimage").removeAttribute("src");
  $("query").value = "";
  $("shelf").checked = false;
  $("spelling").checked = false;
  $("sight").checked = true;
  mode("ask");
}
function event(d, frame) {
  if (d.event === "reading") {
    proof(d.question.preview);
    return;
  }
  if (d.event !== "mark") return;
  if (d.png) {
    const img = node("img");
    img.src = imageURL(d.png);
    img.alt = d.boundary;
    img.onload = scroll;
    frame.append(img);
    while (frame.children.length > 60) frame.firstElementChild.remove();
  }
  say(lang("Writing", "生成中") + " · " + (d.index + 1));
  scroll();
}
function saved(parent, urls, name, label, data, type) {
  link(parent, label, name, new Blob([bytes(data)], { type }), urls);
}
function use(parent, stream) {
  const b = node("button", "", lang("Use as source", "作为输入"));
  b.type = "button";
  b.onclick = () =>
    run(async () => {
      await put({ kind: "glyphs", value: stream });
      mode("ask");
    });
  parent.append(b);
}
function result(entry, data) {
  const out = entry.output;
  const top = node("div", "line");
  top.append(node("h3", "", data.arm === "original" ? "EquiSymbol" : "EquiSymbol · " + data.arm));
  const time = data.seconds.toFixed(2) + " s";
  const stats = node("span", "meta");
  stats.textContent = [
    data.route,
    data.stop,
    data.size === undefined ? null : data.size + lang(" cells", " 个字形"),
    time,
  ]
    .filter(Boolean)
    .join("  ·  ");
  top.append(stats);
  out.replaceChildren(top);
  if (!data.stream) {
    out.append(
      node(
        "p",
        "problem",
        lang("No matching entry for this reading.", "图册中未匹配到该条目。") + " " + data.status,
      ),
    );
    if (data.title_png) {
      out.append(node("h4", "", lang("Predicted heading", "预测的词条")));
      picture(out, data.title_png, "Heading");
    }
  } else {
    const main = node("div", "answer");
    if (data.size) picture(main, data.png, "Answer");
    else main.append(node("p", "problem", lang("Empty reply", "回答为空")));
    if (data.text) {
      const text = node("p", "transcript", data.numbered || data.text);
      text.dir = "auto";
      main.append(text);
    }
    out.append(main);
    if (!data.complete) out.append(node("p", "problem", lang("Incomplete response.", "回答未完成。")));
    const actions = node("div", "tools");
    if (data.size) use(actions, data.stream);
    saved(actions, entry.urls, "answer.eqg", "EQG ↓", data.stream, "application/octet-stream");
    saved(actions, entry.urls, "answer.png", "PNG ↓", data.png, "image/png");
    out.append(actions);
    if (data.sheet || data.quote) {
      const d = node("details");
      d.append(
        node(
          "summary",
          "",
          data.sheet
            ? lang("Numbered source sheet", "模型所见的编号页面")
            : lang("Selected evidence", "查看模型选中的证据"),
        ),
      );
      if (data.sheet) {
        picture(d, data.sheet, "Address sheet");
        d.append(
          node(
            "p",
            "",
            lang("Row citations", "所选行号") + " · " + (data.aligned.map((a) => a.number).join(", ") || "—"),
          ),
        );
        if (data.trace.sheet.edition === "commons") {
          data.trace.sheet.entries.forEach((entry, index) => {
            for (const ref of entry.addresses) {
              if (
                typeof ref.page !== "string" ||
                !ref.page.startsWith("https://commons.wikimedia.org/wiki/File:")
              )
                continue;
              const credit = node("a", "credit", index + 1 + " · " + entry.label + " · " + ref.license + " ↗");
              credit.href = ref.page;
              credit.target = "_blank";
              credit.rel = "noopener noreferrer";
              d.append(credit);
            }
          });
        }
      } else {
        picture(d, data.marked, "Predicted location");
        picture(d, data.quote, "Selected rectangle");
        const actions = node("div", "tools");
        use(actions, data.selection);
        saved(actions, entry.urls, "selection.eqg", "EQG ↓", data.selection, "application/octet-stream");
        d.append(actions, node("p", "", data.notice));
      }
      out.append(d);
    }
  }
  const t = node("details");
  t.append(node("summary", "", lang("Inspect the glyph stream", "查看字形流")));
  const links = node("div", "tools");
  if (data.hash) t.append(node("p", "", data.hash));
  link(
    links,
    lang("Trace & coordinates ↓", "轨迹与坐标 ↓"),
    "trace.json",
    json({ arm: data.arm, mode: data.mode, trace: data.trace }),
    entry.urls,
  );
  t.append(links);
  out.append(t);
  userScrolled = false;
  scroll();
}
async function submit() {
  const query = $("query").value;
  if (!query.trim() && !ui.question)
    throw Error(lang("Type a question or attach a stream.", "请输入问题或附上字形流。"));
  const ask = ui.mode === "ask",
    locate = ui.mode === "evidence";
  const body = {
    op: "write",
    mode: ui.mode,
    arm: locate ? "ink" : ui.arm,
    limit: Number($("limit").value),
    sight: $("sight").checked,
    follow: !$("followbox").hidden && $("follow").checked,
    shelf: !$("bookbox").hidden && $("shelf").checked,
    labels: !$("captionbox").hidden && $("spelling").checked ? "spelling" : "horizontal",
  };
  if (!locate && (!Number.isInteger(body.limit) || body.limit < 1 || body.limit > 512))
    throw Error(lang("Choose a limit between 1 and 512.", "步数上限为 1 至 512。"));
  if (ui.question) {
    if (query.trim()) body.caption = query;
  } else body.input = { kind: "text", value: query };
  const entry = { user: node("div", "user"), output: node("div", "output"), urls: new Set() };
  if (ui.question) picture(entry.user, ui.question.preview, "Question");
  if (query.trim()) entry.user.append(document.createTextNode(query));
  entry.user.dir = "auto";
  $("intro").hidden = true;
  const frame = node("div", "stream");
  entry.output.append(frame);
  steps.push(entry);
  if (steps.length > 16) {
    const obsolete = steps.shift();
    obsolete.user.remove();
    obsolete.output.remove();
    for (const u of obsolete.urls) URL.revokeObjectURL(u);
  }
  userScrolled = false;
  messages.append(entry.user, entry.output);
  scroll();
  say(lang("Looking…", "阅读中…"));
  try {
    const d = await call(body, (item) => event(item, frame));
    result(entry, d.answer);
    $("query").value = "";
    ui.question = null;
    $("qimage").removeAttribute("src");
    $("follow").checked = ask && ui.follow;
  } catch (e) {
    entry.output.replaceChildren(node("span", "problem", lang("Request stopped.", "本次请求已停止。")));
    throw e;
  }
}
$("send").onclick = () => run(submit);
$("query").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    if (!$("send").disabled) run(submit);
  }
};
$("fileButton").onclick = () => $("file").click();
$("attach").onclick = () => $("qfile").click();
for (const [id, field] of [
  ["file", "page"],
  ["qfile", "question"],
]) {
  $(id).onchange = () => {
    const f = $(id).files[0];
    $(id).value = "";
    if (f) run(async () => put(await payload(f), field));
  };
}
$("detach").onclick = () => run(() => put(null));
$("removeq").onclick = () => run(() => put(null, "question"));
$("reset").onclick = () => run(reset);
$("arm").onchange = () => {
  ui.arm = $("arm").value;
  controls();
};
$("shelf").onchange = $("sight").onchange = controls;
$("regions").onchange = () => run(overlay);
$("options").onclick = () => {
  $("settings").hidden = !$("settings").hidden;
  $("options").setAttribute("aria-expanded", String(!$("settings").hidden));
};
$("language").onclick = () => {
  ui.zh = !ui.zh;
  language();
};
$("enlarge").onclick = () => openImage($("paper").src);
$("question_ink").onclick = () => openImage($("question_ink").src);
$("qimage").onclick = () => openImage($("qimage").src);
$("large").onclick = () => $("zoom").close();
$("save_source").onclick = () =>
  run(async () => {
    const d = await call({ op: "save", field: "page" });
    const flat = d.input.kind === "glyphs";
    const blob = flat ? new Blob([bytes(d.input.value)]) : json(d.input);
    const url = URL.createObjectURL(blob),
      a = node("a");
    a.href = url;
    a.download = flat ? "source.eqg" : "source.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  });
for (const b of document.querySelectorAll("[data-mode]")) b.onclick = () => mode(b.dataset.mode);
for (const id of ["water", "parcel", "origin"])
  $(id).onclick = () =>
    run(async () => {
      await example(id);
      setTimeout(() => $("query").focus(), 20);
    });
$("drop").ondragover = (e) => {
  e.preventDefault();
  $("drop").classList.add("over");
};
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = (e) => {
  $("drop").classList.remove("over");
  e.preventDefault();
  const file = e.dataTransfer.files[0];
  if (file) run(async () => put(await payload(file)));
};
document.addEventListener("paste", (e) => {
  const file = Array.from(e.clipboardData?.files || []).find((f) => f.type.startsWith("image/"));
  if (file) {
    e.preventDefault();
    run(async () => put(await payload(file)));
  }
});
addEventListener("pagehide", (e) => {
  if (!e.persisted && ui.tab)
    fetch("/turn", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ op: "leave", session, tab: ui.tab }),
      keepalive: true,
    }).catch(() => {});
});
ui.zh = navigator.language.toLowerCase().startsWith("zh");
language();
run(reset);
