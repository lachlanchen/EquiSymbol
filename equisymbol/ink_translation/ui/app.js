"use strict";
const $ = (id) => document.getElementById(id);
const tag = (name, content, cls) => {
  const el = document.createElement(name);
  if (content != null) el.textContent = content;
  if (cls) el.className = cls;
  return el;
};
const zh = {
  sub: "读与写",
  local: "在本机运行",
  title: "读一页，写中文。",
  lead: "输入文字、粘贴图片，或打开保存的字形流。建议先用清晰的横排短文。",
  source: "原文",
  clear: "清空",
  try: "试读图片",
  group: "英文读书会",
  visit: "周末参观",
  task: "选择任务",
  translate: "英文译成中文",
  ask: "从原文找答案",
  read: "只读原文",
  question: "问题",
  write: "翻译成中文",
  reply: "结果",
  wait: "结果将显示在这里",
  explain:
    "可以查看模型逐个写出的字形，保存两层字形流，或把结果作为下一段输入。",
  ink: "模型逐个写出的字形",
  use: "用作原文",
  copy: "复制文字",
  save: "保存 .eqr",
  inspect: "核对识读过程",
  log: "保存记录",
  limits: "实验模型。使用前请对照原文，仔细核实人名、数字和语义。",
  open: "打开文件",
  remove: "移除文件",
  txt: "文字",
  tok: "词元编号",
  formats: "PNG、JPEG、WebP、BMP、TXT、JSON、EQG 或 EQR，最大 16 MiB",
  text: "在这里输入文字或粘贴图片…",
  query: "根据原文提问…",
  ids: "粘贴词元编号数组，例如 [32, 33]",
  tTip: "模型会根据识读的字形生成中文。长段落将分段处理。",
  aTip: "请用原文的语言提问。模型从原文中选取一段，即使原文没有答案也可能返回内容。",
  rTip: "保留原始裁片和模型识别出的字形。可逐一核对两层。",
  reading: "识读中…",
  writing: "书写中…",
  done: "已完成",
  attention: "请核对",
  broken: "本地服务未返回完整结果。",
  empty: "模型未写出可读的文字。",
  cap: "部分内容为空，或书写达到上限。请对照原文仔细核实。",
  unknown: "无法识别的英文输入字形",
  glyphs: "字形数",
  seconds: "耗时（秒）",
  parts: "段数",
  origin: "输入裁片",
  proposal: "识读字形",
  unnamed: "无编码的字形",
  copied: "已复制",
  copyError: "请选中文字手动复制。",
  next: "上一次结果",
  chosen: "原文地址（从零开始，右端不含）",
  resultDetail: "输出的字形流",
  tooLarge: "文件大小上限为 16 MiB。",
  outText: "显示的文字由字形流读出。",
  noView: "预览过大。可保存原始字形流。",
  load: "请打开一个有效的文件。",
  busy: "本机正在处理另一次请求。请稍后再试。",
  restart: "请重新打开本地应用。",
  warn: "请核对结果。",
};
const en = {
  text: "Type here, paste a picture or drop a file…",
  query: "Ask about the passage…",
  ids: "Paste a token array, e.g. [32, 33]",
  tTip: "Write Chinese from the English glyphs. Longer passages are translated in sections.",
  aTip: "Ask in the language of the passage. The reader selects a span and can return one even when the passage has no answer.",
  rTip: "Keep both the original cutouts and the proposed marks. Inspect them side by side in the trace.",
  reading: "Reading…",
  writing: "Writing…",
  done: "Completed",
  attention: "Review",
  broken: "The local reader did not return a complete response.",
  empty: "The model returned no readable marks.",
  cap: "A section was empty or hit the writing limit. Please check the original.",
  unknown: "Unidentified English marks",
  glyphs: "Glyphs",
  seconds: "Seconds",
  parts: "Sections",
  origin: "Original marks",
  proposal: "Proposed reading",
  unnamed: "Unlabelled marks",
  copied: "Copied",
  copyError: "Select the text to copy it manually.",
  next: "Previous reply",
  chosen: "Source span [start, end)",
  resultDetail: "Output stream",
  tooLarge: "Choose a file up to 16 MiB.",
  outText: "The displayed text was read from the written glyphs.",
  noView: "Preview too large. Save the stream to see all marks.",
  load: "Open a valid file.",
  busy: "A request is in progress. Try again shortly.",
  restart: "Reopen the local application.",
  warn: "Check the result.",
};
let chinese = navigator.language.toLowerCase().startsWith("zh");
let busy = false,
  last = null;
const t = (k) => (chinese ? zh[k] : en[k]) || en[k] || k;
const mode = () => document.querySelector("input[name='mode']:checked").value;
function b64(blob) {
  return new Promise((yes, no) => {
    const r = new FileReader();
    r.onload = () => yes(r.result.split(",")[1]);
    r.onerror = () => no(Error(t("load")));
    r.readAsDataURL(blob);
  });
}
function save(name, value, json = false) {
  const blob = json
    ? new Blob([JSON.stringify(value, null, 2) + "\n"], {
        type: "application/json",
      })
    : new Blob([Uint8Array.from(atob(value), (c) => c.charCodeAt(0))], {
        type: name.endsWith(".png") ? "image/png" : "application/octet-stream",
      });
  const a = tag("a");
  a.download = name;
  a.href = URL.createObjectURL(blob);
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
function failure(e) {
  $("result").hidden = false;
  $("idle").hidden = true;
  $("status").textContent = t("attention");
  $("error").hidden = false;
  $("error").textContent = e.message || String(e);
}
function reset() {
  if (busy) return;
  last = null;
  $("ready").hidden = true;
  $("error").hidden = true;
  $("idle").hidden = false;
  $("audit").hidden = true;
  $("live").hidden = true;
  for (const id of [
    "trail",
    "detail",
    "trace",
    "warnings",
    "error",
    "outputText",
    "status",
  ])
    $(id).replaceChildren();
  $("copy").textContent = t("copy");
}
function field(where, key) {
  const host = $(where);
  host.append($("field").content.cloneNode(true));
  const q = (s) => host.querySelector(s),
    box = q(".input"),
    words = q("textarea"),
    type = q("select"),
    open = q(".open"),
    file = q("input"),
    remove = q(".remove"),
    preview = q(".preview"),
    img = q("img"),
    label = q("p");
  words.id = key;
  words.setAttribute(
    "aria-labelledby",
    where == "inputs" ? "pageHead" : "questionHead",
  );
  type.id = key + "Type";
  file.id = key + "File";
  open.id = key + "Open";
  remove.id = key + "Remove";
  let pending = null,
    rev = 0;
  function language() {
    words.placeholder = t(
      type.value == "text" ? (key == "p" ? "text" : "query") : "ids",
    );
    type.ariaLabel = t("tok");
    img.alt = t("origin");
  }
  function show(value, name, photo) {
    pending = value;
    preview.hidden = !pending;
    words.hidden = !!pending;
    remove.hidden = !pending;
    type.hidden = !!pending;
    label.textContent = name || "";
    img.removeAttribute("src");
    img.hidden = !photo;
    if (photo) img.src = photo;
  }
  function clear() {
    rev++;
    file.value = "";
    type.value = "text";
    words.value = "";
    show(null);
    language();
  }
  function use(rec) {
    clear();
    show(
      { kind: "file", value: rec.packet },
      t("next") + " · " + rec.cells + " · " + rec.sha.slice(0, 10),
      rec.original ? "data:image/png;base64," + rec.original : null,
    );
  }
  async function load(f) {
    if (busy || !f) return;
    reset();
    const n = ++rev;
    try {
      if (f.size > 16 * 1024 ** 2) throw Error(t("tooLarge"));
      if (/\.(txt|json)$/i.test(f.name)) {
        const raw = await f.text();
        if (n != rev || busy) return;
        clear();
        type.value = /\.json$/i.test(f.name) ? "tokens" : "text";
        words.value = raw;
        language();
        return;
      }
      const data = await b64(f);
      if (n != rev || busy) return;
      const photo = /^image\/(png|jpeg|bmp|webp)$/.test(f.type);
      show(
        { kind: "file", value: data },
        f.name,
        photo ? "data:" + f.type + ";base64," + data : null,
      );
    } catch (e) {
      failure(e);
    }
  }
  open.onclick = () => file.click();
  file.onchange = () => {
    load(file.files[0]);
    file.value = "";
  };
  remove.onclick = () => {
    reset();
    clear();
    words.focus();
  };
  type.onchange = () => {
    reset();
    language();
  };
  words.oninput = reset;
  box.ondragover = (e) => {
    e.preventDefault();
    box.classList.add("over");
  };
  box.ondragleave = () => box.classList.remove("over");
  box.ondrop = (e) => {
    e.preventDefault();
    box.classList.remove("over");
    load(e.dataTransfer.files[0]);
  };
  box.onpaste = (e) => {
    if (e.clipboardData.files.length) {
      e.preventDefault();
      load(e.clipboardData.files[0]);
    }
  };
  return {
    build: () => pending || { kind: type.value, value: words.value },
    use,
    clear,
    load,
    words,
    language,
  };
}
document.querySelector("#ask h3").id = "questionHead";
const p = field("inputs", "p"),
  q = field("query", "q");
document
  .querySelectorAll("[data-i]")
  .forEach((el) => (en[el.dataset.i] = el.textContent));
function choose() {
  $("ask").hidden = mode() !== "answer";
  $("tip").textContent = t(
    { translate: "tTip", answer: "aTip", read: "rTip" }[mode()],
  );
  $("submit").textContent = t(
    { translate: "write", answer: "ask", read: "read" }[mode()],
  );
}
function changeMode(m) {
  document.querySelector("input[value='" + m + "']").checked = true;
  choose();
}
function language() {
  document.documentElement.lang = chinese ? "zh-Hans" : "en";
  $("lang").textContent = chinese ? "English" : "中文";
  $("lang").lang = chinese ? "en" : "zh";
  document
    .querySelectorAll("[data-i]")
    .forEach((el) => (el.textContent = t(el.dataset.i)));
  p.language();
  q.language();
  choose();
  if (last) draw(last);
}
$("lang").onclick = () => {
  chinese = !chinese;
  language();
};
for (const el of document.querySelectorAll("input[name='mode']"))
  el.onchange = () => {
    reset();
    choose();
  };
$("clear").onclick = () => {
  reset();
  p.clear();
  q.clear();
  p.words.focus();
};
function seal(lock) {
  busy = lock;
  document
    .querySelectorAll("textarea,button,select,input")
    .forEach((x) => (x.disabled = lock));
  $("result").setAttribute("aria-busy", String(lock));
}
async function example(id) {
  reset();
  const english = id == "group";
  try {
    const resp = await fetch("/" + id + ".png");
    if (!resp.ok) throw Error(t("load"));
    const bytes = await resp.blob();
    if (busy) return;
    p.clear();
    q.clear();
    await p.load(new File([bytes], id + ".png", { type: "image/png" }));
    q.words.value = english
      ? "Where does the group meet on Tuesday?"
      : "读书会的成员上午在哪里集合？";
    if (!english && mode() == "translate") changeMode("answer");
  } catch (e) {
    failure(e);
  }
}
for (const id of ["group", "visit"]) $(id).onclick = () => example(id);
function meta(root, items) {
  const list = tag("dl");
  for (const [key, value] of items)
    list.append(tag("dt", t(key)), tag("dd", value));
  root.append(list);
}
function button(host, key, go) {
  const b = tag("button", key, "line");
  b.onclick = go;
  host.append(b);
}
function sheet(root, title, name, r, show = false, display = true) {
  if (!r) return;
  const det = tag("details");
  det.open = show;
  det.append(tag("summary", t(title) + " · " + r.cells));
  if (display) det.append(tag("p", r.text));
  for (const [k, src, data] of [
    ["origin", r.original, r.original_stream],
    ["proposal", r.marks, r.mark_stream],
  ]) {
    det.append(tag("h3", t(k)));
    if (src) {
      const film = tag("div", null, "film"),
        photo = tag("img");
      photo.alt = t(k);
      photo.src = "data:image/png;base64," + src;
      film.tabIndex = 0;
      film.append(photo);
      det.append(film);
    } else det.append(tag("p", t("noView")));
    const strip = tag("div", null, "row");
    det.append(strip);
    if (src) button(strip, "PNG", () => save(name + "-" + k + ".png", src));
    button(strip, "EQG", () => save(name + "-" + k + ".eqg", data));
  }
  meta(det, [
    ["glyphs", r.cells],
    ["unnamed", r.anonymous],
    ["SHA-256", r.sha],
  ]);
  const row = tag("div", null, "row");
  button(row, t("save"), () => save(name + ".eqr", r.packet));
  if (r.ids)
    button(row, t("tok") + " · JSON", () =>
      save(name + "-ids.json", r.ids, true),
    );
  det.append(row);
  root.append(det);
}
function draw(result) {
  const { source, question, answer, trace } = result;
  for (const id of ["warnings", "detail", "trace"]) $(id).replaceChildren();
  $("ready").hidden = false;
  $("idle").hidden = true;
  $("audit").hidden = false;
  const tr = trace.translation,
    rec = trace.operation === "read" ? source : answer;
  const status = rec && (!tr || tr.complete) ? "done" : "attention";
  $("status").textContent = t(status);
  $("outputText").textContent = rec ? rec.text : t("empty");
  const notes = [];
  if (tr && !tr.complete) notes.push(t("cap"));
  if (tr && tr.unknown_english)
    notes.push(t("unknown") + " · " + tr.unknown_english);
  if (rec && rec.anonymous) notes.push(t("unnamed") + " · " + rec.anonymous);
  for (const msg of notes) $("warnings").append(tag("p", msg, "warn"));
  $("live").hidden = !tr || !$("trail").childElementCount;
  for (const k of ["reuse", "save", "copy"]) $(k).hidden = !rec;
  if (rec) {
    $("reuse").onclick = () => {
      p.use(rec);
      q.clear();
      reset();
      changeMode("answer");
      q.words.focus();
    };
    $("save").onclick = () =>
      save("passage-" + rec.sha.slice(0, 10) + ".eqr", rec.packet);
    $("copy").onclick = async () => {
      try {
        await navigator.clipboard.writeText(rec.text);
        $("copy").textContent = t("copied");
      } catch {
        $("copy").textContent = t("copyError");
      }
    };
  }
  const det = $("detail"),
    rows = [["seconds", trace.seconds.toFixed(2)]];
  if (tr) {
    rows.push(["parts", tr.parts.length], ["glyphs", tr.glyphs]);
    det.append(tag("p", t("outText"), "note"));
  }
  if (trace.bounds) rows.push(["chosen", trace.bounds.join(" – ")]);
  meta(det, rows);
  if (answer) sheet(det, "resultDetail", "reply", answer, !tr, false);
  sheet($("trace"), "source", "passage", source, true);
  sheet($("trace"), "question", "question", question);
  $("log").onclick = () => save("reading.json", trace, true);
}
async function run() {
  if (busy) return;
  const task = mode();
  reset();
  seal(true);
  $("idle").hidden = true;
  $("status").textContent = t("reading");
  if (window.matchMedia("(max-width:860px)").matches)
    $("result").scrollIntoView({ block: "start" });
  try {
    const response = await fetch("/read", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-EquiSymbol": document.querySelector("meta[name=local]").content,
      },
      body: JSON.stringify({
        p: p.build(),
        q: task === "answer" ? q.build() : null,
        mode: task,
      }),
    });
    if (!response.ok)
      throw Error(t(response.status === 409 ? "busy" : "restart"));
    const input = response.body
      .pipeThrough(new TextDecoderStream())
      .getReader();
    let buf = "",
      terminal = null;
    while (true) {
      const { value, done } = await input.read();
      if (done) break;
      buf += value;
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const event = JSON.parse(buf.substring(0, i));
        buf = buf.slice(i + 1);
        if (terminal) throw Error(t("broken"));
        if (event.event === "error") throw Error(event.message);
        if (event.event === "result") {
          terminal = event;
          continue;
        }
        if (
          event.event !== "glyph" ||
          event.position !== $("trail").childElementCount
        )
          throw Error(t("broken"));
        $("status").textContent = t("writing") + " " + (event.position + 1);
        $("live").hidden = false;
        const tile = tag("img");
        tile.alt = "";
        tile.src = "data:image/png;base64," + event.png;
        $("trail").append(tile);
        $("trail").scrollTop = $("trail").scrollHeight;
      }
    }
    if (
      buf ||
      !terminal ||
      terminal.trace.operation !== task ||
      $("trail").childElementCount !== (terminal.trace.translation?.glyphs ?? 0)
    )
      throw Error(t("broken"));
    last = terminal;
    draw(last);
  } catch (e) {
    failure(e);
  } finally {
    seal(false);
  }
}
$("submit").onclick = run;
document.onkeydown = (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") run();
};
language();
