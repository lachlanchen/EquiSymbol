"use strict";

// A document belongs to a single local tab. No history or file data in web storage.
const $ = (key) => document.getElementById(key);
let zh =
  document.documentElement.lang === "zh" ||
  navigator.language.toLowerCase().startsWith("zh");
const t = (en, cn) => (zh ? cn : en);
const live = {
  doc: null,
  busy: false,
  ready: false,
  reply: null,
  urls: new Map(),
  opts: null,
  until: 0,
  handle: "",
  last: null,
  clock: null,
};
const byte = new TextEncoder();
const MiB = 1024 * 1024;
const sig = (s) => s.startsWith("eqglyph\x01");

function node(tag, text, cls) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

function fail(code) {
  const e = new Error(code);
  e.kind = code;
  throw e;
}

function renderError(err) {
  const words = {
    expired: t(
      "The file has expired. Submit the question again to reload it.",
      "会话已到期。请再次提交，重新打开文档。",
    ),
    input: t(
      "Check the document, question and page range. Try fewer pages or clearer print.",
      "请检查文件、问题和页码。可缩小范围，或使用更清晰的印刷内容。",
    ),
    size: t(
      "Choose a smaller file. PDFs allow 256 MiB and pictures 32 MiB.",
      "请选用较小的文件。PDF 上限 256 MiB，图片上限 32 MiB。",
    ),
    empty: t(
      "Choose a document and enter a question.",
      "请选择文档并输入问题。",
    ),
    ids: t(
      "Use a JSON array of nonnegative native symbol IDs.",
      "请使用由非负整数构成的 JSON 编号数组。",
    ),
    length: t(
      "Keep the question short and pasted text within 8,192 characters.",
      "请用简短问题，粘贴的资料最多为 8,192 个字符。",
    ),
    text: t(
      "Use plain UTF-8 text for a text document.",
      "请使用 UTF-8 纯文本。",
    ),
    type: t(
      "Use a single picture, text or EQG for the question. A PDF belongs on the document side.",
      "请用单张图片、文字或 EQG 提问。PDF 放在资料一侧。",
    ),
    busy: t(
      "The local reader is in use. Try again after the other request finishes.",
      "本地模型正在使用中。请等待另一请求完成。",
    ),
    verify: t(
      "The returned files could not be verified. The result has been withheld.",
      "无法校验返回文件。已隐藏这一结果。",
    ),
    reader: t(
      "The reader could not finish. Try a smaller range or a shorter question.",
      "模型未能完成。请缩小页码范围或使用更简短的问题。",
    ),
    offline: t(
      "Can't reach the local reader. Check the service and reload.",
      "无法连接本地模型，请检查服务并刷新。",
    ),
  };
  $("alert").hidden = false;
  $("alert").textContent = words[err.kind] || words.offline;
}

function release() {
  for (const url of live.urls.values()) URL.revokeObjectURL(url);
  live.urls.clear();
  live.reply = live.last = null;
  $("output").hidden = true;
  for (const place of ["answers", "readings", "marks"])
    $(place).replaceChildren();
}
function unbind() {
  live.handle = "";
  live.until = 0;
  $("reuse").textContent = "";
}
function editSource() {
  unbind();
  release();
  $("alert").hidden = true;
  $("notice").textContent = "";
}
function fields() {
  const src = $("srcMode").value,
    kind = $("qMode").value;
  $("source").hidden = src === "file";
  $("drop").hidden = src !== "file";
  $("sourceLabel").htmlFor = src === "file" ? "paper" : "source";
  $("source").placeholder =
    src === "ids"
      ? "[…]"
      : t(
          "Paste the passage, keeping its line breaks.",
          "粘贴英文资料，保留原文分行。",
        );
  if (live.doc) $("filename").textContent = live.doc.name;
  $("limits").hidden =
    src !== "file" ||
    !live.doc ||
    !(live.doc.type === "application/pdf" || /\.pdf$/i.test(live.doc.name));
  $("last").placeholder = t("End", "末页");
  $("qLabel").htmlFor = kind === "file" ? "qFile" : "query";
  $("qFile").hidden = kind !== "file";
  $("query").hidden = kind === "file";
  $("query").placeholder =
    kind === "ids"
      ? "[…]"
      : t(
          "What would you like to find in this document?",
          "想在资料里找什么？请用英文提问。",
        );
}
function translate() {
  document.documentElement.lang = zh ? "zh" : "en";
  document.title = t("Read a paper · EquiSymbol", "阅论文 · EquiSymbol");
  $("lang").textContent = zh ? "English" : "中文";
  for (const x of document.querySelectorAll("[data-zh]")) {
    x.dataset.en ||= x.textContent;
    x.textContent = zh ? x.dataset.zh : x.dataset.en;
  }
  fields();
  if (live.ready) {
    $("local").textContent = live.opts.about.writer
      ? t("Local · GPU", "本地 · GPU")
      : t("Local · CPU", "本地 · CPU");
    $("local").classList.add("ready");
    $("aux").hidden = !live.opts.papers.writer;
    $("books").hidden = !live.opts.books?.length;
  }
  if (live.reply) show(live.reply);
  update();
}

function readFile(base) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result.split(",")[1]);
    r.onerror = () => reject(Object.assign(new Error(), { kind: "input" }));
    r.readAsDataURL(base);
  });
}
function plain(txt) {
  if (!txt.trim()) fail("empty");
  if (Array.from(txt).length > 8192 || txt.includes("\x00")) fail("length");
  return { kind: "text", value: txt };
}
async function pack(mode, source, photo, documentSide) {
  if (mode === "text") return plain(source);
  if (mode === "ids") {
    let ids;
    try {
      ids = JSON.parse(source);
    } catch {
      fail("ids");
    }
    if (
      !Array.isArray(ids) ||
      !ids.length ||
      ids.length > 8192 ||
      !ids.every((n) => Number.isSafeInteger(n) && n >= 0 && n < 2 ** 31)
    )
      fail("ids");
    return { kind: "ids", value: ids };
  }
  if (!photo || !photo.size) fail("empty");
  if (photo.size > 256 * MiB) fail("size");
  const head = await photo.slice(0, 9).text();
  if (head.startsWith("%PDF-")) {
    if (!documentSide) fail("type");
    return photo;
  }
  if (photo.size > 32 * MiB) fail("size");
  if (/\.(txt|md)$/i.test(photo.name)) {
    if (photo.size > 4 * 8192 + 3) fail("length");
    let value;
    try {
      value = new TextDecoder("utf-8", { fatal: true }).decode(
        await photo.arrayBuffer(),
      );
    } catch {
      fail("text");
    }
    return plain(value);
  }
  return { kind: sig(head) ? "eqg" : "photo", value: await readFile(photo) };
}

function bookData(message, file) {
  const bytes = byte.encode(JSON.stringify(message));
  const prefix = new DataView(new ArrayBuffer(4));
  prefix.setUint32(0, bytes.byteLength, false);
  return new Blob([prefix, bytes, file], { type: "application/octet-stream" });
}
async function askLocal(path, body, pdf) {
  const raw = pdf ? bookData(body, pdf) : JSON.stringify(body);
  const res = await fetch(path, {
    method: "POST",
    headers: {
      "Content-Type": pdf ? "application/octet-stream" : "application/json",
    },
    body: raw,
    cache: "no-store",
    credentials: "omit",
  });
  const result = await res.json();
  if (!res.ok || result.error) fail(result.error || "input");
  return result;
}

function owned(key) {
  return /^(?:[a-zA-Z0-9][a-zA-Z0-9_-]{0,95})\.(png|eqg)$/.test(key);
}
async function verify(res) {
  const r = res.record;
  if (
    r?.format !== "EquiSymbol/Article/1" ||
    r.method !== "match" ||
    r.reader !== live.opts.papers.reader ||
    r.model !== live.opts.papers.index ||
    !r.hits?.length ||
    r.hits.length > 5 ||
    !/^[a-f0-9]{64}$/.test(res.continuation)
  )
    fail("verify");
  const names = Object.keys(res.files);
  if (names.length !== Object.keys(r.hashes).length || !names.length)
    fail("verify");
  const files = new Map();
  for (const k of names) {
    if (!owned(k)) fail("verify");
    const binary = atob(res.files[k]);
    if (
      !(k.endsWith(".eqg")
        ? sig(binary)
        : binary.startsWith("\x89PNG\r\n\x1a\n"))
    )
      fail("verify");
    const data = new Uint8Array(binary.length);
    for (let i = 0; i < data.length; i++) data[i] = binary.charCodeAt(i);
    const hash = await crypto.subtle.digest("SHA-256", data);
    const actual = Array.from(new Uint8Array(hash), (b) =>
      b.toString(16).padStart(2, "0"),
    ).join("");
    if (actual !== r.hashes[k]) fail("verify");
    files.set(
      k,
      new Blob([data], {
        type: k.endsWith(".png") ? "image/png" : "application/octet-stream",
      }),
    );
    delete res.files[k];
  }
  function check(field, prefix) {
    for (const ext of ["eqg", "png"])
      if (field[ext] != null && field[ext] !== r.hashes[prefix + "." + ext])
        fail("verify");
    if (!field.eqg || !files.has(prefix + ".eqg")) fail("verify");
  }
  check(r.question, "question");
  r.hits.forEach((hit, i) => {
    if (hit.rank !== i + 1) fail("verify");
    check(hit.reading, "result-" + hit.rank);
  });
  if (r.reply) {
    check(r.reply.proposed, "answer");
    check(r.reply.original, "original");
  }
  if (r.companion) {
    for (const key of ["decisions.eqg", "written.eqg", "written.png"])
      if (
        !files.has("writer-" + key) ||
        r.companion.sha256[key] !== r.hashes["writer-" + key]
      )
        fail("verify");
  }
  files.set(
    "reading.json",
    new Blob([JSON.stringify(r, null, 2)], { type: "application/json" }),
  );
  return files;
}

function link(key, title) {
  const a = node("a", title);
  a.href = live.urls.get(key);
  a.download = key;
  return a;
}

function proof(key, alt, cls) {
  const view = node("figure", undefined, cls);
  const a = node("a");
  a.href = live.urls.get(key);
  a.rel = "noopener noreferrer";
  a.target = "_blank";
  a.title = t("View full size", "查看原图");
  const img = node("img");
  img.src = a.href;
  img.alt = alt;
  a.append(img);
  view.append(a);
  return view;
}
function addTools(container, keys) {
  const actions = node("div", undefined, "tools");
  for (const [k, title] of keys)
    if (live.urls.has(k)) actions.append(link(k, title));
  if (actions.childElementCount) container.append(actions);
  return actions;
}

function disclosure(title) {
  const element = node("details");
  element.append(node("summary", title));
  return element;
}
function displayTrace(anchor, title, readout, base, open = false) {
  const detail = disclosure(title);
  detail.open = open;
  const raw = readout.text;
  detail.append(
    node(
      "p",
      raw === null
        ? t(
            "Includes marks with no verified text. Open the image or reuse the glyph file.",
            "字形流中含有无法对应文字的图形，可查看图片或导出字形。",
          )
        : raw,
      "recognition",
    ),
  );
  if (readout.missing)
    detail.append(
      node(
        "small",
        t("Unassigned marks", "未知字形") + " · " + readout.missing,
      ),
    );
  const items = [
    [base + ".eqg", t("Glyphs", "字形") + " · EQG"],
    [base + ".png", t("Image", "图片") + " · PNG"],
  ];
  if (readout.symbols?.length && !readout.missing) {
    const key = base + "-ids.json";
    if (!live.urls.has(key))
      live.urls.set(
        key,
        URL.createObjectURL(
          new Blob([JSON.stringify(readout.symbols)], {
            type: "application/json",
          }),
        ),
      );
    items.push([key, t("Native IDs", "编号") + " · JSON"]);
  }
  addTools(detail, items);
  anchor.append(detail);
}

function response(rec) {
  const host = $("answers");
  host.replaceChildren();
  if (rec.companion) {
    const aux = node("section", undefined, "answer alt");
    const view = rec.companion.answer;
    aux.append(
      node("h3", t("Local Qwen · experimental", "本地千问 · 实验功能")),
    );
    aux.append(
      node("p", view.text ?? t("Open the glyph stream.", "请查看字形流。")),
    );
    if (!view.valid)
      aux.append(
        node(
          "p",
          t(
            "Incomplete reply. Check the stopping record.",
            "回答不完整，请核对终止状态。",
          ),
          "warning",
        ),
      );
    aux.append(
      node(
        "small",
        t(
          "Check the highlighted passages. The writer can give a plausible answer even when the selected pages miss the evidence.",
          "请核对高亮的段落。选中的页面可能缺少依据，即使回答听起来很合理。",
        ),
      ),
    );
    const folded = disclosure(
      t("Written glyphs", "查看输出字形") + " · " + view.stop,
    );
    folded.append(
      proof("writer-written.png", t("Companion output", "千问写出的内容")),
    );
    addTools(folded, [
      ["writer-written.eqg", t("Glyphs", "字形") + " · EQG"],
      ["writer-decisions.eqg", t("Decisions", "原始输出") + " · EQG"],
    ]);
    aux.append(folded);
    host.append(aux);
  }
  const answer = node("section", undefined, "answer");
  if (!rec.reply) {
    answer.append(node("h3", t("No short answer", "未获得简短回答")));
    answer.append(
      node(
        "small",
        t(
          "Read the passages below. You can also ask about another passage.",
          "请查看下列段落，或改用其他段落尝试回答。",
        ),
      ),
    );
    host.append(answer);
    return;
  }
  const item = rec.reply;
  const quote = item.source === "quote";
  answer.append(
    node(
      "h3",
      t("Tentative reading", "候选答案") +
        " · " +
        (quote
          ? t("passage ", "取自段落 ") + item.rank
          : t("learned choice", "模型选词")),
    ),
  );
  const ink = item.proposed.text;
  if (ink !== null) answer.append(node("p", ink));
  if (live.urls.has("answer.png"))
    answer.append(proof("answer.png", t("Printed answer", "答案字形"), "ink"));
  answer.append(
    node(
      "small",
      quote
        ? t(
            "The highlighted shapes are the source. Interpretations can be wrong.",
            "原文中所选字形已标出。识别和理解都可能有误。",
          )
        : t(
            "The model selected a learned answer. It did not find a quotation.",
            "模型选择了已学过的答案，没有从原文中摘录。",
          ),
    ),
  );
  if (quote && live.urls.has("original.png")) {
    const details = disclosure(
      t("Compare the original shapes", "对照原始字形"),
    );
    details.append(
      proof(
        "original.png",
        t("Original ink before interpretation", "解读前的原始字形"),
      ),
    );
    addTools(details, [
      ["original.eqg", t("Original glyphs", "原始字形") + " · EQG"],
    ]);
    answer.append(details);
  }
  displayTrace(
    answer,
    t("Use this reading again", "导出候选答案"),
    item.proposed,
    "answer",
  );
  host.append(answer);
}

function hitCard(hit, selected) {
  const section = node(
    "article",
    undefined,
    "result" + (selected ? " picked" : ""),
  );
  section.id = "hit-" + hit.rank;
  const title = t("Passage ", "段落 ") + hit.rank;
  const location =
    hit.page == null
      ? t("Section ", "分段 ") + (hit.field + 1)
      : t("Page ", "页码 ") + hit.page;
  const meta = node("div", undefined, "metadata");
  meta.append(node("h3", title + "  ·  " + location));
  if (selected)
    meta.append(
      node("small", t("Used for the short answer", "已用于生成简答")),
    );
  section.append(meta);
  const position = "position-" + hit.rank + ".png";
  const k = "result-" + hit.rank;
  const isQuote = selected && live.urls.has("evidence.png");
  const main = node(
    "div",
    undefined,
    live.urls.has(position) ? "reading" : "reading solo",
  );
  const passage = node("div", undefined, "passage");
  if (isQuote || live.urls.has(k + ".png")) {
    const picture = proof(
      isQuote ? "evidence.png" : k + ".png",
      title + " · " + location,
    );
    if (isQuote)
      picture.append(
        node(
          "figcaption",
          t("Selected ink within this passage", "本段中选取的字形"),
        ),
      );
    passage.append(picture);
  }
  displayTrace(
    passage,
    t("Proposed reading and glyphs", "识别结果和字形"),
    hit.reading,
    k,
    !live.urls.has(k + ".png"),
  );
  main.append(passage);
  if (live.urls.has(position)) {
    const map = proof(position, location, "map");
    map.append(node("figcaption", t("Position on page", "页内位置")));
    main.append(map);
  }
  section.append(main);
  const exports = addTools(
    section,
    [
      [position, t("Page map", "本页定位") + " · PNG"],
      [
        "evidence.png",
        isQuote ? t("Selected region", "选中区域") + " · PNG" : "",
      ],
    ].filter((a) => a[1]),
  );
  if (!selected) {
    const use = node("button", t("Try this passage", "改用这一段"));
    use.type = "button";
    use.dataset.rank = hit.rank;
    use.addEventListener("click", () => send(hit.rank, true));
    exports.prepend(use);
    if (!exports.isConnected) section.append(exports);
  }
  return section;
}

function show(data) {
  const rec = data.record;
  $("output").hidden = false;
  const d = rec.document,
    n = d.sheets.length;
  const info = [];
  if (n)
    info.push(zh ? "共 " + n + " 页" : n + " " + (n === 1 ? "page" : "pages"));
  info.push(d.fields + t(" regions", " 个区域"));
  if (d.lost) info.push(d.lost + t(" unreadable", " 区域未识别"));
  if (data.reused) info.push(t("Index reused", "沿用索引"));
  else
    info.push(
      t("Index ", "建索引 ") + data.processing.open_s.toFixed(1) + " s",
    );
  info.push(
    t("Question ", "提问 ") + data.processing.query_s.toFixed(2) + " s",
  );
  $("stats").textContent = info.join(" · ");
  $("observed").textContent =
    t("Question as read", "读取的问题") +
    " · " +
    (rec.question.text ??
      t("See the original glyphs below", "请查看下方原始字形"));
  response(rec);
  const cards = $("readings");
  cards.replaceChildren();
  for (const hit of rec.hits)
    cards.append(hitCard(hit, rec.reply?.rank === hit.rank));
  const files = $("marks");
  files.replaceChildren();
  displayTrace(
    files,
    t("Question as read", "模型读取的问题"),
    rec.question,
    "question",
  );
  const proofbox = disclosure(
    t("Reading record and model identifiers", "阅读记录与模型标识"),
  );
  for (const [label, id] of [
    [t("Line camera", "行识别"), d.optics?.weights],
    [t("Index", "检索"), rec.model],
    [t("Answer reader", "答案"), rec.reader],
  ]) {
    if (id) proofbox.append(node("code", label + "  " + id));
  }
  addTools(proofbox, [
    ["reading.json", t("Reading record", "阅读记录") + " · JSON"],
  ]);
  files.append(proofbox);
}

function available() {
  return !!live.handle && Date.now() < live.until;
}
function update() {
  if (!live.busy) {
    $("reuse").textContent = !available()
      ? live.reply
        ? t(
            "The index expired. The next question will reopen this document.",
            "索引已过期。再次提问时将重新打开资料。",
          )
        : ""
      : t("Ready for another question", "可继续提问") +
        " · " +
        Math.ceil((live.until - Date.now()) / 1000) +
        " s";
  }
  for (const b of document.querySelectorAll("[data-rank]"))
    b.disabled = live.busy;
}
function busy(on) {
  live.busy = on;
  $("controls").disabled = on || !live.ready;
  $("lang").disabled = on;
  $("form").setAttribute("aria-busy", String(on));
  update();
}

async function send(rank = 1, pick = false) {
  if (!live.ready || live.busy) return;
  let slow = false;
  const reuse = available();
  busy(true);
  $("alert").hidden = true;
  $("notice").textContent = t("Preparing…", "准备中…");
  try {
    const question = pick
      ? live.last
      : await pack(
          $("qMode").value,
          $("query").value,
          $("qFile").files[0],
          false,
        );
    if (!question) fail("empty");
    const compose = !pick && !$("aux").hidden && $("compose").checked;
    const item = { room: "papers", question, rank, answer: true, compose };
    let pdf;
    if (reuse) item.continuation = live.handle;
    else {
      const src = await pack(
        $("srcMode").value,
        $("source").value,
        live.doc,
        true,
      );
      if (src instanceof Blob) {
        pdf = src;
        const first = $("first").valueAsNumber;
        const last = $("last").valueAsNumber;
        if (!Number.isNaN(first)) item.first = first;
        if (!Number.isNaN(last)) item.last = last;
        if (item.first && item.last && item.first > item.last) fail("input");
      } else item.page = src;
    }
    const began = performance.now();
    slow = true;
    const clock = () => {
      const description = reuse
        ? t("Reading", "阅读中")
        : t("Indexing and reading", "正在建立索引并阅读");
      $("notice").textContent =
        description +
        " · " +
        Math.floor((performance.now() - began) / 1000) +
        " s";
    };
    clock();
    live.clock = setInterval(clock, 1000);
    const response = await askLocal(pdf ? "/book" : "/read", item, pdf);
    const assets = await verify(response);
    release();
    for (const [name, value] of assets)
      live.urls.set(name, URL.createObjectURL(value));
    live.handle = response.continuation;
    live.until = Date.now() + response.seconds * 1000;
    live.last = question;
    live.reply = response;
    show(response);
    $("heading").focus({ preventScroll: true });
    $("heading").scrollIntoView({ block: "start" });
  } catch (err) {
    if (slow && err.kind !== "busy") {
      unbind();
      if (!pick) release();
    }
    renderError(err);
  } finally {
    clearInterval(live.clock);
    $("notice").textContent = "";
    busy(false);
  }
}

function chooseFile(file) {
  editSource();
  live.doc = file || null;
  $("filename").textContent =
    file?.name || t("Choose or drop a file", "选择或拖入文件");
  $("first").value = $("last").value = "";
  fields();
}
async function forget() {
  if (live.busy) return;
  busy(true);
  $("form").reset();
  chooseFile(null);
  $("qFile").value = "";
  $("paper").value = "";
  $("notice").textContent = "";
  try {
    await askLocal("/forget", {});
  } catch (err) {
    renderError(err);
  } finally {
    busy(false);
  }
}
$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  send();
});
$("clear").addEventListener("click", forget);
$("paper").addEventListener("change", () => chooseFile($("paper").files[0]));
$("drop").addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!live.busy) $("drop").classList.add("over");
});
$("drop").addEventListener("dragleave", () =>
  $("drop").classList.remove("over"),
);
$("drop").addEventListener("drop", (event) => {
  event.preventDefault();
  $("drop").classList.remove("over");
  if (!live.ready || live.busy) return;
  if (event.dataTransfer.files.length !== 1) {
    renderError({ kind: "input" });
    return;
  }
  $("paper").value = "";
  chooseFile(event.dataTransfer.files[0]);
});
for (const id of ["first", "last", "source"])
  $(id).addEventListener("input", editSource);
$("srcMode").addEventListener("change", () => {
  editSource();
  fields();
});
$("qMode").addEventListener("change", fields);
$("lang").addEventListener("click", () => {
  zh = !zh;
  $("alert").hidden = true;
  translate();
});
$("query").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("form").requestSubmit();
  }
});
async function ready() {
  translate();
  const c = await fetch("/room", { cache: "no-store" });
  if (!c.ok) fail("offline");
  live.opts = await c.json();
  if (!live.opts.papers || !window.crypto?.subtle) fail("offline");
  live.ready = true;
  translate();
  busy(false);
  setInterval(update, 1000);
}
ready().catch(renderError);
