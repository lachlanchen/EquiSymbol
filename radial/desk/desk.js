"use strict";

const byId = (id) => document.getElementById(id),
  $ = byId,
  all = (sel) => [...document.querySelectorAll(sel)];
const visible = (id, yes) => ($(id).hidden = !yes),
  txt = (id, value) => ($(id).textContent = value ?? "");
const el = (tag, s = "", cls = "") => {
  const e = document.createElement(tag);
  e.textContent = s;
  if (cls) e.className = cls;
  return e;
};
let english = localStorage.getItem("eq-language") === "en";
const t = (zh, en) => (english ? en : zh);
const num = (value) => Number(value).toLocaleString(english ? "en" : "zh-Hans"),
  million = (n) => (n / 1e6).toFixed(1) + "M";
const picData = (data) => "data:image/png;base64," + data;
function bytes64(s) {
  return Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
}
function download(data, name, type = "application/octet-stream") {
  const a = el("a"),
    u = URL.createObjectURL(new Blob([data], { type }));
  a.download = name;
  a.href = u;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(u), 5000);
}
const download64 = (value, name, type) => download(bytes64(value), name, type);
const asFile = (obj) => ({ eqg: obj.eqg });
const display = (id, data) => ($(id).textContent = JSON.stringify(data, null, 2));
const translate = () => {
  for (const e of all("[data-en]")) {
    if (e.dataset.zh === undefined) e.dataset.zh = e.textContent;
    e.textContent = t(e.dataset.zh, e.dataset.en);
  }
  document.documentElement.lang = t("zh-Hans", "en");
  document.title = t("EquiSymbol · 字形工作台", "EquiSymbol · Glyph workspace");
  txt("locale", t("English", "中文"));
  $("newText").placeholder = t("文字", "Text");
  $("entry").placeholder = t("输入一个字、单词或词缀", "Character, word or affix");
};
let busyGenerating = false;
let model = null,
  volume = null,
  source = null,
  scanAsk = null,
  input = null,
  result = null,
  busy = false;
let chat = [],
  tab = "read",
  currentReference,
  sampleNumber = 0;
function alertMessage(msg) {
  visible("alert", Boolean(msg));
  txt("alert", msg);
  if (msg && $("editor").open) txt("editorHelp", msg);
}
function button(s, fn, cls = "") {
  const e = el("button", s, cls);
  e.type = "button";
  e.onclick = fn;
  return e;
}
function initTab(key) {
  tab = key;
  for (const v of all("[data-tab]")) {
    const name = v.dataset.tab;
    if (name === key) v.setAttribute("aria-current", "page");
    else v.removeAttribute("aria-current");
    visible(name, name === key);
  }
  if (key === "train") refresh();
  if (key === "library") $("entry").focus();
}
for (const e of all("[data-tab]")) e.onclick = () => initTab(e.dataset.tab);
const route = () => $("route").value;
const passage = () => route() === "passage";
const typedPassage = () => passage() && !source && !!$("passageText").value.trim();
const hasPage = () => !!source || typedPassage();
const glyphChat = () => route() === "glyph-chat";
const numbers = () => glyphChat() && model?.desk.extensions?.glyph_chat?.arm === "handles";
const mixed = () => glyphChat() || ["mixed", "mixed-partner", "reference"].includes(route());
function cameraMode() {
  return !model?.desk?.sight || isPhoto() || route() === "partner" || route() === "context"
    ? "raw"
    : $("optics").value;
}
const isPhoto = () => ["full", "search"].includes(route());
const dialogue = () =>
  route() === "native" ? model.mode === "dialogue" : glyphChat() || ["assisted", "partner"].includes(route());
const labelCells = (meta) =>
  t(
    num(meta.cells) + " 格 · " + num(meta.objects.length) + " 格原图",
    num(meta.cells) + " cells · " + num(meta.objects.length) + " picture slots",
  );
let signs = null, chosen = -1, lastBank = null;
function bankTools(available) {
  for (const node of all("#inkBox button, #inkBox input")) node.disabled = !available;
  if (!available) return;
  const enabled = source && (source.image || (source.eqg && input?.cells === 1));
  $("inkCurrent").disabled = !enabled || signs?.slots.length >= 32;
  $("inkNew").disabled = signs?.slots.length >= 32;
  $("inkSource").disabled = !enabled;
  visible("inkBox", !!model.desk.extensions?.ink_index);
  visible("inkLimit", !!model.desk.extensions?.ink_index?.refusal);
}
function bankDisplay() {
  visible("inkUndo", lastBank);
  visible("inkSaved", signs);
  if (!signs) {
    for (const id of ["inkStored", "inkQuery", "inkOutput"]) $(id).replaceChildren();
    return;
  }
  const slots = signs.slots;
  const label = "#" + (chosen + 1) + " × " + slots[chosen];
  txt("inkStats", slots.length + "/32  ·  " + signs.bytes + t(" B 向量", " B visual keys") + "  ·  " + label);
  tiles("inkStored", signs.sample, (i) => {
    chosen = i;
    bankDisplay();
  }, chosen);
  const m = signs.result;
  visible("inkComparison", m);
  if (m) {
    tiles("inkQuery", signs.source, (i) => edit(signs.source, i));
    tiles("inkOutput", signs.answer, (i) => edit(signs.answer, i));
    const score = signs.law
      ? t("  ·  候选 ", "  ·  Candidate ") + signs.law.known_top.toFixed(3) +
        t("  ·  缺项 ", "  ·  Missing ") + signs.law.absent.toFixed(3)
      : m.winner ? t("  ·  组内 ", "  ·  Within set ") + m.winner.probability.toFixed(3) : "";
    const reasons = {
      blank: t("未检测到笔画。", "No strokes detected."),
      ambiguous: t("多项得分相同。", "Several shapes tied."),
      single_option: t("请再加一种字形以便比较。", "Add a second sign to compare."),
      no_cutoff: t("没有可用的置信门槛。", "No calibrated threshold is available."),
      low_confidence: t("匹配不确定。", "Uncertain match."),
      preserved: t("没有足够接近的字形。", "No close match."),
    };
    const title = m.accepted
      ? t("匹配样图 ", "Matched example ") + "#" + (m.winner.slot + 1)
      : (reasons[m.reason] || "") + t("保留输入原图。", " Kept the original.");
    txt("inkNote", title + score);
  }
  bankTools(model && !busy);
}
async function compareSigns(payload) {
  const may_be_missing = !!(model.desk.extensions?.ink_index?.refusal && $("inkUnknown").checked);
  const r = await stream({ op: "example-bank", bank: signs?.bank, ...payload, may_be_missing });
  if (r.event !== "examples") throw Error("Missing visual comparison");
  if (signs && r.bank !== signs.bank) lastBank = signs;
  signs = r;
  chosen = r.result?.accepted ? r.result.winner.slot : r.slots.length - 1;
  bankDisplay();
}
function useStream(wire, name) {
  return wrap(() => srcOpen(asFile(wire), name, "", true, wire));
}
function takeFiles(id, process) {
  $(id).onchange = () => {
    const files = Array.from($(id).files);
    $(id).value = "";
    if (files.length) wrap(() => process(files));
  };
}
takeFiles("inkAdd", async (files) => {
  if (files.length > 5) throw Error(t("每个字形至多五张图。", "Use up to five images of one sign."));
  return compareSigns({ examples: await Promise.all(files.map(loadBlob)) });
});
takeFiles("inkLoad", async ([f]) => compareSigns({ bank: await readFile(f) }));
takeFiles("inkAsk", async ([f]) => compareSigns({ query: await loadBlob(f) }));
$("inkNew").onclick = () => $("inkAdd").click();
$("inkImport").onclick = () => $("inkLoad").click();
$("inkMatch").onclick = () => $("inkAsk").click();
$("inkExport").onclick = () => download64(signs.bank, "signs.eqb");
$("inkOriginal").onclick = () => useStream(signs.source, t("原图", "Original sign"));
$("inkQueryFile").onclick = () => download64(signs.source.eqg, "source.eqg");
$("inkReturnFile").onclick = () => download64(signs.answer.eqg, "answer.eqg");
$("inkBack").onclick = () => useStream(signs.answer, t("对照输出", "Comparison output"));
$("inkStream").onclick = () => useStream(signs.sample, t("我的字形", "Personal glyphs"));
$("inkSource").onclick = () => wrap(() => compareSigns({ query: primary() }));
$("inkCurrent").onclick = () => wrap(() => compareSigns({ examples: [primary()] }));
$("inkRemove").onclick = () => wrap(async () => {
  if (signs.slots.length === 1) {
    lastBank = signs;
    signs = null;
    chosen = -1;
    bankDisplay();
    return;
  }
  const keep = signs.slots.map((_, i) => i).filter((i) => i !== chosen);
  return compareSigns({ keep });
});
$("inkUndo").onclick = () => {
  signs = lastBank;
  lastBank = null;
  chosen = signs.slots.length - 1;
  bankDisplay();
};
function controls() {
  const available = model && !busy,
    text = $("question").value.trim();
  for (const id of [
    "file",
    "qfile",
    "art",
    "route",
    "question",
    "inspect",
    "reset",
    "open",
    "entry",
    "findSubmit",
    "forget",
    "qfilePick",
    "closeVolume",
    "bookTerm",
    "bookFind",
    "bookPictures",
    "qfileName",
    "locale",
    "limit",
    "temp",
    "tools",
    "restart",
    "enableBias",
    "optics",
    "outlines",
    "signs",
    "biasStep",
    "increase",
    "occurrence",
    "markPolicy",
    "catalogue",
    "markFocus",
    "focusStep",
    "rawCuts",
  ]) {
    if ($(id)) $(id).disabled = !available;
  }
  for (const b of all(
    "#examples button, #hints button, #editor button:not(#closeEdit), #sources button,#citations button",
  ))
    b.disabled = !available;
  for (const b of all("#slotScores button, #painted button, #justImages, #inPictures button, .forms button"))
    b.disabled = !available;
  bankTools(available);
  visible("passageBox", passage());
  visible("passageLine", !source);
  $("passageText").disabled = $("pool").disabled = !available;
  if ($("intervalEdit")) $("intervalEdit").disabled = !available;
  if (passage()) visible("attachment", hasPage());
  $("inspect").disabled = !available || !(hasPage() || text);
  $("submit").disabled =
    !available ||
    !(source || text || (passage() && scanAsk)) ||
    (passage() && !(text || scanAsk)) ||
    (isPhoto() && !(source && (text || scanAsk))) ||
    (route() === "reference" && !!source && !(text || scanAsk)) ||
    (route() === "native" && model.mode === "continuation" && source && (text || scanAsk)) ||
    (route() === "context" && (!source || text || scanAsk));
  $("bookPrev").disabled = !available || !volume || !volume.data.n;
  $("bookNext").disabled = !available || !volume || volume.data.n + 1 >= volume.data.matches;
  $("copyOutput").disabled = !result?.output.cells || busy;
  $("outputPixels").disabled = !result?.output.cells || busy;
  $("inputPixels").disabled = !input?.cells || busy;
  $("outImage").disabled = !result?.output.cells || busy;
  $("download").disabled = !result || busy;
  $("inputFile").disabled = !input || busy;
  $("sendBack").disabled = !result?.output.cells || busy;
  $("restart").hidden = !dialogue() || !chat.length;
  $("edit").disabled = !input?.cells || busy;
  $("articleEdit").disabled = $("articleSave").disabled = busy || !result?.article;
  visible("spellingChoice", hasMarks());
  visible("writerChoice", hasChoice());
  $("writer").disabled = !available;
  visible("catalogueMode", catalogueAvailable());
  visible("weights", mixed() && !numbers() && !markPolicy());
  visible("printMode", model?.desk.sight && route() !== "partner" && !isPhoto() && route() !== "context");
  $("limit").closest("label").hidden = route() === "reference";
  $("temp").closest("label").hidden = mixed();
  $("tools").closest("label").hidden = mixed() && !glyphChat();
  for (const id of ["biasStep", "occurrence", "increase"])
    $(id).disabled = !mixed() || !available || !$("enableBias").checked;
  $("tools").disabled = !available || !dialogue() || route() === "partner";
  if (!busy && model)
    txt(
      "action",
      isPhoto() || passage()
        ? t("选取字形", "Select")
        : route() === "context"
          ? t("试读", "Read")
          : dialogue() || mixed()
            ? t("提问", "Ask")
            : t("续写", "Continue"),
    );
}
async function wrap(fn) {
  if (busy) return;
  busy = true;
  controls();
  alertMessage("");
  try {
    return await fn();
  } catch (e) {
    alertMessage(String(e.message || e));
  } finally {
    busy = false;
    busyGenerating = false;
    controls();
    $("answer").classList.remove("streaming");
  }
}
async function api(url, payload) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) {
    let error;
    try {
      error = (await r.json()).error;
    } catch {}
    throw Error(error || "HTTP " + r.status);
  }
  return r;
}
async function stream(payload, onEvent = () => {}) {
  if (payload.project_outlines == null && model?.desk?.outlines && ["generate", "inspect"].includes(payload.op))
    payload = { ...payload, project_outlines: $("outlines").value === "exact" };
  if (payload.keep_ink == null && model?.desk?.keep_ink != null && ["generate", "inspect"].includes(payload.op))
    payload = { ...payload, keep_ink: $("signs").value === "careful" };
  const r = await api("/api/glyph", { ...payload, bundle: model.bundle });
  const reader = r.body.getReader(),
    encoder = new TextDecoder();
  let stash = "",
    last = null;
  for (;;) {
    const q = await reader.read();
    stash += encoder.decode(q.value, { stream: !q.done });
    let p;
    while ((p = stash.indexOf("\n")) >= 0) {
      const chunk = JSON.parse(stash.slice(0, p));
      stash = stash.slice(p + 1);
      if (chunk.event === "error") throw Error(chunk.error);
      onEvent(chunk);
      last = chunk;
    }
    if (q.done) break;
  }
  if (stash || !last || (payload.op === "generate" && last.event !== "result"))
    throw Error(t("模型连接中断", "Incomplete response"));
  return last;
}
function readFile(file) {
  if (!file || !file.size || file.size > 13_500_000)
    throw Error(t("文件大小须在 1 B 至 13.5 MB 之间。", "Choose a file up to 13.5 MB."));
  return new Promise((yes, no) => {
    const r = new FileReader();
    r.onload = () => yes(r.result.split(",")[1]);
    r.onerror = () => no(Error("File read failed"));
    r.readAsDataURL(file);
  });
}
const isCodeFile = (f) => /\.eqg$/i.test(f.name);
async function loadBlob(file) {
  const data = await readFile(file);
  if (isCodeFile(file)) return { eqg: data };
  if (!file.type.startsWith("image/"))
    throw Error(t("请选图片或 .eqg 文件。", "Choose an image or .eqg file."));
  return { image: data };
}
function clearQuestion() {
  scanAsk = null;
  $("question").readOnly = false;
  visible("qfileName", false);
  $("qfile").value = "";
}
function clearInput() {
  input = null;
  visible("inputEmpty", true);
  visible("inputWire", false);
  $("inTiles").replaceChildren();
  $("rawIn").open = false;
}
function clearResult() {
  resetInkSheet();
  result = null;
  markRequest = markHistory = null;
  visible("edition", false);
  visible("painted", false);
  visible("intervalPanel", false);
  visible("rest", true);
  visible("produced", false);
  visible("outWire", false);
  visible("articleBar", false);
  visible("changedDrawings", false);
  txt("answer", "");
  txt("timing", model ? "SHA-256  " + model.fingerprint.slice(0, 13) : "");
  $("answer").classList.remove("streaming");
  $("citations").open = false;
  $("rawOut").open = false;
  txt("resultNotice", "");
  visible("resultNotice", false);
}
function reset() {
  if (busy) return;
  source = null;
  volume = null;
  $("passageText").value = "";
  clearQuestion();
  clearInput();
  clearResult();
  $("question").value = "";
  chat = [];
  alertMessage("");
  update();
  $("question").focus();
}
function sourceUI() {
  volumeUI();
  visible("sourceBlock", source);
  visible("examples", !source && !volume && !passage());
  visible("attachment", source && route() !== "context" && (isPhoto() || dialogue() || mixed()));
  if (source) {
    txt("fileLabel", source.name);
    txt(
      "srcSize",
      source.eqg
        ? t("字形文件", "Glyph file")
        : t("自动分割 · 点图查看", "Automatic reading · Open original"),
    );
    visible("fileIcon", source.eqg);
    visible("scanPreview", !source.eqg);
    if (source.eqg) $("scanPreview").removeAttribute("src");
    else $("scanPreview").src = source.url;
  }
  const q = $("question");
  const prefixOnly = route() === "native" && model.mode === "continuation";
  q.hidden = Boolean(source && (prefixOnly || route() === "context"));
  q.placeholder = source
    ? t("输入有关图片或材料的问题", "Ask about this image or passage")
    : prefixOnly
      ? t("写一个开头，或拖入一张图片", "Type a beginning or drop a picture")
      : isPhoto()
        ? t("拖入一页带字形图的书页，再输入问题", "Drop a chart and ask for one or more forms")
        : t("写下问题，也可以粘贴图片", "Ask a question or paste an image");
  q.rows = hasPage() ? 2 : 4;
  if (passage()) {
    $("passageText").placeholder = t("粘贴一段原文，也可以拖入图片或 .eqg 文件", "Paste a passage, or drop a scan or .eqg file");
    q.placeholder = t("问一个能从上文摘出答案的问题", "Ask a question that the passage answers");
  }
}
function modeText() {
  const options = {
    native:
      model.mode === "continuation"
        ? t(
            "基础模型续写输入内容。尚未训练对话。",
            "This base checkpoint continues a passage. Chat training is pending.",
          )
        : t(
            "自训模型读取字形和文字，回答可能有误。",
            "Our own language model reads the glyphs. Check factual claims.",
          ),
    reference: locating() && $("writer").value === "guided" ? t(
      "模型先读问题，查一次本地词条，再根据词条有几幅原图选择回答方式。可以查看或替换这些图，模型会重新作答。请核对字形和释读。",
      "The model makes one lookup, then uses the number of drawings to choose how to answer. Inspect or replace the drawings and ask again. Check the forms and readings.",
    ) : locating() ? t(
      "把要查的字词写进问题。模型选中一段字形，查一次本地词条，再用文字和原图回答。请核对释读和图序。",
      "Include the word in your question. The model picks a stretch of glyphs for one lookup and replies in words and drawings. Check their order and readings.",
    ) : t(
      "本地实验 · 模型先尝试查词，再写出文字与原图。下方列出它找到的资料，释读和图序可能有误。",
      "Local experiment. The model looks up a title, then writes with text and original drawings. Check its reading and the order against the sources.",
    ),
    passage: t(
      "从原文选取连续字形，保留未编码的图。原文和问题合计最多 960 格。没有原文时选出问题里的词。",
      "Select a passage of original glyphs, including uncoded drawings. Allow up to 960 marks in total. Leave the passage empty to select a subject from the question.",
    ),
    mixed: t(
      "用自训模型同时输出文字与原图。请附上有图形的字形流或书页。",
      "Write with the local model using actual picture words. Attach a mixed stream or page.",
    ),
    "glyph-chat": t(
      "打字或贴图。查词由千问选择词条，字形层从当前资料选取原图。请核对图序、拼音和出处。",
      "Type or paste an image. Qwen selects a title for lookup. Our glyph layer returns pictures from the source. Check their order, pronunciation and attribution.",
    ),
    "mixed-partner": t(
      "用自训视觉层与千问生成文字和原图。每张图可以直接成为输出。",
      "The trained visual adapter lets Qwen use your images as output words.",
    ),
    full: t(
      "拍下整页，输入问题。模型从书上选出原图。",
      "Ask for a form on a full chart. The answer contains original crops.",
    ),
    search: t(
      "同一个选图方法，使用第一轮问题训练的权重。",
      "The same picture decoder with the earlier question weights.",
    ),
    assisted: t(
      "本地字形流与资料库给千问提供证据，千问生成回答。",
      "EquiSymbol supplies glyphs and sources. Qwen generates the answer.",
    ),
    partner: t(
      "千问直接读原图和提问，不接入本地资料。",
      "Qwen reads the source directly with no local library.",
    ),
    context: t(
      "用前后文试读一个无编码的字形，原图保留。",
      "Infer a reading for one uncoded sign from its neighbours. The image stays intact.",
    ),
  };
  txt("modeHint", options[route()]);
}
function options() {
  visible("outlineMode", model?.desk?.outlines);
  visible("signMode", model?.desk?.keep_ink != null);
  const current = route();
  $("route").replaceChildren();
  const opt = (k, label) => $("route").add(new Option(label, k));
  opt(
    "native",
    model.mode === "continuation" ? t("本地续写", "Local continuation") : t("本地对话", "Local chat"),
  );
  if (model.desk.writers?.includes("glyph-chat"))
    opt("glyph-chat", t("字形对话 · 千问协作", "Glyph chat · Qwen"));
  if (model.desk.extensions?.passage)
    opt("passage", t("从原文摘答 · 字形", "Quote from a passage"));
  if (model.desk.writers?.includes("reference"))
    opt("reference", model.desk.extensions.excerpts
      ? t("字源引文 · 自研模型", "Illustrated quotations · EquiSymbol")
      : t("字源图解 · 本地实验", "Illustrated origins · Local trial"));
  if (model.desk.writers?.includes("mixed")) opt("mixed", t("本地 · 图文混写", "Local · Mixed writing"));
  if (model.desk.writers?.includes("mixed-partner"))
    opt("mixed-partner", t("字形 + 千问 · 混写", "Glyphs + Qwen · Mixed"));
  if (model.desk.partner) {
    opt("assisted", t("字形 + 千问", "Glyphs + Qwen"));
    opt("partner", t("仅千问", "Qwen alone"));
  }
  if (model.desk.books) {
    opt("full", t("书页选图", "Chart reader"));
    opt("search", t("书页选图 · 早期权重", "Chart reader · Earlier"));
  }
  if (model.desk.context) opt("context", t("上下文识字", "Context reader"));
  if ([...$("route").options].some((o) => o.value === current)) $("route").value = current;
  else $("route").value = "native";
}
function examples() {
  const e = $("examples");
  e.replaceChildren();
  const name = t("试一试", "Try");
  e.append(el("span", name));
  if (!isPhoto() && route() !== "context") {
    const samples =
      (route() === "reference" || glyphChat())
        ? [t("山的早期写法", "Early forms of 山"), t("水的字源", "Origin of 水")]
        : dialogue()
          ? [t("山字的演变", "Forms of 山"), t("词源", "Word origin")]
          : [t("汉字", "Chinese"), t("月亮", "Moon")];
    const prompts =
      (route() === "reference" || glyphChat())
        ? [
            t(
              "山怎么读？请展示甲骨文和金文的原图，并解释字源。",
              "How is 山 pronounced in Mandarin? Show its oracle bone and bronze forms and explain its origin.",
            ),
            t(
              "请解释水字的来历和读音，配上甲骨文和金文。",
              "Explain the origin of 水 and its Mandarin reading. Include the oracle bone form and the bronze form.",
            ),
          ]
        : dialogue()
          ? [
              t(
                "山字有哪些历史字形？请展示原图并说明出处。",
                "How was 山 written in earlier scripts? Show the original forms and name the sources.",
              ),
              t("telephone 这个词是怎么构成的？", "What is the origin of the word telephone?"),
            ]
          : ["汉字的演变经历了", "The moon shines at night and"];
    samples.forEach((s, i) =>
      e.append(
        button(s, () => {
          $("question").value = prompts[i];
          clearInput();
          controls();
          $("question").focus();
        }),
      ),
    );
  }
  if (model.desk.samples.length && !["context", "reference"].includes(route())) {
    e.append(button(t("本地书页", "Book scan"), () => openPlate()));
  }
  if (route() === "context")
    e.append(el("span", t("请从字形编辑器插入一张原图。", "Insert an image in a stream using Edit.")));
}
function update() {
  if (!model) return;
  modeText();
  sourceUI();
  examples();
  $("params").hidden = isPhoto() || passage() || route() === "context";
  const n = model.language;
  txt("slug", "LOCAL   /   " + million(n) + "   /   STEP " + num(model.step));
  txt(
    "modelInfo",
    t("当前权重", "Active weights") +
      "  " +
      model.fingerprint.slice(0, 13) +
      "  ·  " +
      t("数据留在本机", "Local processing") +
      "  ·  " +
      t("模型与字形模块", "Backbone and camera") +
      " " +
      million(
        model.parameters + model.desk.ink + Object.values(model.desk.selectors).reduce((a, b) => a + b, 0),
      ) +
      (model.desk.extensions?.glyph_chat?.text_only
        ? "  +  Qwen  " + (model.desk.extensions.glyph_chat.parameters.language / 1e9).toFixed(2) + "B"
        : model.desk.partner
        ? "  +  Qwen3-VL  " + (model.desk.partner.parameters / 1e9).toFixed(2) + "B"
        : ""),
  );
  visible("old", true);
  txt("liveText", t("本地运行", "Local model"));
  controls();
}
function fresh() {
  chat = [];
  clearResult();
  alertMessage("");
  update();
}
$("route").onchange = () => {
  if (glyphChat()) $("limit").value = "256";
  $("optics").value = mixed() || model?.desk?.extensions?.script ? "auto" : "raw";
  if (scanAsk) clearQuestion();
  $("enableBias").checked = false;
  if (source?.swap && !isPhoto() && !mixed()) {
    asSource(input);
    return;
  }
  if (source && (route() === "context" || (!dialogue() && !mixed() && !isPhoto() && !passage())))
    $("question").value = "";
  fresh();
};
$("restart").onclick = () => {
  fresh();
  $("question").value = "";
  if (!source) clearInput();
  controls();
  $("question").focus();
};
$("reset").onclick = reset;
$("passageText").oninput = () => {
  if (!typedPassage() && scanAsk) clearQuestion();
  clearInput();
  clearResult();
  controls();
};
$("pool").onchange = clearResult;
$("question").oninput = () => {
  if (passage()) clearResult();
  if (!source) clearInput();
  controls();
};
$("question").onkeydown = (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    if (!$("submit").disabled) $("submit").click();
  }
};
async function srcOpen(
  form,
  name,
  mime = "image/png",
  preserve = false,
  known = null,
  spelling = null,
  book = null,
) {
  volume = book;
  $("enableBias").checked = false;
  const old = $("question").value;
  if (isPhoto() && form.eqg) $("route").value = model.desk.partner ? "assisted" : "native";
  clearQuestion();
  clearInput();
  clearResult();
  chat = [];
  source = { ...form, spelling, name, url: form.image ? "data:" + mime + ";base64," + form.image : null };
  $("question").value = ((preserve && (dialogue() || mixed() || isPhoto())) || passage()) ? old : "";
  initTab("read");
  update();
  if (known && !model?.desk?.outlines)
    return showInput({
      items: known.items,
      cells: known.cells,
      known: known.known,
      objects: known.objects,
      unique: known.unique,
      addresses: known.addresses,
      word_bytes: known.word_bytes,
      fingerprint: known.fingerprint,
      text: known.text,
      eqg: known.eqg,
      sampled: known.sampled,
      preview: known.preview,
      kind: "folio",
    });
  const r = await stream({ op: "inspect", input: form, capture: cameraMode(), route: passage() ? "passage" : undefined });
  showInput(r.data);
}
async function openPlate() {
  return wrap(async () => {
    const url = model.desk.samples[sampleNumber++ % model.desk.samples.length];
    const data = await fetch(url);
    if (!data.ok) throw Error(t("无法打开书页", "Scan unavailable"));
    $("route").value = "full";
    await srcOpen(
      { image: await readFile(await data.blob()) },
      t("本机书页", "Local book scan") + " " + url.split("/").at(-1),
    );
    $("question").focus();
  });
}
function volumeUI() {
  visible("volume", volume);
  if (!volume) return;
  const b = volume.data;
  txt("volumeTitle", volume.name);
  txt(
    "bookPlace",
    (b.matches
      ? t(
          "第 " + (b.chapter + 1) + " 节 · 第 " + (b.position + 1) + " 段",
          "Section " + (b.chapter + 1) + " · Block " + (b.position + 1),
        ) +
        (b.sources
          ? t(" · 原图 " + b.sources.length + " 张", " · " + b.sources.length + " original picture(s)")
          : "")
      : t("没有匹配的段落", "No matching paragraphs")) +
      (b.skipped
        ? t(" · 跳过 " + b.skipped + " 段不支持的标记", " · " + b.skipped + " unsupported blocks")
        : ""),
  );
  txt("bookIndex", b.matches ? b.n + 1 + " / " + num(b.matches) : "0 / 0");
  $("bookTerm").placeholder = t("在书中找字或词", "Find text in this book");
}
async function turnBook(payload, name, term, pictures, start = 0) {
  const data = await stream({ op: "volume", epub: payload, term, pictures, start });
  const next = { payload, name, term, data };
  $("bookTerm").value = term;
  $("bookPictures").checked = data.pictures;
  if (!data.eqg) {
    volume = next;
    source = null;
    clearQuestion();
    clearInput();
    clearResult();
    chat = [];
    update();
    if (data.unavailable)
      alertMessage(t("本段无法完整读取。", "Cannot open this entire paragraph. ") + data.unavailable);
    return;
  }
  if (isPhoto() || route() === "partner")
    $("route").value =
      Array.from($("route").options).find((o) => o.value === "mixed")?.value ||
      (model.desk.partner ? "assisted" : "native");
  const label = t("书内字形流", "From EPUB") + " · " + (data.index + 1);
  await srcOpen({ eqg: data.eqg }, label, "", true, null, null, next);
}
function searchVolume(delta = 0) {
  return wrap(async () => {
    if (!volume) return;
    const { data, payload, name, term } = volume;
    await turnBook(
      payload,
      name,
      delta ? term : $("bookTerm").value,
      delta ? data.pictures : $("bookPictures").checked,
      delta ? data.n + delta : 0,
    );
  });
}
$("bookFind").onclick = () => searchVolume();
$("bookPrev").onclick = () => searchVolume(-1);
$("bookNext").onclick = () => searchVolume(1);
$("bookPictures").onchange = () => searchVolume();
$("bookTerm").onkeydown = (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    searchVolume();
  }
};
$("closeVolume").onclick = reset;

function upload(f) {
  if (!f) return;
  wrap(async () => {
    if (/\.epub$/i.test(f.name)) {
      await turnBook(await readFile(f), f.name, "", null);
      return;
    }
    if (/\.txt$/i.test(f.name)) {
      if (isPhoto()) $("route").value = model.desk.partner ? "assisted" : "native";
      if (f.size > 65536) throw Error("64 KB");
      source = null;
      volume = null;
      chat = [];
      clearInput();
      clearResult();
      clearQuestion();
      $("question").value = await f.text();
      update();
      return;
    }
    if (/\.html$/i.test(f.name)) {
      const r = await stream({ op: "open-ink-sheet", page: await readFile(f) });
      await srcOpen(asFile(r.data), f.name, "", true);
      if (input?.fingerprint !== r.data.fingerprint)
        throw Error(t("导入后字形有变化，请检查原图。", "The imported ink has changed."));
      return;
    }
    if (/\.eqv$/i.test(f.name)) {
      const imported = await stream({ op: "feature", eqv: await readFile(f) });
      await srcOpen(asFile(imported.value), f.name, "", true);
      if (input?.fingerprint === imported.value.fingerprint) {
        source.importedFeature = imported.feature;
        input.importedFeature = imported.feature;
        txt(
          "inField",
          t(
            "导入的字形 · 生成时仅采用原始像素 · 点选查看",
            "Imported feature · Only pixels used for generation · Select to inspect",
          ),
        );
        visible("inField", true);
      }
      return;
    }
    if (/\.eqh$/i.test(f.name)) {
      if (!model?.desk?.outlines)
        throw Error(t("请先装入字形索引。", "The outline inventory is unavailable."));
      const saved = await stream({ op: "unpack", eqh: await readFile(f) });
      await srcOpen({ eqg: saved.eqg }, f.name, "", true, null, saved);
      return;
    }
    const form = await loadBlob(f);
    await srcOpen(form, f.name, f.type, true);
  });
}
$("open").onclick = () => $("file").click();
$("file").onchange = (e) => {
  upload(e.target.files[0]);
  e.target.value = "";
};
$("forget").onclick = () => {
  source = null;
  volume = null;
  clearQuestion();
  clearInput();
  clearResult();
  chat = [];
  update();
};
$("qfilePick").onclick = () => $("qfile").click();
$("qfile").onchange = (e) => {
  const f = e.target.files[0];
  if (!f) return;
  wrap(async () => {
    scanAsk = await loadBlob(f);
    if (passage()) clearResult();
    $("question").value = "";
    $("question").readOnly = true;
    txt("qfileName", f.name + " ×");
    visible("qfileName", true);
  });
};
$("qfileName").onclick = () => {
  clearQuestion();
  controls();
};
$("showScan").onclick = () => (source.image ? viewer(source.name, source.image, source.url) : edit(input));
for (const ev of ["dragover", "dragenter", "dragleave", "drop"]) {
  $("drop").addEventListener(ev, (e) => {
    e.preventDefault();
    $("drop").classList.toggle("drag", ev === "dragover" || ev === "dragenter");
    if (ev === "drop") upload(e.dataTransfer.files[0]);
  });
}
document.addEventListener("paste", (e) => {
  if (tab !== "read" || busy || $("editor").open || $("viewer").open) return;
  const f = [...e.clipboardData.files].find((f) => f.type.startsWith("image/"));
  if (f) {
    e.preventDefault();
    upload(f);
  }
});
$("rawCuts").onclick = () => input?.untouched && download64(input.untouched, "raw.eqg");
$("enableBias").onchange = controls;
$("signs").onchange =
  $("outlines").onchange =
  $("optics").onchange =
    () => {
      clearInput();
      clearResult();
      controls();
      if (source && !$("inspect").disabled) $("inspect").click();
    };
function material() {
  return {
    capture: cameraMode(),
    route: passage() ? "passage" : undefined,
    pool: passage() ? $("pool").checked : undefined,
    input: primary(),
    values: source?.swap ? asFile(source.swap) : undefined,
  };
}
function primary() {
  if (typedPassage()) return { text: $("passageText").value };
  return source
    ? source.eqg
      ? { eqg: source.eqg }
      : { image: source.image }
    : { text: $("question").value };
}
$("inspect").onclick = () =>
  wrap(async () => {
    const probe = { op: "inspect", ...material() };
    if (source && model?.desk?.extensions?.ink_index?.uses.includes(route())) {
      const words = $("question").value;
      probe.route = route();
      probe.question = scanAsk || (words.trim() ? { text: words } : null);
      probe.references = $("tools").checked;
    }
    showInput((await stream(probe)).data);
  });
function tiles(id, wire, onPick, active = -1) {
  const list = $(id);
  list.replaceChildren();
  const labels = new Map((wire.book?.labels || []).map((x) => [x.index, x.whole]));
  const max = id === "editStrip" ? Math.min(256, wire.cells) : Math.min(96, wire.cells);
  const start = active < 0 ? 0 : Math.max(0, Math.min(active - 80, wire.cells - max));
  for (let i = start; i < start + max; i++) {
    const it = wire.items[i],
      value = it.text;
    const cell = button("", () => onPick(i), "tile" + (value == null ? " image" : ""));
    cell.title = "#" + (i + 1) + (it.box ? " · " + it.box.join(", ") : "");
    if (value != null) cell.textContent = value === "\n" ? "↵" : value === " " ? "␣" : value;
    else if (it.src) {
      const img = el("img");
      img.src = picData(it.src);
      img.alt = "G" + (i + 1);
      cell.append(img);
    } else cell.textContent = "G" + (i + 1);
    if (labels.get(i)) {
      cell.classList.add("withLabel");
      cell.append(el("small", labels.get(i)));
    }
    if (i === active) cell.classList.add("active");
    list.append(cell);
  }
  if (max < wire.cells)
    list.append(button("… " + num(wire.cells - max), () => onPick((start + max) % wire.cells), "chip"));
  if (active >= 0) list.querySelector(".active")?.scrollIntoView({ block: "nearest", inline: "center" });
}
$("justImages").onclick = () =>
  wrap(async () => {
    const v = await stream({ op: "pictures", input: asFile(input) });
    await srcOpen(asFile(v.data), t("原图字形流", "Image stream"), "", true, v.data);
  });
function forms(wire, id) {
  const dest = $(id);
  dest.replaceChildren();
  visible(id, model?.desk?.outlines && wire?.cells);
  if (dest.hidden) return;
  const rows = wire.outlines?.candidates ?? [];
  const ambiguous = rows.filter(([i, v]) => v.length > 1);
  if (rows.length) {
    const k = rows.length - ambiguous.length;
    dest.append(
      el(
        "span",
        t(
          "可唯一转写的扩展字形 " + k + " / " + rows.length,
          k + " / " + rows.length + " exact, unique readings",
        ),
        "note",
      ),
    );
    if (ambiguous.length) {
      const variants = ambiguous
        .slice(0, 12)
        .map(
          ([i, v]) =>
            "#" +
            (i + 1) +
            "  " +
            v
              .map((c) => c + " U+" + c.codePointAt(0).toString(16).toUpperCase().padStart(4, "0"))
              .join(" / "),
        )
        .join("\n");
      dest.append(
        el(
          "p",
          t(
            "多种编码共用一个字形，原图已保留。",
            "Multiple codes share the same glyph. The picture stays intact.",
          ),
        ),
      );
      dest.append(el("pre", variants + (ambiguous.length > 12 ? "\n…" : "")));
    }
  }
  const view = (mode) =>
    wrap(async () => {
      const data = await stream({ op: "outlines", input: asFile(wire), view: mode });
      const label =
        mode === "isolated" ? t("图像字形流", "Glyph images") : t("唯一读法", "Unique readings");
      await srcOpen(asFile(data.data), label, "", false, null);
    });
  const bar = el("div", "", "formTools");
  if (wire.items.some((item) => item.text?.trim()))
    bar.append(button(t("转为逐字图像", "Render as images"), () => view("isolated"), "inline"));
  if (wire.outlines?.unambiguous)
    bar.append(button(t("取唯一读法", "Use exact readings"), () => view("reading"), "inline"));
  const attached = id === "inForms" ? source?.spelling : null;
  if (attached) {
    dest.append(
      el(
        "p",
        t(
          "文件另存了作者的读法。这里显示的是原图，选择信息占 " + attached.info.choice_bits + " 位。",
          "The file also carries the author's reading. These are the pictures. Saved choices use " +
            attached.info.choice_bits +
            " bits.",
        ),
      ),
    );
    const use = button(
      t("采用保存的读法", "Apply saved spelling"),
      () =>
        wrap(() => srcOpen({ eqg: attached.spelling }, t("作者保存的读法", "Saved spelling"), "", true)),
      "inline",
    );
    use.dataset.action = "resolve";
    bar.append(use);
  } else {
    const save = button(
      t("字形与读法 .eqh", "Save shapes + spelling .eqh"),
      () =>
        wrap(async () => {
          const ans = await stream({ op: "spellings", input: asFile(wire) });
          download64(ans.eqh, id === "inForms" ? "input.eqh" : "answer.eqh");
          dest.querySelector(".savedBits")?.remove();
          const note = el(
            "span",
            t(
              "已打包逐字图像。读法选择占 " + ans.info.choice_bits + " 位，文件头和校验另计。",
              "Glyphs saved. Spelling choices use " +
                ans.info.choice_bits +
                " bits plus header and checksum.",
            ),
            "note savedBits",
          );
          dest.append(note);
        }),
      "inline",
    );
    save.dataset.action = "spellings";
    bar.append(save);
  }
  if (id === "inForms") {
    bar.append(
      button(
        t("导出图像流", "Export PNG"),
        () =>
          wrap(async () => {
            const reply = await stream({ op: "file", input: asFile(wire) });
            reply.pages.forEach((p, n) => download64(p, "glyphs-" + (n + 1) + ".png", "image/png"));
          }),
        "inline",
      ),
    );
  }
  dest.append(bar);
}

function inscriptionGuesses(wire) {
  const list = $("signRows");
  list.replaceChildren();
  const groups = wire.inscriptions ?? [];
  visible("inscriptions", groups.length > 0);
  txt("signCount", t("铭文候选读法", "Possible inscription readings") + " · " + num(groups.length));
  groups.forEach((item, index) => {
    const row = el("div", "", "spread details");
    const first = item.positions[0];
    const tap = button("", () => edit(wire, first), "tile image");
    tap.title = item.positions.map((j) => "#" + (j + 1)).join(" ");
    if (wire.items[first].src) {
      const im = el("img");
      im.alt = "#" + (first + 1);
      im.src = picData(wire.items[first].src);
      tap.append(im);
    } else tap.textContent = "#" + (first + 1);
    row.append(tap);
    const readings = el("strong", item.answers.map((v) => v.letter).join(" "));
    readings.title =
      t("与首选的对数分差", "Log score relative to first choice") +
      "\n" +
      item.answers.map((v) => v.letter + "  " + v.log_gap.toFixed(2)).join("\n");
    row.append(readings);
    row.append(el("span", num(item.distinct_windows) + t(" 处上下文", " contexts"), "note"));
    row.append(
      button(".eqg", () => download64(item.choices, "candidates-" + (index + 1) + ".eqg"), "inline"),
    );
    list.append(row);
  });
}
function pageLayers(wire) {
  const panel = $("paperLayers");
  panel.replaceChildren();
  const p = wire.facsimile;
  const raw = wire.source_ink;
  visible("paperLayers", Boolean(raw || p));
  if (!raw && !p) return;
  const use = (part, header, filename) => {
    const row = el("div", "", "formTools");
    row.append(
      el("strong", header),
      button(".eqg", () => download64(part.eqg, filename), "inline"),
      button(t("作为输入", "Use as input"), () => asSource(part, header), "inline"),
    );
    panel.append(row);
  };
  if (raw) {
    use(raw, t("整幅原图", "Full original"), "original.eqg");
    panel.append(
      el(
        "p",
        t(
          "读法可变。整幅字形连同留白和透明度一起保存。",
          "The reading can change. The full glyph retains margins and transparency.",
        ),
      ),
    );
    return;
  }
  const labels = {
    columns: t("竖排印本", "Vertical print"),
    rubbing: t("拓片", "Rubbing"),
    tablet: t("泥板", "Tablet"),
  };
  panel.append(el("strong", labels[p.kind] + " · " + p.count + t(" 格", " cells")));
  if (p.mode === "transcription") {
    panel.append(
      el(
        "p",
        p.columns +
          t(
            " 列，按模型推断的阅读顺序排列。字形流保留原始切片，下方另列试读。",
            " columns in estimated reading order. The glyph stream keeps the actual crops. A provisional reading follows.",
          ),
      ),
    );
    return;
  }
  if (!p.view) {
    panel.append(
      el(
        "p",
        t(
          "图形数量超过预览上限，原字形流可下载。",
          "Too many signs for a preview. Download the source stream.",
        ),
      ),
    );
    return;
  }
  const clay = p.mode === "neighbours";
  panel.append(
    el(
      "p",
      clay
        ? t(
            "上排是原图，下排是模型从训练图库选出的样字。编号属于图录，不代表读音。",
            "Source above, selected training exemplar below. The number is a catalogue address, not a translation.",
          )
        : t(
            "上排是拓片，下排是模型预测的笔画。缺笔和误读都可能发生。",
            "Originals above, predicted strokes below. Compare each position for missing or extra ink.",
          ),
    ),
  );
  const grid = el("div", "", "parallelInk");
  for (let i = 0; i < p.count; i++) {
    const column = el("div");
    column.append(el("small", "#" + (i + 1)));
    for (const [layer, name] of [
      [wire, t("原图", "Source")],
      [p.view, clay ? t("样字", "Example") : t("预测", "Prediction")],
    ]) {
      const b = button("", () => edit(layer, i), "tile image");
      b.title = name + " " + (i + 1);
      b.setAttribute("aria-label", b.title);
      const { src, text } = layer.items[i];
      if (src) {
        const g = el("img");
        g.alt = b.title;
        g.src = picData(src);
        b.append(g);
      } else b.textContent = text || "…";
      column.append(b);
    }
    if (clay) {
      const info = el("small", "№" + p.catalogue[i]);
      info.title = t("模型概率 ", "Model mass ") + (100 * p.mass[i]).toFixed(1) + "%";
      column.append(info);
    }
    grid.append(column);
  }
  panel.append(grid);
  use(
    p.view,
    clay ? t("图录样字", "Catalogue examples") : t("预测笔画", "Stroke predictions"),
    p.mode + ".eqg",
  );
}
function showInput(wire) {
  showFeatures("inField", wire);
  forms(wire, "inForms");
  inscriptionGuesses(wire);
  const gallery = $("inPictures");
  gallery.replaceChildren();
  visible(
    "imagesOnly",
    wire.objects.length > 0 &&
      wire.cells > wire.objects.length &&
      wire.objects.length <= 128 &&
      !wire.outlines?.cells,
  );
  if (!$("imagesOnly").hidden) {
    for (const [i] of wire.objects) {
      const crop = wire.items[i],
        cell = button("", () => edit(wire, i), "tile image withLabel");
      cell.title = "#" + (i + 1);
      if (crop.src) {
        const pic = el("img");
        pic.src = picData(crop.src);
        pic.alt = cell.title;
        cell.append(pic);
      }
      cell.append(el("small", cell.title));
      gallery.append(cell);
    }
  }
  if (source?.importedFeature && wire.cells === 1 && wire.items[0].digest === source.importedFeature.digest)
    wire.importedFeature = source.importedFeature;
  input = wire;
  visible("inputWire", true);
  visible("inputEmpty", false);
  if (source) txt("srcSize", labelCells(wire));
  txt("inSummary", labelCells(wire) + " · " + num(wire.addresses.length) + t(" 个地址", " addresses"));
  let problem = "";
  visible("rawCuts", Boolean(wire.untouched));
  if (wire.visual_index)
    problem = t("按原图查找，保留原始笔画。", "Visual search retains the original drawing.");
  else if (wire.sign_policy?.some((d) => !d.assigned))
    problem = t(
      "古文字的读法把握不足。图形仍在字形流里，没有指定文字。",
      "Uncertain historical sign. The drawing remains in the stream without an assigned character.",
    );
  else if (wire.intervention)
    problem = t(
      "图形已替换，图注仍取自原书。",
      "The drawings were edited. The printed captions are unchanged.",
    );
  else if (wire.outlines?.cells) problem = "";
  else if (wire.sight?.[0]) {
    let n = wire.sight[0].picture_positions.length;
    problem = t(
      "识字为模型估计，保留 " + n + " 张原图。可下载未投影的原始切片。",
      "Optical estimates with " + n + " original picture(s). Download raw cuts for comparison.",
    );
  } else if (wire.kind === "folio" && wire.objects.length && route() === "native")
    problem = t(
      "文字分支只在这些位置读到占位符，原图仍保存在字形流中。",
      "The text branch sees placeholders at picture slots. The stream retains the original pixels.",
    );
  visible("readWarning", problem);
  txt("readWarning", problem);
  let line = wire.estimate;
  if (wire.visual_index)
    line = line ? t("候选词条 · ", "Possible entry · ") + line : t("未确定词条。", "No reliable match.");
  else if (wire.sign_policy?.some((d) => !d.assigned && d.position === "input")) line = "";
  else if (wire.outlines?.cells) line = t("读入模型的字符", "Characters sent to the reader") + "\n" + line;
  else if (wire.book) line = t("模型推测的标题和时期", "Optical hypotheses") + "\n" + line;
  else if (line && (["camera", "columns"].includes(wire.kind) || wire.sign))
    line = t("试读", "Reading") + "\n" + line;
  else line = "";
  visible("recognition", line);
  txt("recognition", line);
  if (wire.outlines?.cells) {
    const dest = $("recognition");
    const unique = new Set(wire.outlines.candidates.filter(([i, v]) => v.length === 1).map(([i]) => i));
    const masked = wire.objects.length > unique.size;
    dest.replaceChildren(
      el(
        "div",
        masked
          ? t(
              "转写结果 · 绿框中的字形保留为图，文字分支只读到占位符",
              "Reading · Framed pictures enter the text branch as placeholders",
            )
          : t("读入模型的字符", "Characters sent to the reader"),
        "note",
      ),
    );
    const pictures = new Map(wire.objects);
    for (const [i, c] of Array.from(wire.estimate).entries()) {
      const item = wire.items[i];
      if (c === "\ufffc" && pictures.has(i) && !unique.has(i)) {
        const detail = el("span", "", "pendingGlyph");
        detail.title = t("仅有图像", "Picture only") + " · #" + (i + 1);
        if (item?.src) {
          const im = el("img");
          im.src = picData(item.src);
          im.alt = detail.title;
          detail.append(im);
        } else detail.textContent = "#" + (i + 1);
        dest.append(detail);
      } else dest.append(document.createTextNode(c));
    }
  }
  tiles("inTiles", wire, (i) => edit(wire, i));
  pageLayers(wire);
  $("rawIn").querySelector("pre").textContent = JSON.stringify(
    {
      sha256: wire.fingerprint,
      addresses: wire.addresses,
      variable: wire.objects,
      outlines: wire.outlines || undefined,
      bytes_per_word: wire.word_bytes,
      reading: wire.sign || undefined,
      sign_policy: wire.sign_policy || undefined,
      visual_index: wire.visual_index || undefined,
      sight: wire.sight || undefined,
      observation: wire.source_ink?.fingerprint,
      page: wire.facsimile && { ...wire.facsimile, view: wire.facsimile.view?.fingerprint },
    },
    null,
    2,
  );
  if (
    wire.book &&
    source &&
    (model.mode === "continuation" || !model.desk.partner) &&
    route() === "native" &&
    !busyGenerating
  ) {
    $("route").value = "full";
    update();
  }
  controls();
}
const textWaiting = () => t("模型正在读取…", "Reading the input…");
function showHistory() {
  const lane = $("conversation");
  lane.replaceChildren();
  for (const [q, a] of chat) {
    const turn = el("details");
    turn.append(el("summary", q), el("p", q), el("p", a));
    lane.append(turn);
  }
  lane.scrollTop = lane.scrollHeight;
}
function competition(r) {
  const tr = r.trace,
    steps = tr.steps;
  const show = r.thumbs?.length && steps?.length && steps[0].conditional?.length;
  visible("competition", show);
  if (!show) return;
  const slider = $("focusStep");
  slider.max = steps.length;
  slider.value =
    1 +
    Math.max(
      0,
      steps.findIndex((s) => tr.images.some((z) => s.action === z.id)),
    );
  slider.oninput = () => {
    const at = +slider.value - 1;
    const step = steps[at];
    const dest = $("slotScores");
    dest.replaceChildren();
    const unit = (v) => (100 * v).toFixed(1) + "%";
    txt(
      "stepCaption",
      t("第 " + (at + 1) + " 步 · 图形 ", "Step " + (at + 1) + " · Picture ") +
        unit(step.probability_image),
    );
    tr.occurrences.forEach((i, k) => {
      const id = tr.prompt[i],
        slot = tr.images.findIndex((v) => v.id === id),
        part = step.conditional[k];
      const b = button("", () => {
        $("params").open = true;
        $("enableBias").checked = true;
        $("biasStep").value = at + 1;
        $("occurrence").value = k + 1;
        controls();
        $("increase").focus();
      });
      if (step.action === id) b.classList.add("winner");
      b.title = tr.images[slot].sha;
      b.disabled = busy;
      const im = el("img");
      im.src = picData(r.thumbs[slot]);
      im.alt = "G" + (slot + 1);
      const p = el("meter");
      p.min = 0;
      p.max = 1;
      p.value = part;
      b.append(el("span", "#" + (k + 1)), im, p, el("span", unit(part)));
      dest.append(b);
    });
  };
  slider.oninput();
}
let paperFrame = null;
function resetInkSheet() {
  paperFrame = null;
  visible("sheetBar", false);
  visible("sheetInAnswer", false);
  visible("answer", true);
  $("pureInk").replaceChildren();
  $("sheetToggle").checked = false;
}
async function fetchInkSheet() {
  const paper = paperFrame;
  if (!paper) throw Error(t("没有输出", "No answer"));
  if (!paper.page) {
    const a = await stream({ op: "make-ink-sheet", eqg: paper.source.eqg });
    if (a.visual !== paper.source.fingerprint) throw Error("Changed ink");
    paper.page = a.page;
  }
  if (paperFrame !== paper) throw Error(t("回答已更新", "The reply changed"));
  return paper;
}
function inlineInk({ page, source }) {
  // Never parse HTML into this document, even for a response from the local process.
  const imgs = [...page.matchAll(/<image id="g\d+" width="\d+" height="\d+" href="(data:image\/png;base64,[A-Za-z0-9+/=]+)"\/>/g)];
  const frag = document.createDocumentFragment();
  const cells = /<svg aria-hidden="true" class="(letter|space|print|turn)" style="([^"]+)" viewBox="[^"]+"><use href="#g(\d+)"\/><\/svg>/g;
  let n = 0;
  for (const [, kind, sizes, idx] of page.matchAll(cells)) {
    const glyph = el("img");
    glyph.alt = "";
    glyph.src = imgs[Number(idx)][1];
    for (const s of sizes.split(";")) {
      const [prop, val] = s.split(":");
      if (/^--(?:w|h|l|r|cl|cr)$/.test(prop) && /^-?[0-9.]+(?:em|%)$/.test(val))
        glyph.style.setProperty(prop, val);
    }
    glyph.className = kind;
    frag.append(kind === "turn" ? el("br") : glyph);
    n++;
  }
  if (n !== source.cells || !page.includes(source.fingerprint))
    throw Error(t("字形页与原图不符", "Different glyph stream"));
  $("pureInk").replaceChildren(frag);
}
function setInkSheet(r) {
  const keep = $("sheetToggle").checked;
  resetInkSheet();
  if (!model?.desk?.extensions?.ink_sheet || !r.output?.cells) return;
  const pre = !!r.pre?.cells;
  paperFrame = { source: pre ? r.pre : r.output, page: r.pre?.paper };
  visible("sheetBar", true);
  txt("sheetLabel", pre ? t("只看转码前的字形", "Ink before decoding") : t("只看输出字形", "Read as images"));
  if (keep && paperFrame.page) {
    $("sheetToggle").checked = true;
    inlineInk(paperFrame);
    visible("answer", false);
    visible("sheetInAnswer", true);
  }
}
$("sheetToggle").onchange = () => wrap(async () => {
  const enabled = $("sheetToggle").checked;
  try {
    if (enabled) inlineInk(await fetchInkSheet());
    visible("answer", !enabled);
    visible("sheetInAnswer", enabled);
  } catch (e) {
    $("sheetToggle").checked = false;
    throw e;
  }
});
$("saveSheet").onclick = () => wrap(async () => {
  const { page } = await fetchInkSheet();
  download(page, "glyphs.html", "text/html;charset=utf-8");
});

function responseText(r) {
  const a = $("answer");
  a.replaceChildren();
  let run = "";
  function flush() {
    if (run) {
      a.append(document.createTextNode(run));
      run = "";
    }
  }
  r.output.items.forEach((item, i) => {
    if (item.text != null) {
      run += item.text;
      return;
    }
    flush();
    const b = button("", () => edit(r.output, i));
    b.setAttribute("aria-label", t("打开原始字形 ", "Open original glyph ") + (i + 1));
    if (item.src) {
      const im = el("img");
      im.src = picData(item.src);
      im.alt = "G" + (i + 1);
      b.append(im);
    } else b.textContent = "[G" + (i + 1) + "]";
    a.append(b);
  });
  flush();
}
let markRequest = null;
let markHistory = null;
const locating = () => route() === "reference" && ["subject", "guided"].includes($("writer").value);
const hasMarks = () => !locating() && model?.desk?.extensions?.visible_marks?.includes(route());
const hasChoice = () => route() === "reference" &&
  !!(model?.desk?.extensions?.compare_excerpts || model?.desk?.extensions?.locate_subject || model?.desk?.extensions?.consult_editor);
$("writer").onchange = () => fresh();
const markPolicy = () => (hasMarks() && $("markPolicy").value) || undefined;
const catalogueAvailable = () => !!(glyphChat() && markPolicy() && $("tools").checked &&
    model.desk.extensions.visible_marks.includes("reference"));
$("catalogue").onchange = () => clearResult();
$("tools").addEventListener("change", controls);
$("markPolicy").onchange = () => {
  clearResult();
  controls();
};
function showEdition(doc) {
  const shown = !!doc && (doc.slots.length || doc.outputs.length);
  visible("edition", shown);
  if (!shown) return;
  $("edition").dataset.state = doc.status;
  const changed = doc.slots.filter(s => !s.identical).map(s => t(s.caption[1], s.caption[0]));
  const label = doc.status === "identical"
    ? t("图文与馆藏一致", "Matches the local edition")
    : doc.status === "changed"
      ? t("图形与馆藏不符 · ", "Drawings differ from the edition · ") + changed.join(" / ")
      : t("无法核对来源", "Edition unverified");
  txt("editionTitle", label);
  const links = doc.outputs.map((r, i) => {
    const stages = r.stages.map(s => t(s[1], s[0])).join(" / ");
    const marks = r.input.map(x => x+1).join(", ");
    return t("输出图 ", "Picture ") + (i+1) + (marks ? t(" ← 输入第 ", " ← input ") +
      marks + t(" 格", "") : t(" · 输入中无相同图形", " · no matching input")) +
      (stages ? " · " + stages : doc.status === "changed" ? t(" · 馆藏中未匹配", " · no match in this entry") : "");
  });
  txt("editionLinks", links.join("　|　"));
  txt("editionScope", t("逐像素比对当前版本。释义和年代仍需查证。",
    "Pixel comparison against the local edition. Interpretation and dates remain unchecked."));
}
function paintEarly(row) {
  if (row.event !== "marks") return;
  const answer = $("answer");
  for (const v of row.marks) {
    const img = el("img");
    img.src = picData(v);
    img.alt = "";
    img.className = "streamMark";
    answer.append(img);
  }
  answer.scrollTop = answer.scrollHeight;
  txt("sourceName", t("正在落笔 · ", "Painting · ") + (row.step + 1));
}
function paintMenu(r) {
  const menu = r.menu;
  visible("painted", !!menu);
  if (!menu) return;
  $("painted").open = true;
  const frames = menu.frames;
  const step = $("markFocus");
  const lane = $("markLine");
  lane.replaceChildren();
  const pick = (k) => {
    step.value = k+1;
    step.oninput();
  };
  function tile(key) {
    if (!menu.images[key]) return el("span", {
      stop: t("结束", "Stop"), close: t("收束", "Close"),
      word: t("分隔", "Break"), picture: t("图止", "End image"),
    }[key] || "");
    const img = el("img");
    img.src = picData(menu.images[key]);
    img.alt = key.slice(0,10);
    return img;
  }
  frames.forEach((f,i) => {
    const b = button("",()=>pick(i));
    if (f.edited) b.classList.add("manually");
    b.setAttribute("aria-label", t("字形决策 ", "Branch ") + (i+1));
    if (menu.images[f.chosen]) b.append(tile(f.chosen));
    else {
      b.textContent = (f.chosen==="word" || f.chosen==="picture") ? "·" : "∎";
      b.className="seam";
    }
    lane.append(b);
  });
  txt("markTally", num(r.pre.cells) + t(" 格 · ", " marks · ") +
      num(r.trace.decisions.length) + t(" 段", " units"));
  $("markPreview").onclick = () => openPixels(r.pre);
  $("markFile").onclick = () => download64(r.pre.eqg, "before-text.eqg");
  visible("unpaint",menu.edited);
  $("unpaint").onclick = () => repaint([]);
  step.max = frames.length || 1;
  step.oninput = () => {
    const k = +step.value-1, f=frames[k];
    const opts = $("markOptions");
    opts.replaceChildren();
    if (!f) return;
    [...lane.children].forEach((b,i)=>b.setAttribute("aria-pressed",i===k?"true":"false"));
    const b = lane.children[k];
    lane.scrollLeft = Math.max(0,b.offsetLeft-lane.clientWidth/2);
    txt("markAddress", t("第 ", "Unit ") + (f.step+1) + " · " + (k+1) + " / " + frames.length);
    const total = (logp) => {
      const p=100*Math.exp(logp);
      return p<.01?t("<0.01%","<0.01%"):p.toFixed(2)+"%";
    };
    for (const [key, lp] of f.options) {
      const clickable = key!==f.chosen && !!menu.images[key] && !!markRequest;
      const item = el(clickable?"button":"div","","markCard");
      if (key===f.chosen) item.classList.add("winner");
      item.append(tile(key), el("span",total(lp),"mono"));
      if (clickable) {
        item.type="button";
        item.title=t("从这个字形重写后文","Rewrite from this mark");
        item.onclick = () => repaint([
          ...r.trace.choices.filter(x=>x.at<k),
          {at:k,prefix:f.prefix,edge:key},
        ]);
      }
      opts.append(item);
    }
    txt("markContext", num(f.choices)+t(" 个选项 · ", " options · ")+
        (f.edited?t("你选择了这一格","You chose this mark"):
         f.mass_winner!==f.best_path?t("最高总概率与最佳路径不同","The two rules disagree"):
         t("两个规则选择相同","Both rules agree")));
  };
  let i=frames.findIndex(f=>f.edited);
  if (i<0) i=frames.findIndex(f=>r.trace.decisions[f.step].end==="picture" && !f.local);
  if (i<0) i=frames.findIndex(f=>f.mass_winner!==f.best_path);
  pick(Math.max(0,i));
}
function repaint(choices) {
  return wrap(async()=>{
    if (!markRequest) return;
    const old=result, answer=$("answer");
    const request={...markRequest,choices};
    busyGenerating=true;
    visible("painted",false);
    answer.replaceChildren();
    answer.classList.add("streaming");
    txt("sourceName", textWaiting());
    try{
      const r = await stream(request, paintEarly);
      markRequest=request;
      if (markHistory && chat.at(-1)===markHistory) {
        if (r.raw) markHistory[1]=r.reading;
        else {chat.pop();markHistory=null;}
      }
      answerView(r);
    } catch(err) {
      answerView(old);
      throw err;
    }
  });
}
function intervalView(r) {
  const shown = r?.choice === "passage" && r.trace?.selection && r.trace.source === input?.fingerprint;
  visible("intervalPanel", !!shown);
  if (!shown) return;
  const interval = r.trace.selection;
  const first = interval.left, after = interval.right, wire = input;
  const strip = $("intervalStrip");
  strip.replaceChildren();
  txt("intervalWhere", (r.trace.route === "subject" ? t("问题中的词", "Subject") : t("原文字形", "Source marks")) +
    " · " + (first + 1) + (after === first + 1 ? "" : "–" + after) + " / " + wire.cells);
  $("intervalEdit").onclick = () => edit(wire, first);
  for (let i = Math.max(0, first - 8); i < Math.min(wire.cells, after + 9); i++) {
    const g = wire.items[i], on = i >= first && i < after;
    const shape = button("", () => edit(wire, i), on ? "selected" : "");
    shape.setAttribute("aria-label", t("查看第 " + (i + 1) + " 格", "Inspect glyph " + (i + 1)));
    if (g.src) {
      const picture = el("img");
      picture.src = picData(g.src);
      picture.alt = "#" + (i + 1);
      shape.append(picture);
    } else shape.append(document.createTextNode(g.text === "\n" ? "↵" : g.text ?? "□"));
    strip.append(shape);
  }
  const begin = strip.querySelector(".selected");
  if (begin) strip.scrollLeft += begin.getBoundingClientRect().left - strip.getBoundingClientRect().left - strip.clientWidth / 3;
  txt("intervalScore", (r.trace.group ? t("同图总概率 ", "Combined probability ") : t("单个位置的概率 ", "Interval probability ")) +
    (100 * interval.probability).toFixed(2) + "%  ·  " +
    t("表示模型偏好，不能当成正确率。", "This measures model preference, not accuracy."));
}
function answerView(r) {
  result = r;
  showFeatures("outField", r.output);
  forms(r.output, "outForms");
  $("answer").classList.remove("streaming");
  visible("rest", false);
  visible("produced", true);
  visible("outWire", true);
  txt("sourceName", r.generator);
  responseText(r);
  setInkSheet(r);
  intervalView(r);
  paintMenu(r);
  competition(r);
  let warning = "";
  const status = {
    cap: t("达到上限", "Length cap"),
    eos: t("自然结束", "End of sequence"),
    context: t("上下文已满", "Window full"),
    edge: t("原文摘答", "Quoted"),
    selected: t("选取原图", "Selected"),
    empty: t("空答", "Empty"),
    unresolved: t("搜索未定", "Unresolved"),
    hypothesis: t("推测", "Hypothesis"),
  };
  if (!r.output.cells) warning = t("模型没有返回字形。", "The model returned no glyphs.");
  if (r.choice === "context") warning = t("建议读法", "Proposed reading") + "  " + r.raw;
  visible("articleBar", Boolean(r.article));
  if (r.article) txt("articleSummary", t("所读资料 · ", "Source · ") + labelCells(r.article));
  if (r.choice === "glyph-chat" && !r.menu) {
    if (r.trace.route === "chat")
      warning = t("千问直接生成。本次未使用资料。", "Qwen generated this reply without a source.");
    else if (r.trace.route === "library")
      warning = t("模型查到的词条 · ", "Consulted entry · ") + r.trace.key +
        t("　返回原图 ", "   Drawings returned ") + r.trace.addresses.length;
    else
      warning = t("正在使用你提供的字形流。", "The model used your glyph stream.");
  }
  if (r.choice === "reference" && !r.menu) {
    warning = r.trace.found
      ? t("模型查到的词条 · ", "Consulted entry · ") +
        r.trace.key +
        t("　原图 ", "   Drawings ") +
        r.trace.selections.length
      : t(
          "未找到对应词条。本次回答没有词典依据。",
          "No entry found. This answer has no dictionary support.",
        );
  }
  if (r.trace.intervention)
    warning = t("输出依据换图后的字形流。", "This response uses the edited stream.");
  if (r.output.items.some((it) => it.text === "\ufffc"))
    warning = t(
      "模型写出了占位符，未能指向图片。",
      "The model emitted an object marker without an image address.",
    );
  if (r.trace.intervention?.bias)
    warning = t("本次干预了图片选择的权重。", "Image weights were manually adjusted for this run.");
  if (r.trace.valid_utf8 === false)
    warning = t(
      "停在不完整的字节上，保留末尾字形。",
      "Incomplete final character. Its byte marks are preserved.",
    );
  if (r.trace.projection?.unresolved?.length)
    warning = t("存在未能解析的图片引用。", "One or more image references could not be resolved.");
  if (r.trace.route === "visual_index") {
    const vis = r.trace.consultation;
    const msg = r.trace.found
      ? t("字形推测 · ", "Visual match · ") + r.trace.key + "  ·  " + vis.confidence.toFixed(3)
      : t("没有可靠读法，原字形直接输出。", "Uncertain reading. Returned the original drawing.");
    if (!r.trace.found || !r.trace.intervention) warning = msg;
    else warning = msg + " · " + warning;
  }
  if (r.menu) {
    if (r.trace.route === "text" || r.trace.route === "text after lookup miss")
      warning = t("千问以通用知识回答，未采用资料。","Qwen answered without an article.");
    if (r.trace.route === "supplied") warning = t("使用输入的字形流。","Using the supplied glyphs.");
    if (r.trace.route === "library") warning = t("模型查到的词条 · ","Consulted entry · ") +
        r.trace.key + t("　原图 ", "  Drawings ") + r.trace.addresses.length;
    if (r.trace.route === "native catalogue")
      warning = t("EquiSymbol 查到的词条 · ", "EquiSymbol found · ") + r.trace.key;
    if (r.menu.edited) warning = t("手动选过字形 · ","Edited glyph · ")+warning;
    if (r.trace.valid_utf8 === false) warning += t(" · 末尾字节不完整"," · Incomplete final bytes");
    if (r.output.items.some(it=>it.text==="\ufffc"))
      warning += t(" · 有未指向图片的占位符"," · Includes an unlinked placeholder");
  }
  if (r.choice === "passage") warning = t(
    "模型必须选一段，即使原文没有答案。浅绿色标出所选原位。",
    "The model must choose a span even if the answer is absent. The selected source is highlighted in green.");
  if (r.author === "guided") {
    const styles = {
      picture: t("字形顺序", "Picture order"),
      illustrated: t("图文", "Illustrated"),
      field: t("引文", "Quotation"),
    };
    const lookup = styles[r.trace.lookup_route.selected];
    const answer = styles[r.trace.dispatch.selected];
    const changes = r.trace.drawing_layer.changed;
    const amount = r.trace.drawing_count;
    txt("sourceName", t("EquiSymbol · 词条与图文回答", "EquiSymbol · Entry and illustrated reply"));
    visible("changedDrawings", changes.length > 0);
    warning = t("查词", "Lookup") + " · " + lookup + " → " +
      (amount == null ? t("未找到词条", "No entry") : amount + t(" 幅图", " drawings")) +
      " → " + t("回答", "Reply") + " · " + answer + "  " + warning;
    if (changes.length > 0) warning += t(" · 已替换的原图位置 ", " · Changed picture positions ") +
      changes.map(i => i + 1).join(", ");
    if (r.article) txt("articleSummary",
      (changes.length ? t("替换后", "Edited drawings") : t("词条原图", "Entry drawings")) +
      " · " + labelCells(r.article));
  }
  if (r.author === "subject") {
    const pick = r.trace.call.selection;
    const layer = r.trace.drawing_layer;
    const count = layer.changed.length;
    const where = pick.cells === 1
      ? t("问题第 " + pick.right + " 格", "Glyph " + pick.right + " in the question")
      : t("问题第 " + (pick.left + 1) + "–" + pick.right + " 格", "Glyphs " + (pick.left + 1) + "–" + pick.right + " in the question");
    const named = where + " · “" + pick.projection + "”";
    txt("sourceName", t("EquiSymbol · 问题定位与图文回答", "EquiSymbol · Subject selection and illustrated reply"));
    visible("changedDrawings", count > 0);
    warning = named + " · " + warning;
    if (count) warning = named + " · " + t("已替换的原图位置", "Changed picture positions") +
      " " + layer.changed.map(i => i + 1).join(", ");
    if (r.article) txt("articleSummary",
      (count ? t("替换后", "Edited drawings") : t("词条原图", "Entry drawings")) +
      " · " + labelCells(r.article));
  }
  showEdition(r.trace.source_comparison);
  visible("resultNotice", warning);
  txt("resultNotice", warning);
  txt(
    "timing",
    (status[r.status] || r.status) +
      " · " +
      (1000 * r.capture).toFixed(0) +
      t(" ms 读取", " ms input") +
      " · " +
      r.seconds.toFixed(3) +
      t(" s 输出", " s reply"),
  );
  txt("outSummary", labelCells(r.output));
  tiles("outTiles", r.output, (i) => edit(r.output, i));
  visible("citations", r.citations);
  if (r.citations) reference($("citations").querySelector("div"), r.citations);
  visible("plain", r.raw != null);
  txt("plain", r.raw);
  $("rawOut").querySelector("pre").textContent = JSON.stringify(r.trace, null, 2);
  $("outImage").disabled = !r.output.cells;
  controls();
}
$("submit").onclick = () => generateWith();
function generateWith(drawings) {
  return wrap(async () => {
    busyGenerating = true;
    const s = $("question").value;
    const question = hasPage() ? scanAsk || (s.trim() ? { text: s } : null) : null;
    const conversation = dialogue();
    const ask = {
      op: "generate",
      ...material(),
      route: route(),
      author: (hasChoice() && $("writer").value) || undefined,
      drawings,
      visible: markPolicy(),
      ink_sheet: Boolean(markPolicy() && model?.desk?.extensions?.ink_sheet),
      catalogue: catalogueAvailable() ? $("catalogue").value : undefined,
      keep_ink: model?.desk?.keep_ink == null ? undefined : $("signs").value === "careful",
      project_outlines: model?.desk?.outlines ? $("outlines").value === "exact" : undefined,
      bias:
        mixed() && !numbers() && !markPolicy() && $("enableBias").checked
          ? {
              step: +$("biasStep").value - 1,
              occurrence: +$("occurrence").value - 1,
              nats: +$("increase").value,
            }
          : undefined,
      question,
      limit: +$("limit").value,
      temperature: +$("temp").value,
      references: $("tools").checked,
      history: conversation ? chat.slice(-8) : [],
    };
    clearResult();
    showHistory();
    visible("rest", false);
    visible("produced", true);
    txt("action", t("运行中", "Running"));
    txt("sourceName", textWaiting());
    $("answer").classList.add("streaming");
    try {
      const r = await stream(ask, (row) => {
        paintEarly(row);
        if (row.event === "surface") {
          showInput(row.data);
          txt("sourceName", t("正在生成…", "Generating…"));
        }
        if (row.event === "illustration")
          txt(
            "sourceName",
            t("已选中图片 · 第 " + row.length + " 步", "Selected a picture · Step " + row.length),
          );
        if (row.event === "piece") {
          txt("answer", row.text);
          txt(
            "sourceName",
            (row.lookup ? t("检索", "Lookup") : t("已生成", "Decoding")) + " · " + row.length,
          );
        }
      });
      if (r.menu) markRequest = ask;
      answerView(r);
      if (conversation && r.raw && s.trim() && !scanAsk && s.length <= 8192 && r.reading.length <= 8192) {
        chat.push([s, r.reading]);
        if (r.menu) markHistory = chat.at(-1);
        if (chat.length > 8) chat.shift();
        $("question").select();
      }
    } catch (e) {
      txt("sourceName", t("请求未完成", "Request incomplete"));
      txt("answer", "");
      throw e;
    }
  });
}

function openOne(b64, name) {
  if (isPhoto()) $("route").value = model.desk.partner ? "assisted" : "native";
  return srcOpen({ image: b64 }, name);
}
function viewer(name, b64, url) {
  txt("picName", name);
  $("large").src = url || picData(b64);
  $("viewer").showModal();
  $("picSave").onclick = () => {
    const a = el("a");
    a.href = $("large").src;
    a.download = url ? name : "glyph.png";
    a.click();
  };
  $("picUse").hidden = Boolean(url);
  $("picUse").onclick = () => {
    $("viewer").close();
    wrap(() => openOne(b64, name));
  };
}
$("closePic").onclick = () => $("viewer").close();

let working = null,
  at = -1,
  undo = [],
  zoomed = null;
function showFeatures(id, wire) {
  const field = wire.features;
  visible(id, !!field && field.positions > 0);
  if (!field) return;
  const fraction = num(field.processed) + "/" + num(field.positions);
  txt(
    id,
    t(
      "视觉中间层 · " + fraction + " 格 · 点选字形可保存 .eqv",
      "Visual layer · " + fraction + " cells · Select a glyph to save .eqv",
    ),
  );
}
function drawField(sample) {
  const f = sample.feature;
  visible("activation", !!f);
  if (!f) return;
  const ctx = $("featurePlot").getContext("2d");
  ctx.clearRect(0, 0, 1024, 76);
  const scale = 36 / Math.max(1e-9, ...f.vector.map(Math.abs));
  ctx.fillStyle = "#bdcabc";
  ctx.fillRect(0, 37, 1024, 2);
  f.vector.forEach((a, i) => {
    ctx.fillStyle = a >= 0 ? "#22634c" : "#ac613e";
    ctx.fillRect(8 * i, 38, 6, -a * scale);
  });
  txt(
    "featureStats",
    t("128 个图像特征", "128 visual features") +
      " · " +
      num(f.bytes) +
      " B · " +
      t("可逆向量长度 ", "Reversible vector length ") +
      num(f.width),
  );
  const exact = sample.value.items[0].text;
  const accepted = f.hypothesis;
  const why = f.edited ? t("人工试读", "Reading edit") : t("独立识字建议", "Separate character estimate");
  let reading = f.available && !f.blank ? why + " " + (accepted || t("不确定", "Uncertain")) : "";
  let raw =
    exact != null ? t("字形表映射 ", "Exact spelling ") + JSON.stringify(exact) : t("仅原图", "Image only");
  txt("featureLegend", [raw, reading].filter(Boolean).join("  ·  "));
  visible("featureChanges", f.available && !f.blank);
  $("resetFeature").hidden = !f.edited;
  $("typeFeature").hidden = !accepted;
  $("featureText").value = f.edited && accepted ? accepted : "";
  const candidates = $("featureAlternates");
  candidates.replaceChildren();
  if (f.decision && !f.edited && !f.blank) {
    f.decision.guesses.forEach((g, i) => {
      const p = f.decision.probability[i];
      const item = button(g + " " + (100 * p).toFixed(1) + "%", () => setReading(g), "choice");
      item.title = t("对这个读法做干预", "Test this reading");
      candidates.append(item);
    });
  }
  candidates.hidden = !candidates.childElementCount;
  $("featureNote").classList.toggle("warn", f.edited || !f.available || !!sample.imported);
  txt(
    "featureNote",
    !f.available
      ? t(
          "只能还原图像。当前读字模型与文件不匹配或不可用。",
          "Image recovered. A compatible reader is unavailable.",
        )
      : (sample.imported ? t("来自导入文件，分数未经验证。", "Imported scores are unverified. ") : "") +
          (f.edited
            ? t(
                "试读已改变分数。原图和生成的回答均未改动。",
                "The edit changes scores. The image and generated answer stay intact.",
              )
            : f.blank
              ? t("没有检测到笔画。原图仍已保存。", "No detected strokes. Pixels retained.")
              : t(
                  "单字识别可能读错。点选候选可单独试读，原始字形始终保留。",
                  "Single-character readings can be wrong. Testing a candidate leaves the original drawing intact.",
                )),
  );
}
function setReading(value) {
  return wrap(async () => {
    const before = zoomed;
    if (!before?.feature) return;
    try {
      const res = await stream({
        op: "feature",
        eqv: before.feature.eqv,
        digest: before.sha,
        character: value,
      });
      if (zoomed !== before) return;
      zoomed = { ...before, feature: res.feature };
      drawField(zoomed);
    } catch (e) {
      txt(
        "featureNote",
        t(
          "试读失败。请使用该识字模型收录的单字。",
          "Reading edit failed. Use one character in this reader's alphabet.",
        ),
      );
    }
  });
}
$("saveVector").onclick = () => {
  if (zoomed?.feature)
    download64(zoomed.feature.eqv, "glyph-" + (at + 1) + (zoomed.feature.edited ? "-edited" : "") + ".eqv");
};
$("changeFeature").onclick = () => setReading($("featureText").value);
$("resetFeature").onclick = () => setReading(null);
$("typeFeature").onclick = () => {
  const guess = zoomed?.feature?.hypothesis;
  if (!guess) return;
  $("editor").close();
  wrap(async () => {
    const next = await stream({ op: "inspect", input: { text: guess }, capture: "raw" });
    await srcOpen(asFile(next.data), t("手动选用读法 ", "Selected reading ") + guess, "", true, next.data);
    $("question").focus();
  });
};

async function focusCell(i) {
  if (!working?.cells) return;
  const j = Math.max(0, Math.min(i, working.cells - 1));
  const w = working;
  const slot = w.features?.slots?.[j];
  const field = w.importedFeature?.eqv || w.features?.wires?.[String(slot)];
  const req = { op: "cell", input: asFile(w), index: j };
  if (field && field.length + w.eqg.length < 20_000_000) req.eqv = field;
  const snap = await stream(req);
  snap.imported = !!w.importedFeature;
  if (working !== w) return;
  zoomed = snap;
  at = j;
  drawField(snap);
  txt("editTitle", t("字形", "Glyph") + " " + (j + 1) + " / " + working.cells);
  $("zoom").src = picData(snap.data);
  txt("zoomInfo", "SHA-256 " + snap.sha.slice(0, 20));
  tiles("editStrip", working, (k) => wrap(() => focusCell(k)), j);
  $("newText").value = "";
  txt(
    "editorHelp",
    t(
      "一张插入的图片占一格，原始像素随文件保存。",
      "An inserted image occupies one cell. Its original pixels travel with the file.",
    ),
  );
  visible("undo", undo.length);
  visible("editIllustrations", editingDrawings && working.cells === result?.article?.cells &&
    working.fingerprint !== result?.article?.fingerprint);
  visible("rebind", editingInput && source?.image && input?.book && working.cells === input.cells);
}
let editingInput = false, editingDrawings = false;
function edit(wire, i = 0) {
  if (!wire?.cells) return;
  wrap(async () => {
    editingInput = wire === input;
    editingDrawings = ["subject", "guided"].includes(result?.author) && wire === result?.article;
    working = wire;
    undo = [];
    await focusCell(i);
    $("editor").showModal();
    $("editStrip").querySelector(".active")?.scrollIntoView({ block: "nearest", inline: "center" });
  });
}
function change(op, detail = {}) {
  return wrap(async () => {
    const it = { op, input: asFile(working), index: at, ...detail };
    const data = (await stream(it)).data;
    if (data.cells === 0)
      throw Error(t("最后一个字形可替换，不能删除。", "Replace the final glyph instead of deleting it."));
    undo.push([working, at]);
    if (undo.length > 4) undo.shift();
    working = data;
    await focusCell(it.second ?? it.index);
  });
}
function place(addition) {
  const verb = $("verb").value;
  return change(verb === "replace" ? "replace" : "insert", {
    addition,
    index: at + Number(verb === "after"),
  });
}
$("prev").onclick = () => {
  if (at > 0) change("swap", { second: at - 1 });
};
$("next").onclick = () => {
  if (at + 1 < working.cells) change("swap", { second: at + 1 });
};
$("remove").onclick = () => change("remove");
$("repeat").onclick = () => change("repeat");
$("undo").onclick = () =>
  wrap(async () => {
    if (undo.length) {
      [working, at] = undo.pop();
      await focusCell(at);
    }
  });
$("write").onclick = () => {
  if ($("newText").value) place({ text: $("newText").value });
};
$("draw").onclick = () => $("art").click();
$("art").onchange = async (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (!f) return;
  try {
    await place({ glyph: await readFile(f) });
  } catch (err) {
    txt("editorHelp", err.message);
  }
};
$("getGlyph").onclick = () => download64(zoomed.data, "glyph-" + (at + 1) + ".png", "image/png");
$("closeEdit").onclick = () => $("editor").close();
$("editor").onclose = () => {
  undo = [];
  alertMessage("");
};
function asSource(wire, label = t("字形流", "Glyph stream")) {
  return wrap(() => srcOpen(asFile(wire), label, "", false, wire));
}
$("useGlyph").onclick = () => {
  $("editor").close();
  // Submit the image as a new unmarked photograph, including a possible unknown sign.
  wrap(() => openOne(zoomed.data, t("原始字形", "Original glyph")));
};
$("attach").onclick = () => {
  $("editor").close();
  wrap(async () => {
    const r = await stream({ op: "inspect", input: primary(), values: asFile(working) });
    if (!isPhoto() && !mixed()) $("route").value = "full";
    source.swap = working;
    fresh();
    showInput(r.data);
    $("question").focus();
  });
};
$("apply").onclick = () => {
  $("editor").close();
  if (glyphChat() || passage()) return wrap(() => srcOpen(asFile(working), t("编辑后的资料", "Edited source"), "", true, working));
  asSource(working);
};
$("edit").onclick = () => edit(input);
$("sendBack").onclick = () => asSource(result.output, t("模型输出", "Model response"));
function openPixels(wire) {
  if (!wire?.preview) return;
  const note =
    t("字形像素 · 缩放预览", "Glyph pixels · Scaled preview") + " " + wire.sampled + " / " + wire.cells;
  viewer(note, wire.preview, picData(wire.preview));
  $("picSave").onclick = () => download64(wire.preview, "preview.png", "image/png");
}
$("inputPixels").onclick = () => openPixels(input);
$("outputPixels").onclick = () => openPixels(result.output);
$("copyOutput").onclick = async () => {
  try {
    if (result.output.objects.length) {
      const images = await stream({ op: "file", input: asFile(result.output) });
      if (images.pages.length !== 1) {
        alertMessage(t("多页回答请下载 .eqg 文件。", "Download .eqg for multi-page answers."));
        return;
      }
      const image = new Blob([bytes64(images.pages[0])], { type: "image/png" });
      await navigator.clipboard.write([new ClipboardItem({ "image/png": image })]);
    } else await navigator.clipboard.writeText(result.reading);
    const item = $("copyOutput").querySelector("span"),
      was = item.textContent;
    item.textContent = result.output.objects.length ? t("已复制图像", "Copied PNG") : t("已复制", "Copied");
    setTimeout(() => (item.textContent = was), 950);
  } catch {
    alertMessage(t("浏览器未允许复制。", "Clipboard unavailable."));
  }
};
$("inputFile").onclick = () => download64(input.eqg, "input.eqg");
$("askEdited").onclick = () => {
  if (!editingDrawings || !locating() || !result?.trace?.drawing_layer?.original) return;
  const original = result.trace.drawing_layer.original;
  $("editor").close();
  return generateWith({original, ...asFile(working)});
};
$("articleEdit").onclick = () => edit(result.article);
$("articleSave").onclick = () => download64(result.article.eqg, "source.eqg");
$("outFile").onclick = () => download64(result.output.eqg, "answer.eqg");
$("outImage").onclick = () =>
  wrap(async () => {
    const rr = await stream({ op: "file", input: asFile(result.output) });
    rr.pages.forEach((s, j) => download64(s, "answer-" + (j + 1) + ".png", "image/png"));
  });
$("download").onclick = () => {
  const doc = {
    model: model.fingerprint,
    reader: result.generator,
    bundle: model.bundle,
    choice: result.choice,
    stop: result.status,
    seconds: result.seconds,
    input: result.trace.details?.visual_inputs || result.trace.source,
    output: result.output.fingerprint,
    record: result.trace,
  };
  download(JSON.stringify(doc, null, 2), "reading.json", "application/json");
};

const STAGES = {
  oracle: ["甲骨文", "Oracle bone"],
  bronze: ["金文", "Bronze"],
  spring_autumn: ["春秋", "Spring and Autumn"],
  warring_states: ["战国", "Warring States"],
  seal: ["篆书", "Seal script"],
  clerical: ["隶书", "Clerical"],
  liushutong: ["六书通", "Liushutong"],
};
function reference(parent, data) {
  parent.replaceChildren();
  if (!data) {
    parent.append(
      el("p", t("训练资料没有这个完整词条。", "No exact entry in the training collection."), "subtle"),
    );
    return;
  }
  const panel = el("div", "", "entry");
  const first = el("div", "", "entryHead");
  first.append(el("h2", data.head), el("div", data.sections.length + t(" 条记录", " records"), "note"));
  panel.append(first);
  if (data.images.length) {
    const block = el("div", "", "sourceList");
    data.images.forEach((item) => {
      const cat = STAGES[item.stage],
        label = cat ? t(...cat) : item.stage;
      const b = button("", () => viewer(label + " · " + item.source, item.png), "picButton");
      const img = el("img");
      img.src = picData(item.png);
      img.alt = label;
      b.append(img, el("span", label), el("small", item.source));
      b.title = (item.sha || "").slice(0, 18);
      block.append(b);
    });
    panel.append(block);
    panel.append(
      el(
        "p",
        t(
          "图片来自标出的文献。六书通是书名，各图代表所收字形。",
          "Liushutong names the compilation that supplies a form. Its title gives no date for the drawing.",
        ),
        "note",
      ),
    );
  }
  data.sections.forEach((s, i) => {
    const det = el("details"),
      summary = el("summary", "[" + (i + 1) + "] " + s.title);
    det.append(summary);
    det.open = i === 0;
    for (const [k, v] of Object.entries(s.facts)) {
      const row = el("div", "", "fact");
      row.append(el("b", k), el("p", String(v)));
      det.append(row);
    }
    let location = s.location;
    if (location && typeof location !== "string") location = JSON.stringify(location);
    det.append(
      el(
        "p",
        [s.source, location, s.abridged ? t("节选", "Excerpt") : ""].filter(Boolean).join(" · "),
        "note",
      ),
    );
    panel.append(det);
  });
  parent.append(panel);
}
function find(head) {
  if (!head.trim()) return;
  wrap(async () => {
    $("entry").value = head;
    const response = await api("/api/reference", { head });
    currentReference = await response.json();
    reference($("sources"), currentReference);
  });
}
$("find").onsubmit = (e) => {
  e.preventDefault();
  find($("entry").value);
};
function stats() {
  const s = model.library;
  txt(
    "stats",
    num(s?.pages || 0) +
      t(" 个词条", " HEADWORDS") +
      "   /   " +
      num(s?.pictures || 0) +
      t(" 张字形图", " GLYPH IMAGES"),
  );
  const hints = $("hints");
  hints.replaceChildren();
  ["山", "人", "日", "telephone", "geography", "-less"].forEach((head) =>
    hints.append(button(head, () => find(head))),
  );
}
function plot(train) {
  const { step, total, tokens, target, rate, evaluation, updated } = train;
  const n = $("trainStatus");
  n.replaceChildren();
  for (const [label, v] of [
    [t("完成比例", "Progress"), ((step * 100) / total).toFixed(2) + "%"],
    [t("训练步数", "Updates"), num(step)],
    [t("已训练词元", "Tokens seen"), (tokens / 1e9).toFixed(3) + "B"],
    [t("日志速度 · 词元/秒", "Logged tokens/s"), num(Math.round(rate))],
  ]) {
    const part = el("div");
    part.append(el("div", label, "note"), el("h3", v));
    n.append(part);
  }
  $("meter").value = step / total;
  txt("asof", t("最近记录 ", "Last recorded ") + new Date(updated * 1000).toLocaleString());
  if (!evaluation?.length) return;
  const canv = $("plot"),
    c = canv.getContext("2d"),
    w = canv.width,
    h = canv.height;
  const ax = 75,
    ay = 28,
    ww = w - ax - 40,
    hh = h - ay - 53,
    x = (s) => ax + (ww * s) / total;
  const v = evaluation.map((e) => e.loss),
    high = Math.max(...v),
    low = Math.min(...v);
  if (high === low) return;
  const y = (q) => ay + (hh * (high - q)) / (high - low);
  c.clearRect(0, 0, w, h);
  c.fillStyle = "#68776d";
  c.font = "19px monospace";
  c.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    const m = low + ((high - low) * i) / 4;
    c.fillText(m.toFixed(2), ax - 12, y(m) + 6);
    c.strokeStyle = "#dbe2d9";
    c.lineWidth = 1.4;
    c.beginPath();
    c.moveTo(ax, y(m));
    c.lineTo(ax + ww, y(m));
    c.stroke();
  }
  c.textAlign = "center";
  for (let i = 0; i <= 4; i++) {
    const s = (total * i) / 4;
    c.fillText(Math.round(s / 1000) + "k", x(s), ay + hh + 31);
  }
  c.beginPath();
  for (const dot of evaluation) c.lineTo(x(dot.step), y(dot.loss));
  c.lineWidth = 3;
  c.strokeStyle = "#22644c";
  c.stroke();
  for (const dot of evaluation) {
    c.fillStyle = "#195644";
    c.beginPath();
    c.arc(x(dot.step), y(dot.loss), 3.3, 0, Math.PI * 2);
    c.fill();
  }
  txt(
    "legend",
    t("平均验证损失", "Mean validation loss") +
      "  " +
      v.at(-1).toFixed(5) +
      " · " +
      t("计划", "Target") +
      " " +
      num(target) +
      t(" 个词元 · 含重复", " tokens including repeats"),
  );
  txt("corpora", train.sources.join("  ·  "));
}
async function refresh() {
  try {
    const r = await fetch("/api/model");
    if (!r.ok) throw Error(t("模型服务未响应", "Model unavailable"));
    const data = await r.json();
    if (model && model.bundle !== data.bundle) {
      alertMessage(t("模型已更新，请刷新页面。", "The model has changed. Reload the page."));
      return;
    }
    const first = !model;
    model = data;
    document.body.classList.add("online");
    if (first) {
      if (model.desk.extensions?.script) $("optics").value = "auto";
      visible("dictionaryLink", !!model.desk.extensions?.dictionary);
      $("dictionaryLink").onclick = () => location.assign("/dictionary");
      visible("readingLink", !!model.desk.extensions?.reading_layer);
      $("readingLink").onclick = () => location.assign("/read");
      visible("pagesLink", !!model.desk.extensions?.page_glyphs);
      $("pagesLink").onclick = () => location.assign("/pages");
      options();
      if (model.desk.extensions?.ink_index && new URLSearchParams(location.search).get("examples") === "1") {
        $("inkBox").open = true;
        requestAnimationFrame(() => $("inkBox").scrollIntoView({block:"center"}));
      }
      // A bookmark selects a public mode. No question is run on load.
      const preferred = new URLSearchParams(location.search).get("mode");
      if (preferred && [...$("route").options].some((o) => o.value === preferred))
        $("route").value = preferred;
      if (glyphChat()) $("limit").value = "256";
      $("writer").querySelector('[value="guided"]').hidden = !model.desk.extensions.consult_editor;
      $("writer").querySelector('[value="subject"]').hidden = !model.desk.extensions.locate_subject;
      $("writer").querySelector('[value="excerpts"]').hidden = !model.desk.extensions.compare_excerpts;
      const editor = new URLSearchParams(location.search).get("writer");
      if (hasChoice() && [...$("writer").options].some((v) => v.value === editor && !v.hidden))
        $("writer").value = editor;
      const paintRule = new URLSearchParams(location.search).get("ink");
      if (["path","mass"].includes(paintRule)) $("markPolicy").value = paintRule;
      if (new URLSearchParams(location.search).get("catalogue") === "native" && catalogueAvailable())
        $("catalogue").value = "native";
      update();
      clearResult();
      stats();
    }
    if (model.training) plot(model.training);
  } catch (e) {
    document.body.classList.remove("online");
    txt("liveText", t("连接中断", "Offline"));
    alertMessage(e.message);
  }
}
$("locale").onclick = () => {
  english = !english;
  localStorage.setItem("eq-language", english ? "en" : "zh");
  translate();
  if (model) {
    options();
    update();
    stats();
    bankDisplay();
    if (input) showInput(input);
    if (result) answerView(result);
    if (currentReference !== undefined) reference($("sources"), currentReference);
    if (model.training) plot(model.training);
  }
};
translate();
refresh();
setInterval(() => {
  if (tab === "train" && !document.hidden) refresh();
}, 18000);
