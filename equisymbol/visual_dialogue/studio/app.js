"use strict";
const $ = (id) => document.getElementById(id);
const query = new URLSearchParams(location.search);
const zh = query.get("lang")
  ? query.get("lang") === "zh"
  : navigator.language.startsWith("zh");
const lang = (en, cn) => (zh ? cn : en);
const session = [...crypto.getRandomValues(new Uint8Array(16))]
  .map((n) => n.toString(16).padStart(2, "0"))
  .join("");
let revision = 0,
  ready = false,
  pending = false,
  hasSelector = false,
  hasScans = false;
let page = null,
  original = null,
  question = null,
  answer = null,
  history = [],
  current = null;
let example = null,
  version = 0,
  questionNumber = 0,
  clip = null,
  anchor = null,
  cell = 0;
const picture = $("picture");
const ctx = picture.getContext("2d");
const png = (value) => "data:image/png;base64," + value;
const show = (id, active) => {
  $(id).hidden = !active;
};
const put = (id, value) => {
  $(id).textContent = value;
};
const on = (id, handler) => $(id).addEventListener("click", handler);
const op = (id, handler) => on(id, () => work(handler));
const error = (msg) => {
  put("error", msg);
  show("error", true);
  $("error").scrollIntoView({ block: "nearest" });
};
if (zh) {
  document.documentElement.lang = "zh";
  document.title = "EquiSymbol · 视觉对话";
  for (const el of document.querySelectorAll("[data-zh]"))
    el.textContent = el.dataset.zh;
  for (const el of document.querySelectorAll("[data-zhp]"))
    el.placeholder = el.dataset.zhp;
  put("language", "English");
}
on("language", () => {
  const url = new URL(location.href);
  url.searchParams.set("lang", lang("zh", "en"));
  location.href = url.href;
});
on("guide", () => $("help").showModal());
on("dismiss", () => $("help").close());
function status(available, title) {
  $("status").dataset.ready = available ? "true" : "false";
  $("status").querySelector("span").textContent = title;
}
function controls(waiting) {
  for (const el of document.querySelectorAll(
    "main button,main select,main textarea,main input",
  ))
    el.disabled = waiting;
  if (!waiting) $("ask").disabled = !ready;
  status(
    ready && !waiting,
    waiting
      ? lang("Working", "处理中")
      : ready
        ? lang("Local", "本机")
        : lang("Offline", "未连接"),
  );
}
async function work(fn) {
  if (pending) return;
  pending = true;
  show("error", false);
  controls(true);
  try {
    await fn();
  } catch (exc) {
    error(exc.message || lang("Please try again.", "请再试一次。"));
  } finally {
    pending = false;
    controls(false);
  }
}
function mark(event) {
  put(
    "progress",
    event.index + 1 + lang(event.index ? " steps" : " step", " 步"),
  );
  if (event.ink) {
    const img = new Image();
    img.src = png(event.ink);
    img.alt = lang("Unjoined mark", "原始字形");
    const target = $("strokes");
    target.append(img);
    img.onload = () => {
      target.scrollTop = target.scrollHeight;
    };
  }
}
async function call(op, fields = {}) {
  const data = JSON.stringify({ session, op, revision, ...fields });
  const res = await fetch("/turn", {
    method: "POST",
    body: data,
    headers: { "Content-Type": "application/json" },
    cache: "no-store",
  });
  if (!res.ok)
    throw Error(
      res.status === 413
        ? lang("File too large", "文件过大")
        : lang("Unable to read this request.", "无法读取。"),
    );
  let buffer = "",
    done = null;
  const decoder = new TextDecoder(),
    stream = res.body.getReader();
  for (;;) {
    const chunk = await stream.read();
    buffer += decoder.decode(chunk.value, { stream: !chunk.done });
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) {
      const result = JSON.parse(line);
      if (result.event === "error") throw Error(result.message);
      if (result.event === "decision") decision(result);
      if (result.event === "mark") mark(result);
      if (result.event === "letterhead") {
        put("entryName", result.text || "—");
        $("seenTitle").src = png(result.ink);
        put("entryStage", lang("Looking for the entry…", "查找中…"));
      }
      if (result.event === "row" && result.ink) rowPreview(result.ink);
      if (result.event === "inline" && result.ink) {
        const card = rowPreview(result.ink);
        card.classList.add("unjoined");
        put("entryStage", lang("Writing the next mark…", "正在书写…"));
      }
      if (result.event === "done") done = result;
    }
    if (chunk.done) break;
  }
  if (!done)
    throw Error(
      lang(
        "Connection interrupted. Reload to reconnect.",
        "连接中断，请重新加载。",
      ),
    );
  revision = done.revision;
  return done;
}
function fileSrc(file) {
  if (!file || file.size > 32 * 1024 * 1024)
    throw Error(
      lang("Choose one file up to 32 MiB", "请选择不超过 32 MiB 的单个文件"),
    );
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () =>
      reject(Error(lang("Unreadable file", "无法读取文件")));
    reader.readAsDataURL(file);
  });
}
async function source(file) {
  if (file.name?.toLowerCase().endsWith(".json")) {
    if (file.size > 131072)
      throw Error(lang("Token list too long.", "词元列表太长。"));
    return { kind: "tokens", value: JSON.parse(await file.text()) };
  }
  const value = (await fileSrc(file)).split(",")[1];
  if (file.name?.toLowerCase().endsWith(".eqg"))
    return { kind: "glyphs", value };
  if (!["image/png", "image/jpeg", "image/webp"].includes(file.type))
    throw Error(
      lang(
        "Use PNG, JPEG, WebP, EQG or JSON",
        "请使用 PNG、JPEG、WebP、EQG 或 JSON",
      ),
    );
  return { kind: "image", value };
}
const text = (value) => ({ kind: "text", value });
function choose(id, fn) {
  $(id).onchange = () => {
    const file = $(id).files[0];
    $(id).value = "";
    if (file) work(() => fn(file));
  };
}
function download(name, base64) {
  const binary = atob(base64);
  const buf = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) buf[i] = binary.charCodeAt(i);
  const a = document.createElement("a");
  a.download = name;
  const url = URL.createObjectURL(
    new Blob([buf], { type: "application/octet-stream" }),
  );
  a.href = url;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 15000);
}
async function save(kind) {
  const f = await call("download", { kind });
  download(f.name, f.file);
}
function autoMode() {
  return !$("autoLabel").hidden && $("autoMode").checked;
}
function mode() {
  const active = autoMode();
  show("directLabel", !active && !question);
  show("selectLabel", !active && hasSelector && !!page);
  show("autoGuide", active);
  put("askText", active ? lang("Ask", "提问") : lang("Write reply", "开始写"));
  put(
    "mode",
    question
      ? lang("Reading visible marks", "使用字形输入")
      : !active && $("direct").checked
        ? lang("Text goes directly to the model", "问题直接以文字输入")
        : lang("Text is printed before reading", "文字先印成图再读"),
  );
}
$("direct").onchange = mode;
$("autoMode").onchange = mode;
function decision(d) {
  const labels = {
    write: lang("Write", "书写"),
    quote: lang("Quote", "原图"),
    compose: lang("Transcribe and illustrate", "照录与配图"),
  };
  put("choiceTitle", lang("Selected ", "已选写法 · ") + labels[d.action]);
  put(
    "choiceDetail",
    lang("Scores · ", "分数 · ") +
      Object.keys(labels)
        .map((k) => labels[k] + " " + d.scores[k].toFixed(2))
        .join("   ·   ") +
      "   ·   " +
      (d.elapsed * 1000).toFixed(0) +
      " ms",
  );
  show("choice", true);
  if (d.operation !== "ask") {
    show("busy", false);
    bookVisible(true);
    for (const k of ["entryOptions", "seenQuery", "entryLog"]) show(k, false);
    put("entryName", "");
    entryTitle(d.action === "compose");
    put(
      "entryStage",
      d.operation === "scan"
        ? lang("Reading this page…", "正在读原页…")
        : lang("Reading the heading…", "正在辨认词头…"),
    );
    $("rows").replaceChildren();
  }
}
function attach(item = null, label = "") {
  question = item;
  $("question").value = "";
  show("question", !question);
  show("directLabel", !question);
  show("attached", !!question);
  show("detach", !!question);
  show("questionPicture", question?.kind === "image");
  if (question?.kind === "image") {
    const type = question.value.startsWith("/9j/")
      ? "jpeg"
      : question.value.startsWith("UklG")
        ? "webp"
        : "png";
    $("questionPicture").src =
      "data:image/" + type + ";base64," + question.value;
  } else $("questionPicture").removeAttribute("src");
  put("questionLabel", label);
  show("questionLabel", !!label);
  mode();
}
function clearTurns() {
  bookVisible(false);
  put("last", "");
  history = [];
  current = null;
  answer = null;
  for (const id of ["history", "output", "busy", "forget", "followLabel"])
    show(id, false);
  $("follow").checked = false;
  show("empty", true);
  render();
}
function frame(coords, stroke, fill, line = 2) {
  const [x, y, x2, y2] = coords;
  const scale = picture.width / Math.max(picture.clientWidth, 1);
  ctx.lineWidth = scale * line;
  ctx.strokeStyle = stroke;
  ctx.fillStyle = fill;
  ctx.fillRect(x, y, x2 - x, y2 - y);
  ctx.strokeRect(x, y, x2 - x, y2 - y);
}
let traced = null;
function traceDrawing(entry, i) {
  if (!entry.scan || entry.source !== page?.fingerprint) return;
  traced = entry.source_boxes[entry.actions[i] - 1];
  render();
}
function releaseTrace() {
  if (traced) {
    traced = null;
    render();
  }
}
function render() {
  if (!page || !original) return;
  ctx.drawImage(original, 0, 0);
  const boxes = page.boxes && $("show").checked;
  if (boxes) {
    page.boxes.forEach((rect) => frame(rect, "#247567a6", "#41887811", 1));
    if (!$("inspector").hidden && page.boxes[cell])
      frame(page.boxes[cell], "#195b4d", "#28856840");
  }
  if (answer?.quote)
    answer.quote.boxes.forEach((rect) => frame(rect, "#b04822", "#fd9b3950"));
  if (clip) frame(clip, "#395cb2", "#789bef33");
  if (traced) frame(traced, "#a3412b", "#ff995526", 3);
  picture.classList.toggle("clip", !$("clipper").hidden);
  picture.classList.toggle("boxes", !!boxes);
}
function tools(name) {
  for (const [a, b] of [
    ["inspector", "inspect"],
    ["clipper", "region"],
  ]) {
    show(a, a === name);
    $(b).classList.toggle("on", name === a);
  }
  clip = null;
  anchor = null;
  render();
}
function compose(editing) {
  show("pageInput", editing);
  show("pageView", !editing);
  if (editing) $("source").focus();
  else render();
}
async function display(data) {
  clearTurns();
  example = null;
  traced = null;
  page = data.page;
  show("scan", hasScans && !!page?.boxes);
  show("scanGuide", hasScans && !!page?.boxes);
  tools(null);
  compose(false);
  show("drop", !page);
  for (const id of ["pageControls", "reset", "paper"]) show(id, !!page);
  show("restore", !!data.can_restore);
  show("flip", false);
  show("otherQ", false);
  mode();
  show("choice", false);
  if (!page) $("select").checked = false;
  if (page) {
    show("inspect", page.count > 0);
    show("showLabel", !!page.boxes?.length);
    $("show").checked = false;
    put(
      "pageInfo",
      page.count +
        (page.boxes
          ? lang(page.count === 1 ? " region" : " regions", " 个区域")
          : lang(page.count === 1 ? " mark" : " marks", " 个字形")) +
        " · " +
        page.width +
        " × " +
        page.height,
    );
    put("maximum", "/ " + page.count);
    $("index").max = page.count;
    original = new Image();
    original.src = png(page.image);
    await original.decode();
    picture.width = page.width;
    picture.height = page.height;
    cell = 0;
    render();
  } else {
    picture.width = picture.height = 1;
    original = null;
  }
}
async function openPage(item) {
  await display(await call("open", { page: item }));
}
async function openFile(file) {
  await openPage(await source(file));
}
async function askFile(file) {
  const input = await source(file);
  attach(input, file.name?.slice(-60));
  show("otherQ", false);
}
on("upPage", () => $("pageFile").click());
on("drop", () => $("pageFile").click());
on("typePage", () => compose($("pageInput").hidden));
on("cancel", () => compose(false));
op("print", async () => {
  await openPage(text($("source").value));
  $("source").value = "";
});
op("reset", async () => {
  await display(await call("reset"));
  attach();
  $("source").value = "";
});
op("restore", async () => display(await call("restore")));
on("attach", () => $("questionFile").click());
on("detach", () => {
  attach();
  $("question").focus();
});
choose("pageFile", openFile);
choose("questionFile", askFile);
for (const [id, fn] of [
  ["pagebox", openFile],
  ["askbox", askFile],
]) {
  const box = $(id);
  box.ondragover = (e) => {
    e.preventDefault();
    box.classList.add("drag");
  };
  box.ondragleave = () => box.classList.remove("drag");
  box.ondrop = (e) => {
    e.preventDefault();
    box.classList.remove("drag");
    const file = e.dataTransfer.files[0];
    if (file) work(() => fn(file));
  };
}
document.addEventListener("paste", (e) => {
  const file = e.clipboardData.files[0];
  if (file) {
    e.preventDefault();
    work(() => (e.target.closest("#askbox") ? askFile(file) : openFile(file)));
  }
});
async function at(i) {
  if (!page.count) return;
  i = Math.max(0, Math.min(page.count - 1, i));
  const data = await call("cell", { index: i });
  cell = i;
  $("index").value = cell + 1;
  $("cell").src = png(data.cell);
  tools("inspector");
  if (page.boxes) $("show").checked = true;
  render();
}
op("inspect", async () => {
  if ($("inspector").hidden) await at(cell);
  else tools(null);
});
op("prev", () => at(cell - 1));
op("next", () => at(cell + 1));
$("index").onchange = () =>
  work(() => at(Math.round(Number($("index").value)) - 1));
$("show").onchange = render;
on("change", () => $("inkFile").click());
async function edit(value) {
  await display(await call("edit", { index: cell, image: value }));
}
choose("inkFile", async (file) => {
  const input = await source(file);
  if (input.kind !== "image")
    throw Error(lang("Replace with an image.", "请上传替换图像。"));
  await edit(input.value);
});
op("remove", () => edit(null));
on("region", () => tools($("clipper").hidden ? "clipper" : null));
function point(e) {
  const rect = picture.getBoundingClientRect();
  const scale = (x, size) => Math.min(size, Math.max(0, Math.round(size * x)));
  return [
    scale((e.clientX - rect.left) / rect.width, picture.width),
    scale((e.clientY - rect.top) / rect.height, picture.height),
  ];
}
picture.onpointerdown = (e) => {
  if (pending || !page) return;
  const [x, y] = point(e);
  if (!$("clipper").hidden) {
    anchor = [x, y];
    picture.setPointerCapture(e.pointerId);
  } else if ($("show").checked && page.boxes) {
    const i = page.boxes.findIndex(
      ([l, t, r, b]) => x >= l && x < r && y >= t && y < b,
    );
    if (i >= 0) work(() => at(i));
  }
};
picture.onpointermove = (e) => {
  if (!anchor) return;
  const [x, y] = point(e),
    [u, v] = anchor;
  clip = [Math.min(x, u), Math.min(y, v), Math.max(x, u), Math.max(y, v)];
  render();
};
picture.onpointerup = picture.onpointercancel = () => {
  anchor = null;
};
op("getClip", async () => {
  if (!clip) throw Error(lang("Drag a rectangle first.", "请先拖出一个区域。"));
  const r = await call("region", { rect: clip });
  download(r.name, r.file);
});
op("getPage", () => save("page"));
async function sample(name, part, num) {
  const ext = part === "page" ? "png" : "jpg";
  const res = await fetch(
    "/examples/" + name + "-" + part + "-" + num + "." + ext,
  );
  if (!res.ok) throw Error(lang("Sample unavailable.", "找不到示例。"));
  return source(await res.blob());
}
async function demo(name, v = 0, q = 0) {
  const [a, b] = await Promise.all([
    sample(name, "page", v),
    sample(name, "question", q),
  ]);
  await openPage(a);
  version = v;
  questionNumber = q;
  example = name;
  attach(b);
  show("flip", true);
  show("otherQ", true);
}
op("demo", () => demo($("example").value));
op("flip", async () => {
  const name = example;
  const next = 1 - version;
  await openPage(await sample(name, "page", next));
  version = next;
  example = name;
  show("flip", true);
  show("otherQ", true);
});
op("otherQ", async () => {
  const next = 1 - questionNumber;
  attach(await sample(example, "question", next));
  questionNumber = next;
});

function remember(item) {
  if (!item) return;
  history.push(item);
  if (history.length > 8) history.shift();
  show("history", true);
  const last = $("last");
  last.replaceChildren();
  for (const m of history) {
    const p = document.createElement("p");
    const strong = document.createElement("strong");
    strong.textContent = m.ask;
    p.append(
      strong,
      document.createElement("br"),
      document.createTextNode(m.say),
    );
    last.append(p);
  }
}
function output(result, caption) {
  remember(current);
  answer = result.answer;
  const a = answer;
  const reading =
    a.text === null
      ? lang("No complete UTF-8 reading", "无法完整解码")
      : a.text.trim()
        ? a.text
        : lang("No visible words", "没有可见文字");
  current = { ask: caption, say: reading };
  show("empty", false);
  show("output", true);
  show("forget", true);
  put(
    "position",
    lang("Turn ", "第 ") +
      result.turn +
      lang("", " 轮") +
      " · " +
      a.cells +
      lang(a.cells === 1 ? " mark" : " marks", " 个字形"),
  );
  $("stop").classList.toggle("incomplete", !a.complete || !a.text?.trim());
  put(
    "stop",
    a.stop === "cap"
      ? lang("Limit reached", "已达到上限")
      : !a.complete
        ? lang("Invalid reading", "无法解码")
        : !a.text.trim()
          ? lang("Empty", "空白")
          : lang("Stopped", "自然结束"),
  );
  $("joined").src = png(a.joined);
  $("raw").src = png(a.raw);
  put("reading", reading);
  show("copy", !!a.text?.trim());
  show("reuse", !!a.cells);
  show("quote", !!a.quote);
  if (a.quote) {
    const count = a.quote.boxes.length;
    show("getQuote", !!count);
    show("quoteImage", !!count);
    $("quoteImage").src = png(a.quote.image);
    put(
      "quoteNote",
      count
        ? count +
            lang(
              (count === 1 ? " original crop." : " original crops.") +
                " The selector reads only this question and page.",
              " 个原始片段。选取只依据本轮问题和原页。",
            )
        : lang("No region selected.", "未选出区域。"),
    );
  }
  put(
    "stats",
    a.steps +
      lang(a.steps === 1 ? " decision" : " decisions", " 步") +
      " · " +
      a.positions +
      lang(" input positions", " 个输入位置") +
      " · " +
      a.reused +
      lang(" reused", " 个复用") +
      " · " +
      lang("first step ", "首步 ") +
      (a.first_s * 1000).toFixed(0) +
      " ms · " +
      lang("stream ", "写出耗时 ") +
      a.stream_s.toFixed(2) +
      " s · " +
      a.stop,
  );
  show("questionSeen", !!a.question);
  if (a.question) $("seen").src = png(a.question.image);
  show("followLabel", result.can_follow);
  $("follow").checked = result.can_follow;
  render();
}
let lastEntry = null,
  bookNote = "";
function bookVisible(live) {
  releaseTrace();
  show("entryView", live);
  show("recallBook", !live && !!lastEntry);
  show("forget", !live && history.length > 0);
  show("output", !live && !!answer);
  show("empty", !live && !answer);
}
on("closeBook", () => {
  if (!pending) bookVisible(false);
});
on("recallBook", () => {
  if (!pending) bookVisible(true);
});
function bookDemo(name) {
  attach();
  $("inlineMode").checked = name === "interleave";
  $("question").value =
    name === "interleave"
      ? lang(
          "For 牛, show the original oracle bone form, type its Mandarin reading, then show the original seal form.",
          "查牛字，请先给我甲骨文的原图，再写出拼音，最后给我篆文的原图。",
        )
      : name === "water"
        ? lang(
            "Show the character 水 in oracle bone and seal script, then give its Mandarin reading.",
            "请按顺序给我看水字的甲骨文、篆文和拼音。",
          )
        : name === "ox"
          ? lang(
              "For 牛, show me oracle bone script first, then seal script, then pinyin.",
              "牛字的甲骨文和篆文是什么样的？先给甲骨文，再给篆文，最后写拼音。",
            )
          : lang(
              "Which parts make up the word nautical?",
              "请给我看 nautical 这个词的构成部分。",
            );
  $("question").focus();
}
on("bookSign", () => bookDemo("ox"));
on("interleave", () => bookDemo("interleave"));
function entryTitle(mixed) {
  put(
    "entryHeading",
    mixed
      ? lang("TYPE AND PICTURES", "文字与原图")
      : lang("BOOK EXCERPTS", "图典摘录"),
  );
}
on("bookWater", () => bookDemo("water"));
on("bookWord", () => bookDemo("nautical"));
function rowPreview(raw) {
  const img = new Image();
  img.src = png(raw);
  img.alt = lang("Original mark", "原始图像");
  const fig = document.createElement("figure");
  fig.append(img);
  img.onload = () =>
    fig.classList.add(img.naturalWidth > 140 ? "long" : "opaque");
  $("rows").append(fig);
  return fig;
}
function paintBook(entry) {
  entryTitle(entry.mixed);
  $("entryLog").open = false;
  releaseTrace();
  if (entry.question) $("seenQuery").src = png(entry.question);
  show("getTitle", !entry.scan);
  show("seenTitle", !entry.scan);
  if (!entry.scan) $("seenTitle").src = png(entry.titleInk);
  put(
    "sourceSummary",
    entry.scan
      ? lang("Selections and coordinates", "选择顺序与原页位置")
      : lang("Headword, actions and sources", "查看词头、选择顺序和来源"),
  );
  put(
    "entryName",
    entry.scan ? lang("On your page", "原页摘图") : entry.title || "—",
  );
  put(
    "entryDecision",
    [
      entry.scan
        ? lang("Automatic cuts on the displayed page", "本页自动裁切")
        : bookNote,
      entry.headStop,
      entry.actions?.map((k) => k ?? lang("type", "文字")).join(" → "),
      entry.stop,
      entry.elapsed.total_s.toFixed(2) + " s",
    ]
      .filter(Boolean)
      .join(" · "),
  );
  const msg = {
    no_plate: lang(
      "No script table detected. Try a whole illustrated page.",
      "没有检测到字形表。请使用完整图页。",
    ),
    no_column: lang("No column of forms detected.", "未发现成列的字形。"),
    too_many: lang(
      "More than nine drawings. This reader supports up to nine.",
      "本阅读器至多支持九个字形。",
    ),
    same_pixels: lang(
      "Two positions have the same pixels. Their addresses are ambiguous.",
      "两个位置的图像完全相同，无法区分。",
    ),
    incomplete_title: lang(
      "The reader did not finish a valid headword.",
      "未能完整写出词头。",
    ),
    unprintable: lang(
      "This record has no usable printed page.",
      "词条缺少可用图页。",
    ),
    title_absent: lang(
      "No such headword in this edition.",
      "本版未收录此词头。",
    ),
    opened:
      entry.stop === "cap"
        ? lang("Limit reached. Incomplete reply.", "已达上限，回答未完成。")
        : entry.mixed && !entry.valid
          ? lang(
              "Incomplete text at a picture boundary.",
              "出现不完整的文字编码。",
            )
          : entry.patches?.length
            ? entry.mixed
              ? lang("Model writing and source labels", "模型书写与来源标注")
              : entry.scan
                ? lang("Original drawings from your page", "从原页中摘取的字形")
                : lang("From the local collection", "本机藏书摘录")
            : lang("Stopped without a quotation.", "未摘录任何内容。"),
  };
  put("entryStage", msg[entry.status]);
  const list = $("rows");
  list.replaceChildren();
  const notes = $("provenance");
  notes.replaceChildren();
  show("entryOptions", !!entry.page);
  for (const key of ["getMarks", "getIllustration", "answerSource"])
    show(key, !!entry.patches?.length);
  if (entry.page) {
    $("printedEntry").src = png(entry.page);
    entry.patches.forEach((img, i) => {
      const slot = entry.index[entry.actions[i] - 1];
      const box = rowPreview(img);
      const lab = document.createElement("figcaption");
      if (entry.mixed && entry.actions[i] === null) {
        box.classList.add("typedRun");
        lab.textContent = lang("Written by the model", "模型书写");
        const el = document.createElement("p");
        el.textContent =
          entry.segments[i].text ??
          lang("Invalid byte sequence", "不完整的字节序列");
        box.append(lab);
        const heading = document.createElement("strong");
        heading.textContent = lab.textContent;
        notes.append(heading, el);
        return;
      }
      if (entry.scan) {
        const rect = entry.source_boxes[entry.actions[i] - 1];
        lab.textContent = lang("Drawing ", "原图 ") + entry.actions[i];
        const note = document.createElement("p");
        note.textContent = lab.textContent + " · " + rect.join(", ") + " px";
        notes.append(note);
        box.tabIndex = 0;
        box.append(lab);
        box.title = lang("Locate on this page", "查看原页位置");
        for (const name of ["mouseenter", "focus", "click"])
          box.addEventListener(name, () => traceDrawing(entry, i));
        for (const name of ["mouseleave", "blur"])
          box.addEventListener(name, releaseTrace);
        return;
      }
      lab.textContent =
        (entry.mixed ? lang("Original ", "原图 ") : "") +
        entry.actions[i] +
        " · " +
        slot.label;
      box.append(lab);
      const el = document.createElement("p");
      const cited = slot.addresses
        .map((a) =>
          [a.source, a.title, a.location, a.id]
            .filter((v) => v != null)
            .map((v) => (typeof v === "object" ? JSON.stringify(v) : String(v)))
            .join(" · "),
        )
        .join(" / ");
      el.textContent = lab.textContent + (cited ? " — " + cited : "");
      notes.append(el);
    });
  }
  show("entryLog", true);
  show("seenQuery", !!entry.question);
}
async function illustrate(source) {
  show("choice", false);
  const item = question || text($("question").value);
  if (item.kind === "text" && !item.value.trim())
    throw Error(lang("Type or upload a question.", "请输入问题或上传图片。"));
  bookVisible(true);
  for (const k of ["entryOptions", "seenQuery", "entryLog"]) show(k, false);
  put("entryName", "");
  const mixed = $("inlineMode").checked;
  entryTitle(mixed);
  put("entryStage", lang("Reading the question…", "正在读图…"));
  $("rows").replaceChildren();
  if (matchMedia("(max-width:780px)").matches)
    $("answers").scrollIntoView({ block: "start" });
  try {
    const data = await call(source, { question: item, mixed });
    lastEntry = data.consultation;
    paintBook(lastEntry);
  } catch (e) {
    if (lastEntry) paintBook(lastEntry);
    else bookVisible(false);
    throw e;
  }
}
op("book", () => illustrate("book"));
op("scan", () => illustrate("scan"));
op("getEntry", () => save("book"));
op("getLeaf", () => save("entry"));
op("getMarks", () => save("marks"));
op("getIllustration", () => save("illustration"));
op("answerSource", async () => {
  await display(await call("book-reply"));
  attach();
  $("question").focus();
});
op("getTitle", () => save("title"));
op("discuss", async () => {
  await display(await call("entry"));
  attach();
  $("question").focus();
});
async function ask() {
  const item = question || text($("question").value);
  if (item.kind === "text" && !item.value.trim())
    throw Error(lang("Type or upload a question.", "请提问或上传图片。"));
  if (!$("pageInput").hidden)
    throw Error(
      lang("Print or cancel the page first.", "请先将文字制成字形，或取消。"),
    );
  const title =
    item.kind === "text"
      ? item.value
      : lang("Pictured question ", "图片问题 ") + String(history.length + 1);
  const follow = !$("followLabel").hidden && $("follow").checked;
  const quote = !$("selectLabel").hidden && $("select").checked;
  bookVisible(false);
  put("progress", lang("Reading…", "阅读中…"));
  $("strokes").replaceChildren();
  show("busy", true);
  show("empty", false);
  show("output", false);
  if (matchMedia("(max-width:780px)").matches)
    $("answers").scrollIntoView({ block: "start" });
  try {
    show("choice", false);
    const data = await call(autoMode() ? "auto" : "ask", {
      question: item,
      typed: !question && $("direct").checked,
      follow,
      quote,
      limit: Number($("limit").value),
    });
    if (data.consultation) {
      lastEntry = data.consultation;
      bookVisible(true);
      paintBook(lastEntry);
    } else {
      output(data, title);
      if (!question) $("question").value = "";
    }
  } catch (e) {
    bookVisible(false);
    throw e;
  } finally {
    show("busy", false);
    if ($("entryView").hidden) {
      show("empty", !answer);
      show("output", !!answer);
    }
  }
}
op("ask", ask);
$("question").onkeydown = (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    work(ask);
  }
};
op("forget", async () => {
  await call("forget");
  clearTurns();
});
op("saveAnswer", () => save("output"));
op("saveAll", () => save("reply"));
op("getQuote", () => save("selector"));
on("savePng", () => download("answer.png", answer.joined));
op("reuse", async () => {
  const packet = await call("download", { kind: "output" });
  await openPage({ kind: "glyphs", value: packet.file });
  attach();
  $("question").focus();
});
op("copy", async () => {
  await navigator.clipboard.writeText(answer.text);
  put("copy", lang("Copied", "已复制"));
  setTimeout(() => put("copy", lang("Copy text", "复制文字")), 1400);
});
window.addEventListener("pagehide", () => {
  if (ready)
    fetch("/turn", {
      method: "POST",
      keepalive: true,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ op: "leave", session }),
    }).catch(() => {});
});
window.addEventListener("pageshow", (e) => {
  if (e.persisted) location.reload();
});
window.addEventListener("resize", render);
work(async () => {
  const about = await call("hello");
  hasSelector = about.selector;
  hasScans = !!about.scans;
  if (about.automatic) {
    show("autoLabel", true);
    $("autoMode").checked = about.automatic.recommended;
    put(
      "autoGuide",
      (about.automatic.recommended
        ? ""
        : lang("Experimental. ", "试验功能。")) +
        lang(
          "The question image selects writing, original marks, or a transcription with optional pictures. For book requests, an open page replaces the index.",
          "模型看问题的图像决定写字、摘取原图，或照录文字并配图。查询字形时优先使用打开的页面。",
        ),
    );
    mode();
  }
  if (about.library) {
    show("book", true);
    show("shelf", true);
    const b = about.library;
    bookNote =
      (b.arm === "untouched"
        ? lang("original backbone", "原始主干")
        : lang("trained book reader", "图典阅读模型")) +
      " · " +
      (b.weights || b.base).slice(0, 12);
    if (b.inline) {
      show("inlineOptions", true);
      bookNote +=
        " · " +
        lang("mixed option ", "图文选项 ") +
        b.inline.law +
        " " +
        b.inline.weights.slice(0, 12);
    }
    if (b.characters) {
      show("moreCharacters", true);
      show("bookWater", true);
      bookNote +=
        " · " +
        lang("local edition", "本机增订版") +
        " " +
        b.characters.slice(0, 12);
    }
  }
  const m = about.model;
  put("model", m.source.split("/").at(-1) + " · " + m.model + " · " + m.device);
  put(
    "build",
    m.source +
      " · " +
      m.model +
      " · " +
      m.parameters.toLocaleString() +
      lang(" parameters", " 个参数") +
      (m.adapter ? " · " + m.adapter.slice(0, 12) : ""),
  );
  ready = true;
  const name = query.get("sample");
  if (about.library?.characters && name === "water") bookDemo(name);
  if (about.library?.inline && name === "interleave") bookDemo(name);
  if (about.library && (name === "ox" || name === "nautical")) bookDemo(name);
  if ([...$("example").options].some((t) => t.value === name)) {
    $("example").value = name;
    await demo(
      name,
      Number(query.get("page") === "1"),
      Number(query.get("question") === "1"),
    );
  }
});
