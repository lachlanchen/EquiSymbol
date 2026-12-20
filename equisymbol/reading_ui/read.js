"use strict";
const $ = (id) => document.getElementById(id);
const query = new URLSearchParams(location.search);
const zh = query.has("lang")
  ? query.get("lang") === "zh"
  : navigator.language.startsWith("zh");
const tr = (en, cn) => (zh ? cn : en);
const id = crypto.randomUUID().replaceAll("-", "");
let state = {},
  busy = false,
  source = null,
  question = null,
  target = "page",
  note = null;
const promptBox = $("question");
function make(tag, parent, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  parent.append(n);
  return n;
}
function image(el, data, alt, cls = "") {
  const im = make("img", el, cls);
  im.src = "data:image/png;base64," + data;
  im.alt = alt;
  return im;
}
function refresh() {
  $("send").disabled = busy || !state.tab;
  $("reset").disabled = busy;
  for (const n of document.querySelectorAll(
    "#composer button,#options input,#options select,.actions button,#examples button",
  ))
    n.disabled = busy || !state.tab;
  promptBox.hidden = !!question;
  promptBox.disabled = busy;
  $("pageTag").hidden = !source;
  $("questionTag").hidden = !question;
  $("examplePage").hidden = note === null;
  $("followBox").hidden = !state.follow || !!source;
  if (source || !state.follow) $("follow").checked = false;
}
function fail(err) {
  $("pending").textContent = "";
  $("error").textContent = err?.message || String(err);
}
function loading(active) {
  busy = active;
  refresh();
  if (active) $("error").textContent = "";
  else $("pending").textContent = "";
}
async function call(op, body = {}, event = () => {}) {
  const res = await fetch("/turn", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session: id,
      op,
      tab: state.tab,
      revision: state.revision,
      ...body,
    }),
  });
  if (!res.ok)
    throw Error(
      tr(
        "Could not send this request. Check the file size and connection.",
        "发送失败，请检查文件大小和连接。",
      ),
    );
  const pipe = res.body.getReader(),
    decoder = new TextDecoder();
  let text = "",
    done = false;
  while (!done) {
    const r = await pipe.read();
    done = r.done;
    text += decoder.decode(r.value, { stream: !done });
    const lines = text.split("\n");
    text = lines.pop();
    for (const line of lines) {
      if (!line) continue;
      const rec = JSON.parse(line);
      if (rec.event === "error") throw Error(rec.message);
      if (rec.event === "done") return rec;
      event(rec);
    }
  }
  throw Error(tr("The stream ended before the last mark.", "字形流提前中断。"));
}
function attach(kind, value, name) {
  if (kind === "page") {
    source = value;
    note = null;
    $("pageTag").firstElementChild.textContent =
      tr("Page · ", "书页 · ") + name;
  } else {
    question = value;
    $("questionTag").firstElementChild.textContent =
      tr("Question · ", "问题 · ") + name;
  }
  refresh();
}
function asData(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onerror = () => reject(Error(tr("Unreadable file", "无法读取文件")));
    r.onload = () => resolve(r.result.split(",")[1]);
    r.readAsDataURL(file);
  });
}
async function loadFile(file, kind) {
  if (!file || busy) return;
  loading(true);
  try {
    if (file.size > 32 * 1024 * 1024 || file.size < 1)
      throw Error(tr("Use a file of up to 32 MiB.", "文件大小上限为 32 MiB。"));
    let payload;
    if (file.name.toLowerCase().endsWith(".json")) {
      const doc = JSON.parse(await file.text());
      if (doc.kind === "positioned") payload = doc;
      else if (doc.ids && doc.vocabulary)
        payload = { kind: "tokens", value: doc };
      else
        throw Error(
          tr(
            "Choose an exported page or token list.",
            "请打开已导出的页面或符号列表。",
          ),
        );
    } else
      payload = {
        kind: file.name.toLowerCase().endsWith(".eqg") ? "glyphs" : "image",
        value: await asData(file),
      };
    attach(kind, payload, file.name);
  } catch (e) {
    fail(e);
  } finally {
    loading(false);
  }
}
async function showNote(number) {
  if (busy) return;
  loading(true);
  try {
    const r = await fetch("/examples/train-page-" + number + ".png");
    if (!r.ok) throw Error("Missing note");
    const value = await asData(await r.blob());
    attach(
      "page",
      { kind: "image", value },
      tr("Travel note ", "行程便条 ") + (number ? "B" : "A"),
    );
    $("note").src = "data:image/png;base64," + value;
    note = number;
    if (!promptBox.value.trim())
      promptBox.value = "周六早上，李明坐火车去了哪里？只回答城市名。";
  } catch (e) {
    fail(e);
  } finally {
    loading(false);
    promptBox.focus();
  }
}
function displayLayer(parent, field, item) {
  const panel = make("div", parent, "preview");
  const regions = item.regions;
  const count = regions ? regions.length : item.info.cells;
  make(
    "div",
    panel,
    "stats",
    field +
      " · " +
      count +
      tr(regions ? " regions" : " glyphs", regions ? " 个区域" : " 个字形"),
  );
  const im = image(panel, item.preview, field);
  if (regions && regions.length) {
    const label = make("label", panel);
    const browse = make("input", label);
    browse.type = "checkbox";
    make("span", label, "", tr("Show regions", "标出自动定位的区域"));
    const cv = make("canvas", panel);
    cv.hidden = true;
    browse.onchange = () => {
      if (!im.naturalWidth) {
        browse.checked = false;
        return;
      }
      cv.hidden = !browse.checked;
      im.hidden = browse.checked;
      if (cv.hidden) return;
      cv.width = im.naturalWidth;
      cv.height = im.naturalHeight;
      const ctx = cv.getContext("2d");
      ctx.drawImage(im, 0, 0);
      const [w, h] = item.info.size;
      ctx.scale(cv.width / w, cv.height / h);
      ctx.lineWidth = (1.7 * w) / cv.width;
      ctx.strokeStyle = "#b43c05";
      for (const [x, y, r, b] of regions) ctx.strokeRect(x, y, r - x, b - y);
    };
  }
}
function archive(field, input) {
  const page = input.kind === "positioned";
  const raw = page
    ? JSON.stringify(input)
    : Uint8Array.from(atob(input.value), (c) => c.charCodeAt(0));
  const url = URL.createObjectURL(
    new Blob([raw], {
      type: page ? "application/json" : "application/octet-stream",
    }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = "equisymbol-" + field + (page ? ".json" : ".eqg");
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
function addAction(parent, label, f) {
  const button = make("button", parent, "", label);
  button.onclick = async () => {
    if (busy) return;
    loading(true);
    try {
      await f();
    } catch (e) {
      fail(e);
    } finally {
      loading(false);
    }
  };
}
async function save(field) {
  const r = await call("save", { field });
  archive(field, r.input);
}
function details(parent, title) {
  const d = make("details", parent, "trace");
  make("summary", d, "", title);
  return d;
}
function newTurn(label) {
  const turn = make("article", $("feed"), "turn");
  make("div", turn, "user", label);
  make("div", turn, "who", "EquiSymbol");
  const response = make("div", turn, "response");
  const status = make("div", response, "stats", tr("Reading…", "阅读中…"));
  const first = make("div", response, "stream");
  const info = details(response, tr("Input layers", "输入图层"));
  return { turn, response, status, first, info };
}
function listen(t, evt) {
  if (evt.event === "reading") {
    const route =
      evt.path === "vision"
        ? tr("Vision", "看图")
        : tr("Exact glyph readback", "字形精确回读");
    t.status.textContent = route + tr(" · Reading…", " · 阅读中…");
    t.route = route;
    displayLayer(t.info, tr("Question", "问题"), evt.question);
    if (evt.source) displayLayer(t.info, tr("Page", "书页"), evt.source);
  } else if (evt.event === "mark") {
    if (evt.image) image(t.first, evt.image, String(evt.index + 1));
    t.status.textContent = tr("Writing · ", "书写中 · ") + (evt.index + 1);
    t.first.scrollTop = t.first.scrollHeight;
  }
}
function showOptics(t, answer) {
  const reading = answer.view?.print;
  if (reading) {
    const name = {
      marks: tr("Proposed glyphs", "估读字形"),
      photo: tr("Original image", "原图"),
      together: tr("Image and proposed glyphs", "原图和估读字形"),
    };
    t.route = name[reading.used];
  }
  for (const [key, reading] of Object.entries(answer.optics)) {
    const field =
      key === "question" ? tr("Question", "问题") : tr("Page", "书页");
    const info = details(
      t.response,
      field + tr(" · Character cuts", " · 单字切分"),
    );
    if (!reading.preview) {
      make(
        "p",
        info,
        "stats",
        tr(
          "The character layer was unavailable. The original image was kept.",
          "无法分字，原图已保留。",
        ),
      );
      continue;
    }
    displayLayer(info, tr("Deskewed view", "校正视图"), reading);
    if (reading.coverage !== null) {
      make(
        "p",
        info,
        "stats",
        tr("Detected ink inside cuts", "切分区内的已检测笔画") +
          " · " +
          (100 * reading.coverage).toFixed(1) +
          "%",
      );
    }
    if (reading.proposed) {
      make(
        "p",
        info,
        "stats",
        tr("Optical reading · may contain mistakes", "估读结果 · 可能有误"),
      );
      const proposal = make("div", info, "translated", reading.proposed);
      proposal.dir = "auto";
    }
    const actions = make("div", info, "actions");
    if (reading.cells) {
      addAction(actions, tr("Save original cuts", "保存原始切片"), () =>
        save(key + "-crops"),
      );
    }
    if (reading.proposed) {
      addAction(actions, tr("Save proposed glyphs", "保存估读字形"), () =>
        save(key + "-proposed"),
      );
      addAction(actions, tr("Use as question", "用作问题"), async () => {
        const ret = await call("save", { field: key + "-proposed" });
        attach("question", ret.input, tr("Optical reading", "估读字形"));
      });
    }
  }
}
function finish(t, result) {
  const previousNote = note,
    previousText = promptBox.value;
  const a = result.answer;
  for (const other of document.querySelectorAll(".actions")) other.remove();
  if (a.optics) showOptics(t, a);
  t.status.remove();
  const before = details(
    t.response,
    tr("First marks, before readback", "回读前的原始笔画"),
  );
  before.appendChild(t.first);
  const strip = image(
    t.response,
    a.preview,
    tr("Answer glyph stream", "回答字形流"),
    "strip",
  );
  t.response.prepend(strip);
  const transcript = make(
    "div",
    t.response,
    "translated",
    a.text === null ? tr("No exact spelling.", "没有精确的编码。") : a.text,
  );
  strip.after(transcript);
  const stats = make(
    "div",
    t.response,
    "stats",
    t.route +
      " · " +
      a.cells +
      tr(" glyphs", " 个字形") +
      " · " +
      a.count +
      tr(" decisions", " 步") +
      " · " +
      a.seconds.toFixed(2) +
      " s",
  );
  transcript.after(stats);
  if (a.decision)
    make(
      "span",
      stats,
      "",
      a.decision.update_applied
        ? tr(" · adapted", " · 视觉更新开启")
        : tr(" · base", " · 原始主干"),
    );
  const tag = make(
    "div",
    t.response,
    a.complete ? "stats ok" : "stats fault",
    a.complete
      ? tr("Complete", "正常结束")
      : a.stop === "cap"
        ? tr("Incomplete · decision limit reached", "未完成 · 已达到步数上限")
        : tr("Unresolved spelling", "无法完整回读"),
  );
  stats.after(tag);
  const actions = make("div", t.response, "actions");
  if (previousNote !== null && !question) {
    const change = make(
      "button",
      actions,
      "",
      tr("Try the other note", "换一张便条再问"),
    );
    change.onclick = () => {
      if (busy) return;
      promptBox.value = previousText;
      question = null;
      showNote(1 - previousNote);
    };
  }
  if (result.page)
    addAction(actions, tr("Reopen page", "重新放入书页"), async () => {
      const ret = await call("save", { field: "page" });
      attach("page", ret.input, tr("Current page", "当前书页"));
    });
  if (a.cells) {
    addAction(actions, tr("Save answer · EQG", "保存回答 · EQG"), () =>
      save("answer"),
    );
    addAction(actions, tr("Use as page", "用作书页"), async () => {
      const ret = await call("save", { field: "answer" });
      attach("page", ret.input, tr("Last answer", "上次回答"));
      question = null;
      promptBox.value = "";
      promptBox.focus();
    });
  }
  addAction(actions, tr("Save question", "保存问题"), () => save("question"));
  if (result.page)
    addAction(actions, tr("Save page", "保存书页"), () => save("page"));
  if (t.first.childElementCount)
    addAction(actions, tr("Save first marks", "保存原始笔画"), () =>
      save("decisions"),
    );
}
async function send() {
  if (busy || !state.tab) return;
  const value = question || { kind: "text", value: promptBox.value };
  if (!question && !value.value.trim()) {
    promptBox.focus();
    return;
  }
  const label = question
    ? $("questionTag").firstElementChild.textContent
    : value.value;
  const follow = $("follow").checked && state.follow;
  loading(true);
  $("intro").hidden = $("examples").hidden = true;
  const t = newTurn(label);
  t.turn.scrollIntoView({ block: "nearest" });
  try {
    const result = await call(
      "ask",
      {
        question: value,
        page: source,
        follow,
        sight: $("sight").checked,
        limit: Number($("limit").value),
      },
      (e) => listen(t, e),
    );
    finish(t, result);
    state = result;
    $("follow").checked = result.follow;
    question = source = note = null;
    promptBox.value = "";
    if (!result.follow && result.page)
      make(
        "p",
        t.response,
        "stats",
        tr(
          "The next question starts a new reading. Attach a page again if needed.",
          "下个问题将开启新的阅读。如有需要，请重新放入书页。",
        ),
      );
  } catch (e) {
    t.status.textContent = tr("Could not finish this turn", "本轮没有完成");
    t.status.className = "fault";
    fail(e);
  } finally {
    loading(false);
    promptBox.focus({ preventScroll: true });
    t.turn.scrollIntoView({ block: "nearest" });
  }
}
async function reset() {
  if (busy) return;
  loading(true);
  try {
    state = await call("hello");
    $("status").textContent = tr("Local", "本机");
    $("model").textContent =
      state.model.source +
      " · " +
      state.model.model +
      " · " +
      state.model.device;
    document.body.classList.add("ready");
    $("feed").replaceChildren();
    $("follow").checked = false;
    question = source = note = null;
    promptBox.value = "";
    $("intro").hidden = $("examples").hidden = false;
  } catch (e) {
    fail(e);
  } finally {
    loading(false);
    promptBox.focus();
  }
}
if (zh) {
  document.documentElement.lang = "zh-Hans";
  document.body.lang = "zh";
  for (const e of document.querySelectorAll("[data-zh]")) {
    if (e === promptBox) e.placeholder = e.dataset.zh;
    else e.textContent = e.dataset.zh;
  }
  $("language").textContent = "English";
}
$("language").onclick = () => {
  location.search = "?lang=" + (zh ? "en" : "zh");
};
for (const [button, role] of [
  ["addPage", "page"],
  ["addQuestion", "question"],
]) {
  $(button).onclick = () => {
    target = role;
    $("open").value = "";
    $("open").click();
  };
}
$("open").onchange = () => loadFile($("open").files[0], target);
$("dropPage").onclick = () => attach("page", null, "");
$("dropQuestion").onclick = () => attach("question", null, "");
$("send").onclick = send;
$("reset").onclick = reset;
promptBox.onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    send();
  }
};
window.addEventListener("paste", (e) => {
  if (e.clipboardData.files.length) {
    e.preventDefault();
    loadFile(e.clipboardData.files[0], "page");
  }
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  loadFile(e.dataTransfer.files[0], "page");
});
$("translation").onclick = () => {
  promptBox.value = tr(
    "Translate into Chinese: The last train leaves at seven.",
    "请译成英文，末班车七点开。",
  );
  promptBox.focus();
};
$("origin").onclick = () => {
  promptBox.value = tr(
    "How did the Chinese character 水 change over time? Explain briefly in English.",
    "水字的形状从甲骨文到楷书有哪些变化？",
  );
  promptBox.focus();
};
$("compare").onclick = () => showNote(0);
$("swap").onclick = () => showNote(1 - note);
window.addEventListener("pagehide", () => {
  if (state.tab && !busy)
    navigator.sendBeacon(
      "/turn",
      new Blob([JSON.stringify({ op: "leave", session: id, tab: state.tab })], {
        type: "application/json",
      }),
    );
});
reset();
