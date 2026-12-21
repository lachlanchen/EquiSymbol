"use strict";
const by = (id) => document.getElementById(id),
  enc = (str) => "data:image/png;base64," + str;
const session = [...crypto.getRandomValues(new Uint8Array(16))]
  .map((k) => k.toString(16).padStart(2, "0"))
  .join("");
let state = {},
  question = false,
  page = null,
  imageName = "",
  active = 0,
  busy = false,
  views = [],
  online = false,
  mode = "page";
const loc = new URLSearchParams(location.search).get("lang");
let zh = loc === "zh" || (loc !== "en" && navigator.language.startsWith("zh"));
const say = (en, cn) => (zh ? cn : en);
function add(tag, parent, cls, text) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  parent.appendChild(el);
  return el;
}
function connect(on) {
  online = on;
  by("status").dataset.state = on ? "on" : "off";
  by("online").textContent = on
    ? say("Ready", "已就绪")
    : say("Disconnected", "连接已断开");
}
function labels() {
  document.documentElement.lang = zh ? "zh" : "en";
  document.querySelectorAll("[data-z]").forEach((el) => {
    if (!el.dataset.en) el.dataset.en = el.textContent;
    el.textContent = zh ? el.dataset.z : el.dataset.en;
    if (el.tagName === "H1" && !zh) {
      el.textContent = "What would you";
      el.appendChild(document.createElement("br"));
      el.append("like to read?");
    }
  });
  document.querySelectorAll("[data-placeholder]").forEach((el) => {
    if (!el.dataset.en) el.dataset.en = el.placeholder;
    el.placeholder = zh ? el.dataset.placeholder : el.dataset.en;
  });
  by("language").textContent = zh ? "English" : "中文";
  if (online) connect(true);
  if (page) updatePaper();
  refresh();
}
function refresh() {
  const doc = by("document").checked && !!page;
  if (!page) by("document").checked = false;
  by("source").alt = say("Source", "原稿");
  by("document").disabled = busy || !page;
  by("visual").disabled = busy || doc;
  by("limit").disabled = busy || doc;
  by("query").placeholder = question
    ? say("Optional words after the picture…", "可在图片后添加问题…")
    : say("Ask a question…", "输入问题…");
  by("fileBox").hidden = !question;
  by("send").disabled =
    busy || !online || (!question && !by("query").value.trim());
  by("followBox").hidden = !state.follow || doc;
  if (!state.follow || doc) by("follow").checked = false;
  by("remove").hidden = by("seen").hidden = !page;
  by("empty").hidden = !!page || !by("pasting").hidden;
  by("optional").hidden = !!page;
  by("prev").disabled = busy || active <= 0;
  by("next").disabled = busy || !page || active >= page.n - 1;
  const old = by("view").value;
  const options = {
    whole: say("896 · Standard", "896 · 标准"),
    full1280: say("1280 · Fine", "1280 · 精细"),
    full2560: say("2560 · Finest", "2560 · 高清"),
    field: say("Second look", "二次观察"),
    variable: say("Variable area", "自适应区域"),
  };
  by("view").replaceChildren();
  for (const id of views)
    if (doc || !["field", "variable"].includes(id)) {
      const item = add("option", by("view"), "", options[id]);
      item.value = id;
    }
  by("view").value = Array.from(by("view").options).some((v) => v.value === old)
    ? old
    : "whole";
}
function wait(flag) {
  busy = flag;
  document
    .querySelectorAll("button,select,textarea,input")
    .forEach((el) => (el.disabled = flag));
  refresh();
}
function message(e) {
  by("alert").textContent = e?.message || String(e);
}
async function transaction(fn) {
  if (busy) return;
  by("alert").textContent = "";
  wait(true);
  try {
    return await fn();
  } catch (e) {
    message(e);
  } finally {
    wait(false);
  }
}
async function call(op, args = {}, onEvent = () => {}) {
  const r = await fetch("/turn", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      op,
      session,
      tab: state.tab,
      version: state.version,
      ...args,
    }),
  });
  if (!r.ok)
    throw Error(
      say(
        "The local reader rejected this request.",
        "本机阅读器拒绝了这次请求。",
      ),
    );
  const reader = r.body.getReader(),
    utf = new TextDecoder();
  let tail = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    const lines = (tail + utf.decode(value, { stream: true })).split("\n");
    tail = lines.pop();
    for (const line of lines) {
      if (!line) continue;
      const obj = JSON.parse(line);
      if (obj.event === "error") throw Error(obj.message);
      if (obj.event === "done") {
        state = { tab: obj.tab, version: obj.version, follow: obj.follow };
        return obj;
      }
      onEvent(obj);
    }
  }
  throw Error(say("The reply was interrupted.", "阅读器连接中断。"));
}
function button(parent, label, fn) {
  const el = add("button", parent, "", label);
  el.onclick = () => transaction(fn);
  return el;
}
function save(name, value, kind) {
  const content =
    kind === "json"
      ? JSON.stringify(value)
      : Uint8Array.from(atob(value), (x) => x.charCodeAt(0));
  const file = new Blob([content], {
    type:
      kind === "png"
        ? "image/png"
        : kind === "json"
          ? "application/json"
          : "application/octet-stream",
  });
  const link = document.createElement("a");
  link.download = name + "." + kind;
  link.href = URL.createObjectURL(file);
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
}
function saveStream(field, item) {
  if (item.kind === "glyphs") save(field, item.value, "eqg");
  else save(field, item, "json");
}
async function start() {
  try {
    const data = await call("hello");
    views = data.model.views;
    by("engine").textContent =
      data.model.source.split("/").pop() + " · " + data.model.device;
    connect(true);
    page = null;
    by("query").value = by("passage").value = "";
    by("feed").replaceChildren();
    by("intro").hidden = false;
    by("pasting").hidden = true;
    question = false;
    by("askPic").removeAttribute("src");
    by("source").removeAttribute("src");
    by("follow").checked = by("document").checked = false;
    refresh();
  } catch (e) {
    connect(false);
    throw e;
  }
}
function updatePaper() {
  by("pageTitle").textContent = imageName;
  by("drawLabel").hidden = !page.regions || !page.n;
  by("tools").hidden = !page.n;
  by("pageCount").textContent =
    page.n +
    " " +
    (page.regions ? say("regions", "个区域") : say("glyphs", "个字形"));
  by("pos").max = page.n;
  by("edit").maxLength = page.regions ? 64 : 2;
  by("geometry").hidden = !page.regions || !page.n;
  outline();
}
function outline() {
  if (!page?.regions || !page.n) return;
  const g = by("geometry"),
    [w, h] = page.info.size;
  const width = (g.width = by("source").naturalWidth || w),
    height = (g.height = by("source").naturalHeight || h);
  const ctx = g.getContext("2d");
  ctx.clearRect(0, 0, width, height);
  const ratio = width / Math.max(1, g.clientWidth);
  page.regions.forEach(([x, y, r, b], i) => {
    if (i !== active && !by("draw").checked) return;
    const box = [
      (x * width) / w,
      (y * height) / h,
      ((r - x) * width) / w,
      ((b - y) * height) / h,
    ];
    ctx.strokeStyle = i === active ? "#d6421c" : "#25775f99";
    ctx.lineWidth = (i === active ? 2 : 1) * ratio;
    if (i === active) {
      ctx.fillStyle = "#f782452b";
      ctx.fillRect(...box);
    }
    ctx.strokeRect(...box);
  });
}
async function select(pos) {
  if (!page?.n || !Number.isInteger(pos)) return;
  active = Math.max(0, Math.min(page.n - 1, pos));
  by("pos").value = active + 1;
  outline();
  const r = await call("inspect", { field: "page", index: active });
  by("chip").src = enc(r.image);
  by("chip").alt = r.size.join(" × ");
}
function text(value) {
  return { kind: "text", value };
}
async function put(field, item, name) {
  const input = item.kind === "text" ? text(item.value) : item;
  const result = await call("put", { field, input });
  if (field === "page") {
    page = result.view;
    active = 0;
    imageName = name;
    by("source").src = enc(page.preview);
    by("pasting").hidden = true;
    by("intro").hidden = true;
    refresh();
    updatePaper();
    await select(0);
  } else {
    question = true;
    by("fileName").textContent = name;
    by("askPic").src = enc(result.view.preview);
    by("visual").checked = false;
  }
}
async function fileItem(file) {
  if (!file || file.size > 32 * 1024 * 1024)
    throw Error(
      say("Use a file up to 32 MiB.", "请选择不超过 32 MiB 的文件。"),
    );
  if (file.name.toLowerCase().endsWith(".json")) {
    const x = JSON.parse(await file.text());
    if (
      x.kind === "sequence" ||
      x.kind === "positioned" ||
      x.kind === "tokens" ||
      x.kind === "glyphs"
    )
      return x;
    if (x.ids && x.vocabulary) return { kind: "tokens", value: x };
    throw Error(
      say(
        "Use a saved sheet or a token packet.",
        "请使用已保存的书页或编码包。",
      ),
    );
  }
  const content = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(Error("Could not open file"));
    reader.readAsDataURL(file);
  });
  return {
    kind: file.name.toLowerCase().endsWith(".eqg") ? "glyphs" : "image",
    value: content,
  };
}
function openFile(where) {
  mode = where;
  by("open").value = "";
  by("open").click();
}
async function change(input) {
  const r = await call("edit", { field: "page", index: active, input });
  page = r.view;
  by("source").src = enc(page.preview);
  by("edit").value = "";
  updatePaper();
  await select(active);
}
function showAnswer(turn, strip, status, info, event, result) {
  const a = result.answer;
  strip.className = "answer";
  strip.replaceChildren();
  const img = add("img", strip);
  img.src = enc(a.png);
  img.alt = say("Original answer glyphs", "原始答案字形");
  status.textContent =
    (a.complete
      ? say("Complete", "已完成")
      : a.stop === "cap"
        ? say("Stopped at the limit", "达到步数上限")
        : say("Undecoded", "无法精确解码")) +
    " · " +
    a.size +
    say(" glyphs", " 个字形") +
    " · " +
    a.count +
    say(" steps", " 步") +
    " · " +
    a.seconds.toFixed(2) +
    " s";
  if (!a.complete) status.classList.add("clipped");
  if (a.text) add("p", turn, "plain", a.text);
  const inspect = add("details", turn);
  add("summary", inspect, "", say("Inspect the reading", "查看阅读过程"));
  const labels = {
    readback: say("Exact glyph reading", "精确字形回读"),
    vision: say("Optical question", "图像问题"),
    document: say("Document question", "文档问题"),
    inline: say("Interleaved pictures", "图文混排"),
  };
  add(
    "p",
    inspect,
    "meta",
    (labels[a.path] || a.path) +
      " · " +
      a.positions +
      say(" positions", " 个位置") +
      " · " +
      a.reused +
      say(" reused", " 个位置复用") +
      " · " +
      say("First mark ", "首个字形 ") +
      a.first.toFixed(2) +
      " s",
  );
  if (event?.question?.preview) {
    const input = add("img", inspect);
    input.src = enc(event.question.preview);
    input.alt = say("Interpreted question", "问题字形");
  }
  if (a.region) {
    add(
      "p",
      inspect,
      "meta",
      say(
        "Enlarged area. It can contain irrelevant material.",
        "放大区域可能含有无关内容。",
      ),
    );
    const crop = add("img", inspect);
    crop.src = enc(a.region);
    crop.alt = say("Enlarged area", "放大区域");
  }
  const actions = add("div", turn, "actions"),
    tag = a.hash.slice(0, 10);
  button(actions, say("Save glyphs", "保存字形流"), () =>
    save("answer-" + tag, a.stream, "eqg"),
  );
  button(actions, say("Save PNG", "保存图片"), () =>
    save("answer-" + tag, a.png, "png"),
  );
  if (a.size) {
    button(actions, say("Read as source", "作为新原稿"), () =>
      put(
        "page",
        { kind: "glyphs", value: a.stream },
        say("Earlier answer", "上一个答案"),
      ),
    );
    button(actions, say("Reuse as question", "作为新问题"), () =>
      put(
        "question",
        { kind: "glyphs", value: a.stream },
        say("Earlier answer", "上一个答案"),
      ),
    );
  }
  if (info?.preview) {
    const d = add("details", inspect);
    add("summary", d, "", say("Source at this turn", "本轮原稿"));
    const src = add("img", d);
    src.alt = say("Source", "原稿");
    src.src = enc(info.preview);
  }
  const version = state.version;
  function saved(field) {
    return async () => {
      if (state.version !== version)
        throw Error(
          say(
            "Only the latest decision trace is available.",
            "只能导出最近一轮的决策。",
          ),
        );
      saveStream(field, (await call("save", { field })).input);
    };
  }
  const extra = add("div", inspect, "actions");
  button(extra, say("Question packet", "问题字形流"), saved("question"));
  button(extra, say("Raw decisions", "原始决策"), saved("decisions"));
  if (a.region)
    button(extra, say("Region packet", "区域字形流"), saved("region"));
}
async function ask() {
  const input = question ? undefined : text(by("query").value);
  if (!question && !input.value.trim()) return;
  const follow = by("follow").checked && state.follow,
    doc = by("document").checked;
  const q = input ? input.value : by("query").value.trim();
  const turn = add("article", by("feed"), "turn");
  const user = add("div", turn, "user", q || "");
  if (question) {
    const im = document.createElement("img");
    user.prepend(im);
    im.src = by("askPic").src;
    im.alt = say("Question", "问题");
  }
  const writer = add("div", turn, "overline");
  add("i", writer);
  add("span", writer, "", "Sightline");
  const strip = add("div", turn, "live"),
    status = add("div", turn, "writing", say("Reading…", "阅读中…"));
  by("intro").hidden = true;
  document.querySelector(".settings details").open = false;
  status.scrollIntoView({ block: "nearest" });
  let info;
  try {
    const result = await call(
      "ask",
      {
        input,
        caption: question && q ? q : undefined,
        follow: follow && !doc,
        document: doc,
        sight: by("visual").checked && !doc,
        view: by("view").value,
        limit: Number(by("limit").value),
      },
      (evt) => {
        if (evt.event === "reading") info = evt;
        if (evt.event === "mark") {
          if (evt.png) {
            const bit = add("img", strip);
            bit.src = enc(evt.png);
            bit.alt = "";
          }
          status.textContent = say("Writing · ", "书写中 · ") + (evt.index + 1);
        }
      },
    );
    showAnswer(turn, strip, status, page, info, result);
    by("query").value = "";
    question = false;
    by("follow").checked = result.follow;
    turn.scrollIntoView({ block: "nearest" });
  } catch (e) {
    status.textContent = say("Reading interrupted", "阅读中断");
    throw e;
  }
}
by("source").onload = outline;
window.addEventListener("resize", outline);
by("clear").onclick = () => transaction(start);
by("language").onclick = () => {
  zh = !zh;
  labels();
};
by("choose").onclick = by("change").onclick = () => openFile("page");
by("upload").onclick = () => openFile("question");
by("typePage").onclick = () => {
  by("pasting").hidden = false;
  refresh();
  by("passage").focus();
};
by("paste").onclick = () =>
  transaction(() =>
    put("page", text(by("passage").value), say("Typed passage", "输入的段落")),
  );
by("cancelPaste").onclick = () => {
  by("pasting").hidden = true;
  refresh();
};
by("patch").onclick = () => openFile("patch");
by("open").onchange = () =>
  transaction(async () => {
    const file = by("open").files[0];
    if (!file) return;
    const prepared = await fileItem(file);
    if (mode === "patch") await change(prepared);
    else await put(mode, prepared, file.name);
  });
by("remove").onclick = () =>
  transaction(async () => {
    await call("clear", { field: "page" });
    page = null;
    by("source").removeAttribute("src");
    if (!by("feed").children.length) by("intro").hidden = false;
  });
by("removeAsk").onclick = () =>
  transaction(async () => {
    await call("clear", { field: "question" });
    question = false;
  });
by("query").oninput = refresh;
by("document").onchange = refresh;
by("send").onclick = () => transaction(ask);
by("query").addEventListener("keydown", (ev) => {
  if (!ev.isComposing && ev.key === "Enter" && !ev.shiftKey) {
    ev.preventDefault();
    if (!by("send").disabled) transaction(ask);
  }
});
by("draw").onchange = outline;
by("pos").onchange = () =>
  transaction(() => select(Number(by("pos").value) - 1));
by("next").onclick = () => transaction(() => select(active + 1));
by("prev").onclick = () => transaction(() => select(active - 1));
by("place").onclick = () => transaction(() => change(text(by("edit").value)));
by("geometry").onclick = (ev) => {
  if (!page?.regions || !page.n || busy) return;
  const rect = ev.target.getBoundingClientRect(),
    orig = page.info.size;
  const x = ((ev.clientX - rect.left) * orig[0]) / rect.width,
    y = ((ev.clientY - rect.top) * orig[1]) / rect.height;
  let best = Infinity,
    idx = 0;
  page.regions.forEach(([l, t, r, b], i) => {
    const gap = Math.max(0, l - x, x - r) ** 2 + Math.max(0, t - y, y - b) ** 2;
    if (gap < best) {
      best = gap;
      idx = i;
    }
  });
  transaction(() => select(idx));
};
by("getMark").onclick = () =>
  transaction(async () => {
    const r = await call("select", { field: "page", index: active });
    save("mark-" + (active + 1), r.input.value, "png");
  });
by("askMark").onclick = () =>
  transaction(async () => {
    const r = await call("select", { field: "page", index: active });
    await put(
      "question",
      r.input,
      say("Selected mark ", "选中字形 ") + (active + 1),
    );
  });
by("getPage").onclick = () =>
  transaction(async () =>
    saveStream("page", (await call("save", { field: "page" })).input),
  );
const target = document.querySelector(".sheet");
target.addEventListener("dragover", (e) => {
  e.preventDefault();
  target.classList.add("over");
});
target.addEventListener("dragleave", () => target.classList.remove("over"));
target.addEventListener("drop", (e) => {
  e.preventDefault();
  target.classList.remove("over");
  const file = e.dataTransfer.files[0];
  if (file)
    transaction(async () => put("page", await fileItem(file), file.name));
});
window.addEventListener("pagehide", () => {
  if (state.tab)
    navigator.sendBeacon(
      "/turn",
      new Blob([JSON.stringify({ op: "leave", session, tab: state.tab })], {
        type: "application/json",
      }),
    );
});
labels();
transaction(start);
