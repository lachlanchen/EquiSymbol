"use strict";
const $ = (s) => document.querySelector(s);
const url = new URL(location.href);
const zh = url.searchParams.get("lang") === "zh",
  tr = (en, cn) => (zh ? cn : en);
const create = (tag, cl, content) => {
  const item = document.createElement(tag);
  if (cl) item.className = cl;
  if (content !== undefined) item.textContent = content;
  return item;
};
const el = (id) => document.getElementById(id);
function button(cl, label, fn, icon = null) {
  const btn = create("button", cl);
  btn.type = "button";
  if (icon) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    const symbol = document.createElementNS(ns, "use");
    symbol.setAttribute("href", "#i-" + icon);
    svg.append(symbol);
    btn.append(svg);
  }
  btn.append(create("span", "", label));
  btn.addEventListener("click", fn);
  return btn;
}
if (zh) {
  document.documentElement.lang = "zh-Hans";
  document.title = "字形书写 · EquiSymbol";
  document.querySelectorAll("[data-zh]").forEach((b) => {
    b.textContent = b.dataset.zh;
  });
  el("replacement").placeholder = el("replacement").dataset.zhTip;
  el("language").textContent = "EN";
  el("results").setAttribute("aria-label", "模型回答");
}
el("language").onclick = () => {
  url.searchParams.set("lang", zh ? "en" : "zh");
  location.assign(url);
};
for (const k of ["reader", "brand", "navCurrent", "learn"]) if (zh) el(k).href += "?lang=zh";

const examples = {
  translation: ["Translate into English.\n这是一张图片。", ""],
  reading: [
    "What is the capital of France?",
    "Paris is the capital of France. Rome is the capital of Italy.",
  ],
  dialogue: [tr("Why is the sky blue?", "天空为什么是蓝色的？"), ""],
};
let current = null,
  previous = null,
  profiles = [],
  fields = {},
  working = false;
let selected = -1,
  brush = null;
function status(s) {
  el("status").textContent = s;
}
function reportError(message) {
  el("error").hidden = !message;
  el("error").textContent = message;
  if (message)
    status(current ? tr("Earlier result kept", "已保留上次结果") : tr("Check input", "检查输入"));
}
function busy(flag) {
  working = flag;
  el("results").classList.toggle("busy", flag);
  el("results").setAttribute("aria-busy", String(flag));
  el("inputPanel").disabled = flag;
  el("write").disabled = flag || profiles.length === 0;
  for (const id of ["openHistory", "continue", "clearEdit", "newMark", "through", "replacement", "save"])
    el(id).disabled = flag;
}
async function call(method, args = {}) {
  const body = JSON.stringify({ op: "inkwriter", method, ...args });
  if (new Blob([body]).size > 20 * 1024 * 1024)
    throw Error(tr("Use smaller images.", "请使用较小的图片。"));
  const reply = await fetch("/api/glyph", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body,
  });
  const logs = (await reply.text())
    .trim()
    .split("\n")
    .map((l) => JSON.parse(l));
  const out = logs.at(-1);
  const target = { catalogue: "inkwriters", write: "inkwriter", strip: "inkstrip" }[method];
  if (!reply.ok || out.error || out.event !== target)
    throw Error(out.error || tr("Writer unavailable", "书写模型不可用"));
  return out;
}
const describe = (n) =>
  ({ image: tr("Page", "整页"), mark: tr("Sign", "单字形"), ink: tr("Strip", "字形流") })[n];
function openFile(blob) {
  if (!blob || blob.size > 10000000)
    throw Error(tr("Choose a file under 10 MB.", "文件大小应低于 10 MB。"));
  return new Promise((ok, no) => {
    const r = new FileReader();
    r.onload = () => ok(String(r.result).split(",")[1]);
    r.onerror = () => no(Error(tr("Could not read the file", "文件读取失败")));
    r.readAsDataURL(blob);
  });
}
function download(name, bytes, type) {
  const a = create("a");
  a.href = URL.createObjectURL(new Blob([bytes], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
const raw = (b) => Uint8Array.from(atob(b), (c) => c.charCodeAt(0));
function field(key, required) {
  const block = create("div", "formField"),
    row = create("div", "deck row");
  const label = create(
    "label",
    "",
    required ? tr("Question or instruction", "问题或指令") : tr("Source", "原文"),
  );
  label.htmlFor = key;
  row.append(label);
  const tip = create("span", "hint", required ? tr("Required", "必填") : tr("Optional", "可选"));
  row.append(tip);
  const data = create("div", "inputSheet");
  const text = create("textarea");
  text.id = key;
  text.rows = required ? 3 : 2;
  const files = create("div", "fileList");
  const tools = create("div", "tools");
  let tokens = false,
    parts = [];
  function refresh() {
    files.replaceChildren();
    for (const p of parts) {
      const chip = create("div", "chip");
      if (p.kind !== "ink") {
        const preview = create("img");
        preview.alt = "";
        preview.src = p.url;
        chip.append(preview);
      }
      const name = describe(p.kind) + " · " + p.name;
      const remove = button("", "×", () => {
        URL.revokeObjectURL(p.url);
        parts = parts.filter((v) => v !== p);
        refresh();
      });
      remove.setAttribute("aria-label", tr("Remove ", "移除 ") + name);
      chip.append(create("span", "", name), remove);
      files.append(chip);
    }
  }
  async function add(kind, blob) {
    if (parts.length >= 15) throw Error(tr("Use at most 15 attachments.", "最多添加 15 个附件。"));
    const value = await openFile(blob);
    parts.push({ kind, name: blob.name || tr("Image", "图片"), url: URL.createObjectURL(blob), value });
    refresh();
  }
  for (const kind of ["image", "mark", "ink"]) {
    const f = create("input");
    f.type = "file";
    f.id = key + "-" + kind;
    f.hidden = true;
    f.accept = kind === "ink" ? ".html,text/html" : "image/png,image/jpeg,image/webp";
    f.onchange = async () => {
      try {
        await add(kind, f.files[0]);
        reportError("");
      } catch (e) {
        reportError(e.message);
      } finally {
        f.value = "";
      }
    };
    const control = button(
      "",
      describe(kind),
      () => f.click(),
      { image: "files", mark: "draw", ink: "load" }[kind],
    );
    control.title = {
      image: tr("Detect lines and split a photograph", "自动检测照片中的行与字形"),
      mark: tr("Keep the entire image as one mark", "将整张图像作为一个字形"),
      ink: tr("Import a saved HTML strip as pictures", "导入 HTML 字形流"),
    }[kind];
    tools.append(control, f);
  }
  function mode(t) {
    tokens = t;
    flip.setAttribute("aria-pressed", String(tokens));
    text.placeholder = tokens
      ? tr("Native token IDs, separated by commas", "输入原生词元编号，以逗号分隔")
      : required
        ? tr("Ask a question or add a page…", "输入问题或添加图片…")
        : tr("Paste text or attach an image…", "粘贴原文或添加图片…");
  }
  const flip = button("", tr("Token IDs", "词元"), () => mode(!tokens), "code");
  flip.id = key + "-tokens";
  tools.append(flip);
  mode(false);
  text.onpaste = (event) => {
    const image = Array.from(event.clipboardData.files).find((f) => f.type.startsWith("image/"));
    if (image) {
      event.preventDefault();
      add("image", image).catch((e) => reportError(e.message));
    }
  };
  data.append(text, files, tools);
  block.append(row, data);
  el("fields").append(block);
  return {
    reset(s) {
      text.value = s;
      parts.forEach((p) => URL.revokeObjectURL(p.url));
      parts = [];
      mode(false);
      refresh();
    },
    value() {
      const a = [];
      if (text.value) {
        if (tokens) {
          const fragments = text.value
            .trim()
            .replace(/^\[/, "")
            .replace(/\]$/, "")
            .trim()
            .split(/[,\s]+/);
          if (!fragments.every((x) => /^\d{1,9}$/.test(x)))
            throw Error(tr("Use numeric token IDs only.", "请输入数字词元编号。"));
          a.push({ tokens: fragments.map(Number) });
        } else a.push({ text: text.value });
      }
      parts.forEach((p) => a.push({ [p.kind]: p.value }));
      if (!a.length && required)
        throw Error(tr("Write a question or provide a picture.", "请输入问题或者提供图片。"));
      return a.length ? { parts: a } : null;
    },
  };
}
function setExample(name) {
  if (!Object.hasOwn(examples, name)) return;
  const [q, p] = examples[name];
  fields.question.reset(q);
  fields.source.reset(p);
  reportError("");
}
function refreshModel() {
  const p = profiles.find((x) => x.id === el("model").value);
  el("modelPin").textContent = p ? short(p.weights) + (p.patch ? " + " + short(p.patch) : "") : "";
}
function short(x) {
  return x.slice(0, 9);
}
const countWidth = (e) => (typeof e === "number" ? e : e === "stamp" ? 1 : 0);
function width(events) {
  return events.reduce((n, k) => n + countWidth(k), 0);
}
function draw(bytes) {
  return new Promise((ok, no) => {
    const img = new Image();
    img.onload = () => ok(img);
    img.onerror = () => no(Error(tr("Invalid image sheet", "图像数据无法显示")));
    img.src = "data:image/png;base64," + bytes;
  });
}
async function readFrame(value, events, origins = [], kind = "prior") {
  if (value.count !== width(events)) throw Error(tr("Events and image disagree.", "字形与决策数不匹配。"));
  const image = value.count ? await draw(value.atlas) : null;
  const marks = [];
  let n = 0;
  for (const [eventIndex, e] of events.entries()) {
    for (let j = 0; j < countWidth(e); j++) {
      const origin = origins[n];
      marks.push({
        image,
        sx: (n % value.columns) * value.side,
        sy: Math.floor(n / value.columns) * value.side,
        side: value.side,
        eventIndex,
        origin,
        kind: kind === "prior" ? "kept" : origin?.action || "draw",
      });
      n++;
    }
  }
  return marks;
}
function show(g, canvas = create("canvas")) {
  canvas.width = canvas.height = 48;
  if (g) {
    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(g.image, g.sx, g.sy, g.side, g.side, 0, 0, 48, 48);
  }
  return canvas;
}
async function entry(r) {
  const first = await readFrame(r.prior, r.prior.events);
  let more = [];
  if (r.answer) {
    more = await readFrame(r.answer, r.suffix, r.answer.origins, "new");
    more.forEach((m) => {
      m.eventIndex += r.prior.events.length;
    });
  }
  return { r, marks: first.concat(more), events: r.prior.events.concat(r.suffix || []) };
}
function origin(mark, i) {
  let where = tr("Kept from the earlier strip", "来自保留的字形流");
  if (mark.kind === "lift") {
    const from = mark.origin.field === "question" ? tr("question", "问题") : tr("source", "原文");
    where = tr(
      "Copied from " + from + " · cell " + (mark.origin.position + 1),
      "摘自" + from + "第 " + (mark.origin.position + 1) + " 格",
    );
  } else if (mark.kind === "draw") where = tr("Drawn by the model", "模型绘制");
  return (
    tr(
      "Mark " + (i + 1) + " · decision " + (mark.eventIndex + 1) + " · ",
      "第 " + (i + 1) + " 格 · 决策 " + (mark.eventIndex + 1) + " · ",
    ) + where
  );
}
function toggleEdit() {
  const f = el("replacement"),
    hint = el("editHint");
  hint.textContent = brush
    ? tr("Replace with ", "将替换为 ") + brush.name
    : f.value
      ? tr("Will feed the replacement to the writer.", "模型将读入替换后的图像。")
      : "";
  $(".mark.edited")?.classList.remove("edited");
  if (brush || f.value) el("writing").children[selected]?.classList.add("edited");
}
function resetBrush() {
  brush = null;
  el("drawn").value = "";
  el("replacement").value = "";
  toggleEdit();
}
function pick(index, through) {
  if (!current) return;
  resetBrush();
  selected = index;
  el("through").value = String(through);
  el("events").textContent = through + " / " + current.events.length;
  const mark = current.marks[index];
  show(mark, el("chosen"));
  document.querySelectorAll(".mark").forEach((btn, i) => {
    btn.classList.toggle("future", current.marks[i].eventIndex >= through);
    btn.classList.toggle("chosen", i === index);
    btn.setAttribute("aria-pressed", String(i === index));
  });
  $(".editor").hidden = !mark;
  el("address").textContent = mark
    ? origin(mark, index)
    : tr("No picture retained. Continue after the selected controls.", "尚未保留图片，将从已选决策继续。");
}
function endAt(n) {
  pick(width(current.events.slice(0, n)) - 1, n);
}
function information(title, content) {
  const d = create("details");
  d.append(create("summary", "", title), content);
  el("details").append(d);
}
function exportButton(label, file, name) {
  return button("download", label, () => download(name, raw(file), "text/html"), "load");
}
function marksField(data, title, id) {
  const block = create("div");
  const details = create("details");
  const num = data.working.count;
  details.id = id + "-view";
  details.append(create("summary", "", title + " · " + num));
  details.append(block);
  const hint = create(
    "p",
    "source-caption",
    tr("The model read the following marks.", "模型读入的字形如下。"),
  );
  block.append(hint);
  if (data.letters) block.append(create("pre", "", data.letters.map((x) => x ?? "◌").join("")));
  if (data.tokens)
    block.append(create("pre", "", tr("Native IDs  ", "原生词元  ") + data.tokens.join(" ")));
  if (data.working.file)
    block.append(exportButton(tr("Save input strip", "保存输入字形流"), data.working.file, id + ".html"));
  el("details").append(details);
  let seen = false;
  details.ontoggle = async () => {
    if (!details.open || seen) return;
    seen = true;
    try {
      const strip = create("div", "sourceStrip");
      const a = await readFrame(data.working, [num]);
      for (const g of a) strip.append(show(g));
      hint.after(strip);
      for (const page of data.pages) {
        const img = await draw(page.image);
        const c = create("canvas", "boxes");
        c.width = img.width;
        c.height = img.height;
        const ctx = c.getContext("2d");
        ctx.drawImage(img, 0, 0);
        ctx.strokeStyle = "#b84b2e";
        ctx.lineWidth = 1.4;
        for (const [, x, y, X, Y] of page.boxes) {
          ctx.strokeRect(
            (x * c.width) / page.size[0],
            (y * c.height) / page.size[1],
            ((X - x) * c.width) / page.size[0],
            ((Y - y) * c.height) / page.size[1],
          );
        }
        strip.after(c);
      }
    } catch (e) {
      reportError(e.message);
    }
  };
}
function repaint() {
  const { r, marks, events } = current;
  const keep = el("previous");
  keep.hidden = !previous;
  keep.replaceChildren();
  if (previous) {
    const line = create("div", "row");
    const name = previous.r.profile?.name || tr("Loaded strip", "已载入字形流");
    line.append(
      create("strong", "source-caption", tr("Previous · ", "上次结果 · ") + name),
      button(
        "plain",
        tr("Swap back", "切换回去"),
        () => {
          if (working) return;
          [current, previous] = [previous, current];
          repaint();
        },
        "back",
      ),
    );
    const old = create("div", "old");
    previous.marks.forEach((m) => old.append(show(m)));
    keep.append(line, old);
  }
  el("empty").hidden = true;
  el("answer").hidden = false;
  el("save").disabled = !r.history;
  el("save").hidden = !r.history;
  el("selection").hidden = !r.history || !events.length;
  el("paragraph").textContent = r.profile ? r.profile.name : tr("Saved strip", "已保存的字形流");
  el("byline").textContent =
    tr(
      marks.length + " marks · " + events.length + " grouped decisions",
      marks.length + " 个字形 · " + events.length + " 次分组决策",
    ) + (r.answer ? " · " + r.answer.stop.toUpperCase() : "");
  const body = el("writing");
  body.replaceChildren();
  if (!marks.length)
    body.append(
      create("div", "hint", tr("The writer returned no visible marks.", "模型没有写出可见字形。")),
    );
  marks.forEach((mark, i) => {
    const btn = create("button", "mark " + mark.kind);
    btn.type = "button";
    btn.title = origin(mark, i);
    btn.setAttribute("aria-label", btn.title);
    btn.append(show(mark), create("span", "num", String(i + 1)));
    btn.onclick = () => {
      if (!working && r.history) pick(i, mark.eventIndex + 1);
    };
    body.append(btn);
  });
  const key = el("legend");
  key.replaceChildren();
  const types = [
    ["kept", tr("Retained", "保留")],
    ["draw", tr("Drawn", "新绘")],
    ["lift", tr("Copied", "摘录")],
  ];
  for (const [kind, label] of types) {
    const n = marks.filter((m) => m.kind === kind).length;
    if (n) key.append(create("span", kind, label + " · " + n));
  }
  const reading = el("transcript");
  reading.replaceChildren();
  if (r.answer) {
    const caption = r.anonymous
      ? tr("No character reading requested.", "未请求字形释读。")
      : r.prior.count
        ? tr("Reading of the new suffix", "续写内容的释读")
        : tr("Reading of generated ink", "字形释读");
    reading.append(
      create(
        "small",
        "",
        caption +
          " · " +
          (r.feedback === "projected"
            ? tr("In-loop spelling projection", "经文字投影后反馈")
            : tr("Visual feedback", "直接反馈字形")),
      ),
    );
    const letters = r.answer.letters;
    if (letters && letters.length) {
      const statement = letters.map((c) => (c === null ? "◌" : c)).join("");
      reading.append(create("p", "", statement));
      if (letters.includes(null))
        reading.append(
          create(
            "small",
            "",
            tr("◌ means there is no unique label for this mark.", "◌ 表示没有唯一的字符对应。"),
          ),
        );
    }
    if (r.answer.interpretation !== undefined && r.answer.interpretation !== letters?.join("")) {
      reading.append(
        create("small", "", tr("Learned interpretation", "学习得到的释读")),
        create("p", "", r.answer.interpretation),
      );
    }
    if (!r.history)
      reading.append(
        create(
          "small",
          "",
          tr(
            "Too large to continue here. The suffix is preserved below.",
            "结果超过可续写长度，可在下方保存续写部分。",
          ),
        ),
      );
  } else {
    reading.append(
      create(
        "small",
        "",
        tr(
          "Only pictures and decisions were loaded. Enter the question and any source before continuing.",
          "仅载入字形和决策。请先输入问题及所需原文，再继续书写。",
        ),
      ),
    );
  }
  el("details").replaceChildren();
  if (r.question) marksField(r.question, tr("Question glyphs", "问题字形"), "question");
  if (r.source) marksField(r.source, tr("Source glyphs", "原文字形"), "source");
  if (r.profile) {
    const info = create("div");
    info.append(
      create(
        "div",
        "source-caption",
        tr("Writer parameters", "书写器参数量") + " · " + r.parameters.toLocaleString(),
      ),
    );
    if (r.answer.file)
      info.append(exportButton(tr("Save new marks", "保存新生成的字形"), r.answer.file, "answer.html"));
    const data = {
      model: r.profile,
      renderer: r.renderer,
      feedback: r.feedback,
      readback: r.readback,
      stop: r.answer.stop,
      retained: r.prior.events,
      generated: r.suffix,
      decisions: r.decisions,
      source_cells: r.answer.origins,
      native_token_ids: r.answer.tokens,
      output_sha256: r.answer.fingerprint,
      timing: r.timing,
    };
    info.append(create("pre", "trace", JSON.stringify(data, null, 2)));
    information(tr("Model and decision details", "模型与决策详情"), info);
  }
  if (r.history) {
    const area = create("div");
    area.append(
      create(
        "p",
        "source-caption",
        tr(
          "To reuse this strip outside Studio, keep both files together. The strip contains images and boundaries, with no prompt.",
          "在工作台之外复用时，请将这两个文件保存在一起。文件仅含图像与边界，不包含输入问题。",
        ),
      ),
    );
    area.append(
      button(
        "download",
        "history.json",
        () => download("history.json", JSON.stringify(r.history.manifest), "application/json"),
        "load",
      ),
    );
    if (r.history.ink) area.append(exportButton("history.html", r.history.ink, "history.html"));
    information(tr("Use with the Python writer", "在 Python 书写器中复用"), area);
  }
  el("through").max = String(events.length);
  endAt(events.length);
  el("time").textContent = r.timing
    ? tr("Writing ", "书写 ") +
      (r.timing.write * 1000).toFixed(0) +
      " ms · " +
      tr("Total ", "总计 ") +
      r.timing.total.toFixed(2) +
      " s"
    : "";
  status(r.profile ? tr("Model output", "模型输出") : tr("Strip loaded", "字形流已载入"));
  reportError("");
}
async function handle(run) {
  if (working) return;
  busy(true);
  reportError("");
  try {
    await run();
  } catch (e) {
    reportError(e.message);
  } finally {
    busy(false);
  }
}
async function submit(resume) {
  await handle(async () => {
    const input = {
      model: el("model").value,
      limit: Number(el("limit").value),
      anonymous: el("pictures").checked,
      question: fields.question.value(),
      source: fields.source.value(),
    };
    if (resume) {
      if (!current?.r.history) throw Error(tr("Load a strip first.", "请先载入字形流。"));
      input.history = current.r.history;
      input.through = Number(el("through").value);
      const typed = el("replacement").value;
      if (brush || typed)
        input.edits = [{ at: selected, put: brush ? { mark: brush.data } : { text: typed } }];
    }
    status(resume ? tr("Continuing from pixels…", "正在从字形继续…") : tr("Writing…", "正在书写…"));
    const result = await call("write", input);
    if (result.profile.id !== input.model)
      throw Error(tr("The selected writer changed.", "模型发生变化。"));
    const next = await entry(result);
    previous = current;
    current = next;
    repaint();
    if (matchMedia("(max-width:795px)").matches) el("results").scrollIntoView({ block: "start" });
  });
}
async function startup() {
  fields.question = field("question", true);
  fields.source = field("source", false);
  document.querySelectorAll("[data-example]").forEach((b) => {
    b.onclick = () => setExample(b.dataset.example);
  });
  const sample = url.searchParams.get("sample");
  if (sample) setExample(sample);
  el("controls").onsubmit = (e) => {
    e.preventDefault();
    submit(false);
  };
  el("controls").onkeydown = (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      submit(false);
    }
  };
  el("model").onchange = refreshModel;
  el("through").oninput = (e) => endAt(Number(e.target.value));
  el("continue").onclick = () => submit(true);
  el("replacement").oninput = () => {
    brush = null;
    el("drawn").value = "";
    toggleEdit();
  };
  el("newMark").onclick = () => el("drawn").click();
  el("drawn").onchange = async function () {
    const f = this.files[0];
    if (!f) return;
    try {
      brush = { name: f.name, data: await openFile(f) };
      el("replacement").value = "";
      toggleEdit();
      reportError("");
    } catch (e) {
      reportError(e.message);
    }
  };
  el("clearEdit").onclick = () => endAt(current.events.length);
  el("save").onclick = () => {
    if (!current?.r.history) return;
    download(
      "strip-" + short(current.r.history.manifest.fingerprint) + ".json",
      JSON.stringify(current.r.history),
      "application/json",
    );
  };
  el("openHistory").onclick = () => el("historyFile").click();
  el("historyFile").onchange = async function () {
    const file = this.files[0];
    if (!file) return;
    this.value = "";
    await handle(async () => {
      status(tr("Checking strip…", "正在核对字形流…"));
      if (file.size > 10000000) throw Error(tr("Choose a smaller strip.", "请选择更小的字形流。"));
      const history = JSON.parse(await file.text());
      const out = await call("strip", { history });
      const next = await entry({ ...out, history });
      previous = current;
      current = next;
      repaint();
    });
  };
  await handle(async () => {
    profiles = (await call("catalogue")).profiles;
    for (const x of profiles) {
      const item = create("option", "", x.name);
      item.value = x.id;
      item.selected = x.name === url.searchParams.get("writer");
      el("model").append(item);
    }
    const wanted = url.searchParams.get("writer");
    if (wanted && !profiles.some((x) => x.name === wanted)) {
      el("model").selectedIndex = -1;
      throw Error(
        tr("This writer is unavailable. Choose one from the list.", "此模型不可用，请从列表中选择。"),
      );
    }
    refreshModel();
    status(tr("Ready to write", "准备就绪"));
  });
  if (url.searchParams.get("run") === "1" && el("error").hidden && Object.hasOwn(examples, sample))
    await submit(false);
}
startup();
