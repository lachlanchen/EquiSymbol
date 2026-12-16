"use strict";

const $ = (s) => document.querySelector(s);
function el(tag, cls = "", text = "") {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  return node;
}
function button(name, fn, cls = "sub") {
  const obj = el("button", cls, name);
  obj.type = "button";
  obj.addEventListener("click", fn);
  return obj;
}
function option(select, key, label) {
  select.add(new Option(label, key));
}
function save(name, body) {
  const a = el("a");
  a.href = URL.createObjectURL(body);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const params = new URLSearchParams(location.search);
let zh = params.get("lang") === "zh";
const t = (a, b) => (zh ? b : a);
const labels = {
  question: ["Question", "问题"],
  source: ["Source", "原文"],
  answer: ["Output", "输出"],
  evidence: ["Observed", "实测"],
  filled: ["Filled stream", "补全字形流"],
};
const ops = {
  read: [
    "Read",
    "摘读",
    "Read the source",
    "从原文摘读",
    "Ask a question about the source. The reader selects one continuous span.",
    "围绕原文提问。模型从中选取一段连续的字形。",
  ],
  complete: [
    "Redraw",
    "补画",
    "Draw missing glyphs",
    "补画字形",
    "Hide positions in the source. An optional cue comes before the visible glyphs.",
    "指定原文中需要遮盖的位置。可以在可见字形前加一条提示。",
  ],
  write: [
    "Write",
    "书写",
    "Write freely",
    "自由书写",
    "Give an instruction. The experimental pen draws or copies marks. It can repeat itself or miss the meaning.",
    "给出指令。实验性书写器可以绘制或复制字形，也可能重复或答非所问。",
  ],
  prepare: [
    "Inspect",
    "检查",
    "Inspect glyphs",
    "检查字形",
    "Separate a whole page into glyphs. Save the stream or select a cell to change it.",
    "整页输入，模型自动分出字形。可保存字形流或点选一格修改。",
  ],
};
const kinds = {
  text: ["Text", "文字"],
  print: ["Print to image", "转为图片"],
  image: ["Upload page", "上传页面"],
  tokens: ["Token IDs", "词元 ID"],
  mark: ["One glyph", "单个字形"],
  ink: ["Saved stream", "字形流"],
};
// Presets are inputs only. Printed requests transmit pixels without the source string.
const samples = {
  note: [
    "Travel note",
    "旅行记录",
    "read",
    "Where did Mia find the notebook?",
    "Mia found the notebook in the station cafe. She took it to the lost property office.",
  ],
  letter: [
    "Printed note",
    "整页印刷体",
    "read",
    "Where did Mia find the notebook?",
    "Mia found the notebook in the station cafe. She took it to the lost property office.",
    "print",
  ],
  river: [
    "Chinese note",
    "中文笔记",
    "read",
    "谁把明信片寄到了杭州？",
    "星期三，小陈把明信片寄到了杭州。星期五，小林把画册送到了上海。",
  ],
  ink: ["Translation", "翻译", "write", "Translate into English.\n这是一张图片。", ""],
  fill: ["Missing glyphs", "补画练习", "complete", "", "The first train leaves at nine."],
  blank: ["Clear inputs", "清空输入", "prepare", "", ""],
};
let task = "read",
  latest = null,
  busy = false;
const fields = ["question", "source"],
  state = {};
function part(kind = "text", value = "") {
  return { kind, value, file: null, data: null };
}
function field(kind = "text", value = "") {
  return { parts: [part(kind, value)], edits: new Map(), base: undefined };
}
function invalidate(id) {
  if (id) {
    state[id].edits.clear();
    state[id].base = undefined;
  }
  latest = null;
  $("#result").hidden = true;
  $("#empty").hidden = false;
  $("#error").hidden = true;
  $("#status").textContent = t("Ready", "就绪");
  preview();
}
function report(err) {
  $("#error").hidden = false;
  $("#error").textContent = err.message;
}
function preview() {
  const root = $("#preview");
  root.replaceChildren();
  const source = state.source?.parts[0],
    q = state.question?.parts[0];
  let item = source?.value ? source : q;
  let seed = item && ["text", "print"].includes(item.kind) ? item.value : "";
  const visible = [...seed.replace(/\s/g, "")].slice(0, 5);
  // This local input sketch is never sent to the model.
  const c = el("canvas");
  c.width = 880;
  c.height = 212;
  c.setAttribute("aria-hidden", "true");
  const ctx = c.getContext("2d");
  for (let i = 0; i < 5; i++) {
    const x = 12 + i * 174,
      y = 10;
    ctx.strokeStyle = "#92c5b9";
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 6]);
    ctx.strokeRect(x, y, 154, 154);
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(x + 77, y);
    ctx.lineTo(x + 77, y + 154);
    ctx.moveTo(x, y + 77);
    ctx.lineTo(x + 154, y + 77);
    ctx.stroke();
    ctx.fillStyle = "#145c51";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "100px Georgia, serif";
    ctx.fillText(visible[i] || "·", x + 77, y + 79, 139);
    ctx.font = "23px monospace";
    ctx.fillText("0" + (i + 1), x + 77, y + 183);
  }
  root.append(
    c,
    el(
      "small",
      "",
      visible.length
        ? t("Input preview · browser type", "输入预览 · 浏览器字体")
        : t("Waiting for input", "等待输入"),
    ),
  );
}
function selection() {
  const el = $("#sample");
  const last = el.value;
  el.replaceChildren();
  option(el, "", t("Examples", "示例输入"));
  for (const [id, info] of Object.entries(samples)) option(el, id, t(...info));
  el.value = last || "";
  el.setAttribute("aria-label", t("Example inputs", "示例输入"));
}
function setMode(mode) {
  task = mode;
  const info = ops[mode];
  $("#tabs").replaceChildren();
  for (const [key, values] of Object.entries(ops)) {
    const b = button(
      t(...values),
      () => {
        if (task === key) return;
        setMode(key);
        $("#sample").value = "";
        invalidate();
      },
      "",
    );
    b.dataset.mode = key;
    b.setAttribute("aria-pressed", String(key === mode));
    $("#tabs").append(b);
  }
  $("#hidden").hidden = mode !== "complete";
  $("#length").hidden = mode !== "write";
  $("#see").hidden = mode === "prepare";
  $("#guide").textContent = t(info[4], info[5]);
  $("#run span").textContent = t(info[2], info[3]);
  fields.forEach(drawField);
}
function example(id) {
  if (!Object.hasOwn(samples, id)) return;
  const [, , mode, q, p, kind] = samples[id];
  state.question = field("text", q);
  state.source = field(kind || "text", p);
  $("#sample").value = id;
  $("#sites").value = id === "fill" ? "1, 2, 3" : "1";
  setMode(mode);
  invalidate();
}
function printed(value) {
  if (value.length > 4096) throw Error(t("Try a shorter passage.", "请缩短原文。"));
  const c = el("canvas"),
    ctx = c.getContext("2d");
  const style = '28px "Noto Sans CJK SC", sans-serif';
  ctx.font = style;
  const rows = [];
  for (const paragraph of value.split(/\r?\n/)) {
    let line = "";
    for (const word of paragraph.match(/\s+|[A-Za-z0-9'-]{1,44}|./gu) || []) {
      if (line && ctx.measureText(line + word).width > 892) {
        rows.push(line);
        line = "";
      }
      line += word;
    }
    rows.push(line);
  }
  c.width = 960;
  c.height = rows.length * 49 + 38;
  if (c.width * c.height > 4000000) throw Error(t("Use a shorter page.", "页面过长。"));
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.fillStyle = "#191919";
  ctx.font = style;
  rows.forEach((line, i) => ctx.fillText(line, 32, 52 + 49 * i));
  return c.toDataURL("image/png");
}
function drawField(id) {
  const frame = $("#" + id),
    store = state[id];
  frame.replaceChildren();
  store.parts.forEach((input, i) => {
    const row = el("div", "part"),
      bar = el("div", "across"),
      select = el("select");
    const optional = (id === "source" ? ["write", "prepare"] : ["complete", "prepare"]).includes(task);
    let caption = t(...labels[id]);
    if (id === "question" && task === "write") caption = t("Instruction", "指令");
    if (id === "question" && task === "complete") caption = t("Cue", "提示");
    if (i) caption += " · " + (i + 1);
    else if (optional) caption += t(" (optional)", "（可选）");
    const label = el("label", "", caption);
    label.htmlFor = id + "-" + i;
    select.setAttribute("aria-label", caption + t(" format", "格式"));
    for (const [key, pair] of Object.entries(kinds)) option(select, key, t(...pair));
    select.value = input.kind;
    const controls = el("div", "row");
    controls.append(select);
    if (i)
      controls.append(
        button(t("Remove", "移除"), () => {
          store.parts.splice(i, 1);
          drawField(id);
          invalidate(id);
        }),
      );
    select.onchange = () => {
      const value =
        ["text", "print"].includes(input.kind) && ["text", "print"].includes(select.value)
          ? input.value
          : "";
      store.parts[i] = part(select.value, value);
      $("#sample").value = "";
      drawField(id);
      invalidate(id);
    };
    bar.append(label, controls);
    row.append(bar);
    const kind = input.kind;
    if (["text", "print", "tokens"].includes(kind)) {
      const area = el("textarea");
      area.id = label.htmlFor;
      area.placeholder = kind === "tokens" ? "123, 456, …" : caption;
      area.spellcheck = false;
      area.rows = id === "question" ? 2 : 4;
      area.dir = "auto";
      area.maxLength = kind === "tokens" ? 41000 : 4096;
      area.value = input.value;
      const preview = el("div", "cover");
      function show() {
        if (kind === "print") {
          preview.replaceChildren();
          preview.hidden = !input.value;
          if (!input.value) return;
          try {
            const img = el("img");
            img.alt = t("Page sent to the camera", "发送给相机的页面");
            img.src = printed(input.value);
            preview.append(img);
          } catch (err) {
            preview.textContent = err.message;
          }
        }
      }
      area.oninput = () => {
        input.value = area.value;
        $("#sample").value = "";
        invalidate(id);
        show();
      };
      area.onpaste = (e) => {
        const file = e.clipboardData?.files[0];
        if (file && file.type.startsWith("image/")) {
          e.preventDefault();
          store.parts[i] = { ...part("image"), file };
          $("#sample").value = "";
          drawField(id);
          invalidate(id);
        }
      };
      row.append(area);
      if (kind === "print") {
        row.append(
          preview,
          el("small", "note", t("Only this PNG goes to the camera.", "此栏仅将 PNG 图像发送给相机。")),
        );
        show();
      }
    } else {
      const area = el("input");
      area.type = "file";
      area.id = label.htmlFor;
      area.accept = kind === "ink" ? ".html,.ink" : "image/jpeg,image/png,image/webp";
      area.onchange = () => {
        input.file = area.files[0];
        input.data = null;
        $("#sample").value = "";
        drawField(id);
        invalidate(id);
      };
      row.append(area);
      if (input.data || input.file)
        row.append(
          el(
            "small",
            "note",
            input.data ? t("Using the last output pixels", "已载入上次输出的像素") : input.file.name,
          ),
        );
      else
        row.append(
          el(
            "small",
            "note",
            kind === "ink"
              ? t("Choose a saved EquiSymbol HTML stream.", "选择保存的 EquiSymbol 字形流 HTML。")
              : kind === "mark"
                ? t("Keep one whole image as one glyph.", "将整张图保留为一个字形。")
                : t(
                    "Horizontal print · PNG, JPEG or WebP · up to 4 MP",
                    "横排印刷体 · PNG、JPEG 或 WebP · 不超过 400 万像素",
                  ),
          ),
        );
    }
    frame.append(row);
  });
  if (store.parts.length < 16)
    frame.append(
      button(t("+ Add input", "+ 添加输入"), () => {
        store.parts.push(part());
        drawField(id);
        invalidate(id);
      }),
    );
}
function numbers(value) {
  const list = value.trim().split(/[\s,，]+/u);
  if (list.some((x) => !/^\d+$/.test(x) || !Number.isSafeInteger(Number(x))))
    throw Error(t("Enter integers separated by commas.", "请输入用逗号分隔的整数。"));
  return list.map(Number);
}
function bytes(file) {
  if (!file || file.size > 10 * 1024 * 1024)
    throw Error(t("Choose a file up to 10 MB.", "请选择不超过 10 MB 的文件。"));
  return new Promise((ok, fail) => {
    const r = new FileReader();
    r.onload = () => ok(r.result.split(",")[1]);
    r.onerror = () => fail(Error(t("Cannot read this file.", "无法读取文件。")));
    r.readAsDataURL(file);
  });
}
async function collect(id) {
  const s = state[id],
    parts = [];
  for (const v of s.parts) {
    if (s.parts.length === 1 && !v.file && !v.data && !v.value && v.kind === "text") return null;
    if (v.kind === "text") parts.push({ text: v.value });
    else if (v.kind === "tokens") parts.push({ tokens: numbers(v.value) });
    else if (v.kind === "print") {
      if (!v.value) throw Error(t("Add text to print.", "请输入待打印的文字。"));
      parts.push({ image: printed(v.value).split(",")[1] });
    } else parts.push({ [v.kind]: v.data || (await bytes(v.file)) });
  }
  const out = { parts };
  if (s.edits.size) {
    out.from = s.base;
    out.edits = [...s.edits].map(([at, put]) => ({ at, put }));
  }
  return out;
}

function bytesOf(data) {
  return Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
}
function paint(view) {
  const bitmap = new Image();
  bitmap.src = "data:image/png;base64," + view.atlas;
  return (i, size) => {
    const c = el("canvas");
    c.width = c.height = size * 2;
    const draw = () => {
      const u = view.side;
      c.getContext("2d").drawImage(
        bitmap,
        (i % view.columns) * u,
        Math.floor(i / view.columns) * u,
        u,
        u,
        0,
        0,
        c.width,
        c.height,
      );
    };
    if (bitmap.complete && bitmap.naturalWidth) draw();
    else bitmap.addEventListener("load", draw, { once: true });
    return c;
  };
}
function tools(view, id, allow) {
  const row = el("div", "tools");
  if (!view.file) return row;
  row.append(
    button(t("Save glyph stream", "保存字形流"), () => {
      save("EquiSymbol-" + id + ".html", new Blob([bytesOf(view.file)], { type: "text/html" }));
    }),
  );
  if (allow)
    row.append(
      button(t("Use as source", "用作原文"), () => {
        state.source = field("ink");
        state.source.parts[0].data = view.file;
        $("#sample").value = "";
        drawField("source");
        invalidate();
        $("#source").scrollIntoView({ block: "nearest" });
      }),
    );
  return row;
}
function label(value) {
  if (value == null) return "◫";
  if (value === "\n") return "↵";
  if (value === " ") return "␣";
  if (value === "\t") return "⇥";
  return value;
}
function spelling(root, letters, title, tokenIds) {
  if (!letters?.length) return;
  const line = el("div", "suggest"),
    words = el("div", "words", letters.map((x) => x ?? "◫").join(""));
  words.dir = "auto";
  line.append(el("div", "note", title), words);
  if (letters.includes(null))
    line.append(
      el(
        "div",
        "smallprint",
        t("◫ means unassigned. The image is preserved.", "◫ 表示未释读。字形仍然保留。"),
      ),
    );
  if (tokenIds?.length) {
    const d = el("details", "smallprint");
    d.append(el("summary", "", t("Token IDs", "词元 ID")), el("div", "meta", tokenIds.join(" ")));
    line.append(d);
  }
  root.append(line);
}
function pageView(page, parent, select) {
  const img = new Image();
  const c = el("canvas", "paper");
  const [w, h] = page.size;
  let cursor = -1;
  c.setAttribute("aria-label", t("Crops from the original page", "原图与模型裁切范围"));
  const draw = (i) => {
    cursor = i;
    if (!img.naturalWidth) return;
    c.width = img.naturalWidth;
    c.height = img.naturalHeight;
    let ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0);
    ctx.scale(c.width / w, c.height / h);
    for (const [pos, x, y, r, b] of page.boxes) {
      ctx.strokeStyle = pos === i ? "#cb481d" : "#00857089";
      ctx.lineWidth = ((pos === i ? 3 : 1) * w) / c.width;
      if (i === pos) {
        ctx.fillStyle = "#ee8a2344";
        ctx.fillRect(x, y, r - x, b - y);
      }
      ctx.strokeRect(x, y, r - x, b - y);
    }
  };
  img.onload = () => draw(cursor);
  img.src = "data:image/png;base64," + page.image;
  c.addEventListener("click", (e) => {
    const bounds = c.getBoundingClientRect();
    const a = ((e.clientX - bounds.left) * w) / bounds.width,
      b = ((e.clientY - bounds.top) * h) / bounds.height;
    const box = page.boxes.find(([, x, y, r, u]) => x <= a && a < r && y <= b && b < u);
    if (box) select(box[0]);
  });
  parent.append(c);
  return draw;
}
function detail(canvas, name) {
  const box = el("div", "glyph");
  box.append(canvas, el("small", "", name));
  return box;
}
function editor(id, p, i, root) {
  const row = el("div", "run");
  const replacement = el("input");
  replacement.maxLength = 2;
  replacement.placeholder = t("1 glyph", "一个字");
  replacement.setAttribute("aria-label", t("One replacement", "单字替换"));
  const submit = async (put) => {
    if (busy) return;
    const previous = new Map(state[id].edits);
    if (put === null) state[id].edits.delete(i);
    else {
      state[id].base = (p.original || p.working).fingerprint;
      state[id].edits.set(i, put);
    }
    if (!(await run(latest.task, { id, i }))) state[id].edits = previous;
  };
  const apply = () => {
    if ([...replacement.value].length === 1) submit({ text: replacement.value });
    else report(Error(t("Enter one character to change this position.", "请输入一个字。")));
  };
  replacement.onkeydown = (e) => {
    if (e.key === "Enter" && !e.isComposing) apply();
  };
  row.append(replacement, button(t("Edit & rerun", "修改并重跑"), apply, "tiny"));
  if (p.original && p.changed.includes(i))
    row.append(button(t("Use crop", "使用原图"), () => submit("original"), "tiny"));
  if (state[id].edits.has(i)) row.append(button(t("Undo edit", "撤销修改"), () => submit(null), "tiny"));
  if (id === "source")
    row.append(
      button(t("Hide & redraw", "遮盖并重画"), () => {
        if (busy) return;
        setMode("complete");
        $("#sites").value = i + 1;
        run("complete", { id, i });
      }),
    );
  root.append(row);
}
function stream(root, id, record, answer, active, selected) {
  if (!record) return;
  const input = fields.includes(id),
    view = record.working || record;
  const card = el("section", "card");
  card.dataset.stream = id;
  root.append(card);
  const bar = el("div", "across headline"),
    stamp = el("div", "stamp");
  stamp.append(el("span", "", view.count + t(view.count === 1 ? " glyph" : " glyphs", " 格")));
  if (record.stop) {
    const stops = {
      edge: t("Source span", "原文摘录"),
      cap: t("Limit reached", "已达上限"),
      filled: t("Redrawn", "补画完成"),
      eos: t("End of answer", "生成结束"),
    };
    stamp.append(el("span", "tags", Object.hasOwn(stops, record.stop) ? stops[record.stop] : record.stop));
  }
  const name =
    id === "answer"
      ? answer?.sites
        ? t("Redrawn positions", "补画位置")
        : record.stop === "edge"
          ? t("Selected glyphs", "选中的字形")
          : t("Written glyphs", "书写结果")
      : t(...labels[id]);
  bar.append(el("h3", "", name), stamp);
  card.append(bar);
  if (!view.count) {
    card.append(el("p", "note", t("No marks emitted.", "本次没有输出字形。")));
    return;
  }
  const draw = paint(view);
  const observed = input ? record.original : id === "answer" ? latest.before : null;
  const original = observed ? paint(observed) : null;
  const focus = new Set();
  for (const x of answer?.origins || []) if (x.field === id) focus.add(x.position);
  const holes = new Set(id === "source" ? answer?.sites : []);
  let at = selected?.id === id ? selected.i : ([...focus, ...holes][0] ?? 0);
  if (at >= view.count) at = 0;
  let p = -1;
  const pages = (record.pages || []).map((page) => pageView(page, card, choose));
  const strip = el("div", "strip"),
    nav = el("div", "pages"),
    more = el("div");
  card.append(strip, nav);
  if (id === "answer") {
    spelling(card, record.letters, t("Known glyphs in the output", "输出字形的已知映射"), record.tokens);
  }
  if (record.reading) {
    const cells = record.reading.cells,
      same = JSON.stringify(cells) === JSON.stringify(record.letters);
    if (input || !same) {
      const d = el("details", "note");
      d.open = !input && (!record.letters || record.letters.includes(null));
      d.append(el("summary", "", t("Optical spelling · experimental", "视觉释读 · 实验功能")));
      spelling(
        d,
        cells,
        t("Score ≥ 0.80. A high score can still be wrong.", "只显示得分 ≥ 0.80 的结果。高分仍可能出错。"),
      );
      card.append(d);
    }
  }
  if (input && record.letters) {
    const d = el("details", "note");
    d.append(el("summary", "", t("Exact mapping and IDs", "精确映射与词元")));
    spelling(d, record.letters, t("Known glyphs", "已知字形"), record.tokens);
    card.append(d);
  }
  card.append(more, tools(view, id, !input));
  if (observed) {
    const d = el("details", "note");
    d.append(el("summary", "", t("Original pixels", "原始像素")), tools(observed, "observed-" + id, false));
    card.append(d);
  }
  const n = id === "answer" ? 36 : 64;
  function choose(i, trace = true) {
    at = i;
    if (at < 0 || at >= view.count) return;
    let start = Math.floor(i / n) * n;
    if (start !== p) {
      p = start;
      strip.replaceChildren();
      for (let j = p; j < Math.min(p + n, view.count); j++) {
        const b = button("", () => choose(j), "mark");
        b.classList.toggle("trace", focus.has(j));
        b.classList.toggle("hidden", holes.has(j));
        b.setAttribute("aria-label", name + " " + (j + 1));
        b.append(draw(j, 42));
        strip.append(b);
      }
      nav.replaceChildren();
      if (view.count > n) {
        const back = button("←", () => choose(p - n), "tiny"),
          next = button("→", () => choose(p + n), "tiny");
        back.disabled = !p;
        next.disabled = p + n >= view.count;
        nav.append(
          back,
          el("div", "counter", p + 1 + "–" + Math.min(p + n, view.count) + " / " + view.count),
          next,
        );
      } else nav.hidden = true;
    }
    [...strip.children].forEach((x, j) => x.setAttribute("aria-pressed", String(i === p + j)));
    pages.forEach((draw) => draw(i));
    const inspection = el("div", "inspector");
    if (original) inspection.append(detail(original(i, 68), t("Observed", "原图")));
    inspection.append(detail(draw(i, 68), input ? t("Model input", "模型输入") : t("Output", "输出")));
    const info = el("div", "info");
    inspection.append(info);
    let pos = name + " · " + (i + 1);
    const origin = record.origins?.[i];
    if (origin?.field && labels[origin.field]) {
      pos += " ← " + t(...labels[origin.field]) + " " + (origin.position + 1);
      if (trace) active[origin.field]?.(origin.position, false);
    } else if (origin?.action === "draw") pos += t(" · drawn", " · 绘制");
    if (!input && record.sites) {
      pos += " ← " + t("hidden site ", "遮盖位置 ") + (record.sites[i] + 1);
      if (trace) active.source?.(record.sites[i], false);
    }
    info.append(el("div", "exact", pos));
    if (record.letters)
      info.append(el("span", "note", t("Exact mapping ", "精确映射 ") + label(record.letters[i])));
    if (record.reading) {
      const r = record.reading;
      info.append(
        el(
          "span",
          "rate",
          t("Optical ", "视觉释读 ") +
            label(r.cells[i]) +
            " · " +
            (100 * r.probability[i]).toFixed(1) +
            "%",
        ),
      );
      info.append(el("span", "meta", t("Digits ", "编码 ") + r.digits[i].join(" / ")));
    }
    if (input && record.sites?.[i]?.edited) info.append(el("span", "note", t("Edited", "已修改")));
    more.replaceChildren(inspection);
    if (input) editor(id, record, i, more);
  }
  active[id] = choose;
  choose(at, !selected);
}
function render(data, selected) {
  $("#empty").hidden = true;
  $("#result").hidden = false;
  $("#answer").replaceChildren();
  $("#streams").replaceChildren();
  const active = {};
  for (const id of ["source", "question"])
    stream($("#streams"), id, data[id], data.answer, active, selected);
  if (data.answer) stream($("#answer"), "answer", data.answer, data.answer, active, selected);
  if (data.filled) stream($("#answer"), "filled", data.filled, data.answer, active, selected);
  if (data.task === "prepare")
    $("#answer").append(
      el(
        "p",
        "smallprint",
        t("Select a glyph below to inspect it or change the input.", "点选下方任一字形即可查看或修改。"),
      ),
    );
  if (data.task === "write")
    $("#answer").append(
      el(
        "p",
        "smallprint",
        t(
          "Free writing can be inaccurate. The output is shown unchanged.",
          "自由书写可能出错，以上为模型原样输出。",
        ),
      ),
    );
  const facts = $("#facts"),
    m = data.model;
  facts.replaceChildren(
    el("div", "", (m.total / 1e6).toFixed(2) + t("M parameters · ", " 百万参数 · ") + m.camera_mode),
    el("div", "", t("Shared optical readout · ", "共享视觉释读 · ") + m.shared_spelling.toLocaleString()),
    el("div", "", t("Inference and export · ", "推理与导出 · ") + data.seconds.toFixed(3) + " s"),
    el(
      "div",
      "",
      t("Optical table · ", "视觉表 · ") + (m.optical_table ? t("on", "开启") : t("off", "关闭")),
    ),
  );
  if (data.scale)
    facts.append(
      el(
        "div",
        "",
        t("Selection score · ", "选择分数 · ") +
          Number(data.score).toPrecision(4) +
          " (" +
          data.scale +
          ")",
      ),
    );
  for (const k of ["reader_weights", "writer_weights", "camera_file"])
    facts.append(el("div", "meta", k + " · " + m[k]));
  $("#status").textContent = t("Complete", "已完成") + " · " + (data.seconds * 1000).toFixed(0) + " ms";
}

async function run(mode, selected) {
  if (busy) return;
  busy = true;
  $("#lock").disabled = true;
  $("#tabs").inert = true;
  $("#lang").disabled = true;
  $("#error").hidden = true;
  $("#results").setAttribute("aria-busy", "true");
  $("#result").inert = true;
  $("#status").textContent = t("Reading…", "正在处理…");
  try {
    const req = {
      op: "visual",
      task: mode,
      anonymous: $("#ink").checked,
      question: await collect("question"),
      source: await collect("source"),
    };
    if (mode === "write") req.limit = Number($("#limit").value);
    if (mode === "complete") req.sites = numbers($("#sites").value).map((i) => i - 1);
    const body = JSON.stringify(req);
    if (new Blob([body]).size > 20 * 1024 * 1024) throw Error(t("Use a smaller page", "请缩小页面"));
    const res = await fetch("/api/glyph", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    });
    const rows = (await res.text())
      .trim()
      .split("\n")
      .map((s) => JSON.parse(s));
    const data = rows.at(-1);
    if (!res.ok || data.event !== "visual" || data.task !== mode || data.error)
      throw Error(data.error || t("Model request failed.", "本次运行失败。"));
    latest = data;
    render(data, selected);
    if (!selected && matchMedia("(max-width:760px)").matches)
      $("#results").scrollIntoView({ block: "start" });
    return true;
  } catch (err) {
    report(err);
    $("#status").textContent = latest ? t("Earlier result", "上次结果") : t("Check input", "检查输入");
    return false;
  } finally {
    $("#lock").disabled = false;
    $("#tabs").inert = false;
    $("#lang").disabled = false;
    $("#results").setAttribute("aria-busy", "false");
    $("#result").inert = false;
    busy = false;
  }
}
function localize() {
  document.documentElement.lang = t("en", "zh-Hans");
  for (const item of document.querySelectorAll("[data-zh]")) {
    item.dataset.en ??= item.textContent;
    item.textContent = t(item.dataset.en, item.dataset.zh);
  }
  $("#lang").textContent = t("中文", "EN");
  document.title = "EquiSymbol · " + t("Visual reader", "视觉阅读器");
  $("#classic").href = "/library?sample=mountain&lang=" + t("en", "zh");
  selection();
}
$("#lang").onclick = () => {
  zh = !zh;
  params.set("lang", t("en", "zh"));
  params.delete("run");
  history.replaceState(null, "", "?" + params);
  localize();
  setMode(task);
  if (latest) render(latest);
  else invalidate();
};
$("#sample").onchange = (e) => example(e.target.value);
$("#controls").onsubmit = (e) => {
  e.preventDefault();
  run(task);
};
$("#see").onclick = () => run("prepare");
for (const id of ["#sites", "#limit", "#ink"]) $(id).oninput = () => invalidate();
$("#download").onclick = () => {
  if (latest)
    save(
      "EquiSymbol-" + latest.task + ".json",
      new Blob([JSON.stringify(latest)], { type: "application/json" }),
    );
};
localize();
const key = params.get("sample");
example(Object.hasOwn(samples, key) ? key : zh ? "river" : "note");
if (params.get("run") === "1" && Object.hasOwn(samples, key) && key !== "blank") run(task);
