"use strict";
const $ = (selector) => document.querySelector(selector);
const param = new URLSearchParams(location.search);
let zh = param.get("lang") === "zh";
const t = (a, b) => (zh ? b : a);
function el(tag, cls = "", content = "") {
  const s = document.createElement(tag);
  s.className = cls;
  s.textContent = content;
  return s;
}
function button(label, fn, cls = "") {
  const s = el("button", cls, label);
  s.type = "button";
  s.onclick = fn;
  return s;
}
const examples = {
  letter: [
    "print",
    "Mia found the notebook in the station cafe. She took it to the lost property office.",
    ["Where did Mia find the notebook?", "What did Mia find?", "Where did she take it?"],
  ],
  river: [
    "print",
    "星期三，小陈把明信片寄到了杭州。星期五，小林把画册送到了上海。",
    ["谁把明信片寄到了杭州？", "小陈把明信片寄到了哪里？", "谁把画册送到了上海？"],
  ],
  coat: ["image", "", ["Who wore a coat?", "What color was the coat?"]],
  free: ["text", "", []],
};
let current = null,
  index = 0,
  mode = "working",
  busy = false,
  position = null,
  custom = null;
const state = { edits: new Map() };
const ms = (seconds) => (seconds * 1000).toFixed(1) + " ms";
const error = (e) => {
  const target = $("#error");
  target.hidden = !e;
  target.textContent = e ? e.message : "";
};
function locale() {
  document.documentElement.lang = zh ? "zh-Hans" : "en";
  document.title = t("Read a page", "视觉阅读") + " · EquiSymbol";
  for (const x of document.querySelectorAll("[data-zh]")) {
    if (!x.dataset.en) x.dataset.en = x.textContent;
    x.textContent = t(x.dataset.en, x.dataset.zh);
  }
  for (const x of document.querySelectorAll("[data-aria-zh]")) {
    if (!x.dataset.en) x.dataset.en = x.getAttribute("aria-label");
    x.setAttribute("aria-label", t(x.dataset.en, x.dataset.ariaZh));
  }
  $("#lang").textContent = t("中文", "English");
  $("#writer").href = zh ? "/visual?lang=zh" : "/visual";
  hint();
  if (current) render();
  else initial();
}
function hint() {
  let k = $("#mode").value;
  const msg = {
    print: t("Only the rendered picture reaches the model.", "模型只接收排印的图片。"),
    image: t(
      "PNG, JPEG or WebP, up to 4 megapixels. Start with clear horizontal print.",
      "上传不超过四百万像素的 PNG、JPEG 或 WebP。建议使用清晰的横排印刷体。",
    ),
    text: t("Each sign goes through the visual model.", "每个字形都经过视觉模型。"),
    tokens: t(
      "Separate the model’s native IDs with spaces or commas.",
      "使用空格或逗号分隔原生词元编号。",
    ),
    ink: t(
      "Open an exported glyph sheet. A spelling is optional.",
      "可上传导出的字形页，不要求有文字编码。",
    ),
  };
  $("#hint").textContent = custom?.title ? custom.title() + " · " + msg[k] : msg[k];
  $("#source").hidden = ["image", "ink"].includes(k);
  $("#upload").hidden = !$("#source").hidden;
  $("#upload").accept = k === "ink" ? ".html,text/html" : "image/jpeg,image/png,image/webp";
}
function initial() {
  $("#status").textContent = t("Ready", "就绪");
  $("#model").textContent = t("Local visual reader", "本地视觉阅读实验");
  $("#paper").replaceChildren(
    el(
      "p",
      "hint",
      t("Read the page to see which marks the model selects.", "阅读后可查看模型选择的原始字形。"),
    ),
  );
  $("#quotes").replaceChildren();
  $("#traces").replaceChildren();
}
function clear(keep = false) {
  current = null;
  index = 0;
  state.edits.clear();
  error(null);
  initial();
  if (!keep) {
    custom = null;
    $("#sample").value = "free";
  }
  hint();
}
function sample(name) {
  const [kind, source, questions] = examples[name];
  $("#mode").value = kind;
  $("#source").value = source;
  $("#questions").value = questions.join("\n");
  $("#upload").value = "";
  $("#sample").value = name;
  custom =
    name === "coat"
      ? { paper: true, title: () => t("Original printed line loaded", "已载入原始印刷图片") }
      : null;
  clear(true);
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

async function fileContent(file) {
  if (!file || file.size > 10000000 || !file.size)
    throw Error(t("Select a file of at most 10 MB.", "请选择 10 MB 以内的文件。"));
  return new Promise((resolve, reject) => {
    const f = new FileReader();
    f.onload = () => resolve(f.result.split(",")[1]);
    f.onerror = () => reject(Error(t("Cannot read file", "读取文件失败")));
    f.readAsDataURL(file);
  });
}
function bytesOf(data) {
  return Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
}
function save(view, label) {
  const h = el("a"),
    url = URL.createObjectURL(new Blob([bytesOf(view.file)], { type: "text/html" }));
  h.href = url;
  h.download = "EquiSymbol-" + label + ".html";
  h.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
async function field() {
  let k = $("#mode").value,
    s = $("#source").value;
  if (k === "text" || k === "print") {
    if (!s.trim()) throw Error(t("Add a passage first.", "请先输入原文。"));
    if (k === "print") return { image: printed(s).split(",")[1] };
    return { text: s };
  }
  if (k === "tokens") {
    if (!/^\s*\d+(?:(?:\s+|\s*,\s*)\d+)*\s*$/.test(s))
      throw Error(t("Enter a list of token IDs.", "请输入原生词元编号。"));
    return {
      tokens: s
        .trim()
        .split(/[\s,]+/)
        .map(Number),
    };
  }
  if (k === "ink" && custom?.file) return { ink: custom.file };
  if (k === "image" && custom?.paper) {
    const res = await fetch("/folio-coat.png");
    if (!res.ok)
      throw Error(
        t("The printed line requires a full source checkout.", "需要从完整仓库载入此原始图片。"),
      );
    return { image: await fileContent(await res.blob()) };
  }
  return { [k]: await fileContent($("#upload").files[0]) };
}
async function bitmap(data) {
  let blob = new Blob([bytesOf(data)]);
  return createImageBitmap(blob, { imageOrientation: "from-image" });
}
function cell(view, i, size = 48) {
  const canvas = el("canvas");
  canvas.width = canvas.height = size;
  const u = view.side;
  canvas
    .getContext("2d")
    .drawImage(
      current.atlases.get(view.atlas),
      (i % view.columns) * u,
      Math.floor(i / view.columns) * u,
      u,
      u,
      0,
      0,
      size,
      size,
    );
  return canvas;
}
function strip(view) {
  const div = el("div", "quote");
  for (let i = 0; i < view.count; i++) div.append(cell(view, i));
  return div;
}
function active(r, i) {
  return i >= r.start && i < r.end;
}
function choose(i) {
  index = i;
  for (const [j, c] of [...document.querySelectorAll(".card")].entries()) {
    c.classList.toggle("active", j === i);
    c.querySelector(".pick").setAttribute("aria-pressed", String(j === i));
  }
  showSource(true);
  selectTiles();
}
function merged(boxes) {
  const lines = [];
  for (let b of boxes) {
    if (!Array.isArray(b) || b.length !== 4 || b[2] <= b[0] || b[3] <= b[1]) continue;
    let last = lines.at(-1);
    if (
      last &&
      b[0] >= last[0] &&
      b[0] - last[2] < Math.max(b[3] - b[1], last[3] - last[1]) &&
      Math.min(last[3], b[3]) - Math.max(last[1], b[1]) > 0
    ) {
      last[1] = Math.min(last[1], b[1]);
      last[2] = Math.max(last[2], b[2]);
      last[3] = Math.max(last[3], b[3]);
    } else lines.push(b.slice());
  }
  return lines;
}
function crop(row) {
  if (!current.paper || !current.data.boxes) return strip(row.observed);
  const all = merged(current.data.boxes.slice(row.start, row.end)),
    out = el("div", "crop");
  for (const [x, y, x2, y2] of all) {
    const c = el("canvas"),
      w = x2 - x,
      h = y2 - y;
    c.width = w;
    c.height = h;
    c.getContext("2d").drawImage(current.paper, x, y, w, h, 0, 0, w, h);
    out.append(c);
  }
  return all.length ? out : strip(row.observed);
}

function showSource(scroll = false) {
  const { paper, data } = current,
    area = $("#paper"),
    row = data.rows[index];
  area.replaceChildren();
  if (paper) {
    const canvas = el("canvas", "source");
    canvas.width = paper.width;
    canvas.height = paper.height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(paper, 0, 0);
    if (data.boxes) {
      canvas.classList.add("click");
      const boxes = merged(data.boxes.slice(row.start, row.end));
      ctx.globalCompositeOperation = "multiply";
      for (const [x, y, x2, y2] of boxes) {
        ctx.fillStyle = "#ffdc85";
        ctx.fillRect(x, y, x2 - x, y2 - y);
        ctx.fillStyle = "#ab5327";
        ctx.fillRect(x, y2, x2 - x, Math.max(1, Math.round(paper.width / 500)));
      }
      canvas.onclick = (ev) => {
        const rect = canvas.getBoundingClientRect(),
          x = ((ev.clientX - rect.left) * canvas.width) / rect.width,
          y = ((ev.clientY - rect.top) * canvas.height) / rect.height;
        let at = data.boxes.findIndex(([l, u, r, b]) => x >= l && x < r && y >= u && y < b);
        if (at >= 0) openEdit(at);
      };
    }
    area.append(canvas);
    if (scroll && data.boxes && data.boxes[row.start]) {
      let y = (data.boxes[row.start][1] * canvas.clientHeight) / canvas.height;
      if (y < area.scrollTop || y + 40 > area.scrollTop + area.clientHeight)
        area.scrollTop = Math.max(0, y - area.clientHeight / 3);
    }
  } else {
    const a = el("div", "stream");
    for (let i = 0; i < data.original.count; i++) a.append(tile(data.original, i));
    area.append(a);
  }
}
function tools(view, label, reuse = false) {
  const d = el("div", "downloads");
  if (view.file) {
    d.append(button(t("Save", "保存"), () => save(view, label)));
    if (reuse)
      d.append(
        button(t("Use as page", "用作原页"), () => {
          $("#mode").value = "ink";
          $("#sample").value = "free";
          $("#upload").value = "";
          custom = {
            file: view.file,
            title: () => t("Loaded " + view.count + " glyphs", "已载入 " + view.count + " 个字形"),
          };
          clear(true);
          $("#questions").focus();
        }),
      );
  }
  return d;
}
function tile(view, i) {
  const s = button("", () => openEdit(i), "tile"),
    n = i + 1;
  s.dataset.at = i;
  s.title = t("Edit glyph " + n, "调整第 " + n + " 个字形");
  s.setAttribute("aria-label", s.title);
  s.classList.toggle("modified", current.data.changes.includes(i));
  s.append(cell(view, i));
  return s;
}
function selectTiles() {
  const row = current.data.rows[index];
  document
    .querySelectorAll(".tile")
    .forEach((node) => node.classList.toggle("cover", active(row, +node.dataset.at)));
}
function showTrace() {
  const area = $("#traces"),
    d = current.data,
    v = d[mode],
    orig = mode === "original";
  area.replaceChildren();
  const title = el("div", "line");
  title.append(
    el("h2", "", t("Glyph stream", "字形流")),
    el(
      "span",
      "tag",
      t(
        v.count + " marks  ·  " + d.changes.length + " edits",
        v.count + " 个字形 · " + d.changes.length + " 处修改",
      ),
    ),
  );
  const bar = el("div", "bar");
  const tabs = el("div", "downloads");
  for (const [value, name] of [
    ["working", t("Model view", "模型所见")],
    ["original", t("Original cuts", "原始切片")],
  ]) {
    const tab = button(name, () => {
      mode = value;
      showTrace();
    });
    tab.setAttribute("aria-pressed", String(value === mode));
    tabs.append(tab);
  }
  bar.append(tabs, tools(v, mode));
  const stream = el("div", "stream");
  for (let i = 0; i < v.count; i++) stream.append(tile(v, i));
  const tip = el(
    "p",
    "hint",
    orig
      ? t(
          "Cuts retain their coordinates. Select a glyph to compare it with the model’s view.",
          "原始切片保留页面坐标。点击字形可与模型所见对比。",
        )
      : t(
          "Choose any glyph to replace it and ask again. Highlight follows the selected answer.",
          "点击任意字形可替换该位置并重新提问。高亮部分对应选中的回答。",
        ),
  );
  area.append(title, bar, stream, tip);
  if (v.letters) {
    const box = el("details");
    box.append(
      el("summary", "", t("Inspect the spelling and native token IDs", "查看文字和原生词元编号")),
      el("code", "", v.letters.map((c) => c ?? "□").join("")),
      el(
        "code",
        "",
        v.tokens
          ? v.tokens.join(" ")
          : t("□ marks a picture with no unique spelling.", "□ 表示缺少唯一对应编码的字形。"),
      ),
    );
    area.append(box);
  }
  selectTiles();
}
function render() {
  const { data: d, questions: qs } = current,
    count = qs.length;
  $("#model").textContent = t(
    (d.model.total / 1e6).toFixed(2) + "M weights · CPU",
    d.model.total.toLocaleString() + " 个参数 · CPU",
  );
  $("#status").textContent = t(
    count + " questions · " + ms(d.seconds) + " total",
    count + " 个问题 · 共 " + ms(d.seconds),
  );
  const list = $("#quotes");
  list.replaceChildren();
  d.rows.forEach((row, i) => {
    const wrap = el("article", "card"),
      ask = button("", () => choose(i), "pick");
    ask.append(el("span", "index", String(i + 1).padStart(2, "0")), el("span", "", qs[i]));
    wrap.append(ask);
    const view = el("div", "view");
    view.append(crop(row));
    if (row.letters) view.append(el("div", "words", row.letters.map((c) => c ?? "□").join("")));
    const a = el("div", "measures");
    const location = t(
      "Glyphs " + (row.start + 1) + "–" + row.end,
      "第 " + (row.start + 1) + "–" + row.end + " 个字形",
    );
    a.append(
      el("span", "", location + " · " + ms(row.seconds)),
      el("span", "", t("Selection mass ", "选段概率 ") + (row.concentration * 100).toFixed(1) + "%"),
    );
    wrap.append(view, a);
    const details = el("details");
    details.append(el("summary", "", t("See the two streams", "对照两种字形流")));
    for (const [v, label, name] of [
      [row.observed, "crop", t("Original", "原图")],
      [row.selected, "prediction", t("Model", "模型")],
    ]) {
      const div = el("div", "bar");
      div.append(el("span", "tag", name), strip(v), tools(v, label + "-" + (i + 1), true));
      details.append(div);
    }
    if (row.tokens)
      details.append(el("code", "", t("Token IDs · ", "词元编号 · ") + row.tokens.join(" ")));
    else if (row.letters)
      details.append(
        el(
          "p",
          "hint",
          t(
            "□ means no unique spelling. The picture is retained.",
            "□ 表示没有唯一的文字编码。图片仍会保留。",
          ),
        ),
      );
    wrap.append(details);
    list.append(wrap);
  });
  list.append(
    el(
      "p",
      "hint",
      t(
        "One shared page read took " +
          ms(d.camera_seconds) +
          ". Selection mass measures the model’s preference among spans. It does not measure correctness.",
        "本页只读入一次，用时 " +
          ms(d.camera_seconds) +
          "。选段概率表示模型在候选片段中的偏好，高概率也可能选错。",
      ),
    ),
  );
  showTrace();
  choose(index);
}
function openEdit(i) {
  const { original, working } = current.data;
  position = i;
  $("#heading").textContent = t("Glyph ", "字形 ") + (i + 1);
  $("#letter").value = "";
  $("#mark").value = "";
  $("#problem").textContent = "";
  $("#reset").disabled = !state.edits.has(i);
  const pane = $("#compare");
  pane.replaceChildren();
  for (const [v, title] of [
    [original, t("Original", "原图")],
    [working, t("Model", "模型")],
  ]) {
    const wrap = el("div", "hint", title);
    wrap.prepend(cell(v, i));
    pane.append(wrap);
  }
  $("#editor").showModal();
}
async function run(edits, carry = false) {
  if (busy) return;
  busy = true;
  error(null);
  const button = $("#inputs"),
    area = $("#result");
  button.disabled = true;
  area.inert = true;
  $("#lang").disabled = true;
  area.setAttribute("aria-busy", "true");
  const before = $("#status").textContent;
  $("#status").textContent = t("Reading…", "正在阅读…");
  try {
    const qs = $("#questions")
      .value.split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (!qs.length || qs.length > 8)
      throw Error(t("Ask between one and eight questions.", "请输入 1 至 8 个问题。"));
    const source = carry ? current.source : await field();
    const request = {
      op: "folio",
      source,
      questions: qs.map((text) => ({ text })),
      anonymous: !$("#spell").checked,
      edits: [...edits.entries()].map(([at, put]) => ({ at, put })),
    };
    if (carry) request.from = current.data.original.fingerprint;
    const body = JSON.stringify(request);
    if (new Blob([body]).size > 20 * 1024 * 1024)
      throw Error(t("Try a smaller image.", "请换用较小的图片。"));
    const res = await fetch("/api/glyph", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    });
    const data = JSON.parse((await res.text()).trim().split("\n").at(-1));
    if (!res.ok || data.event !== "folio" || data.error)
      throw Error(data.error || t("Unable to read the page.", "无法读取页面。"));
    const atlases = new Map(),
      paper = source.image ? await bitmap(source.image) : null;
    for (const view of [
      data.working,
      data.original,
      ...data.rows.flatMap((r) => [r.selected, r.observed]),
    ]) {
      if (!atlases.has(view.atlas)) atlases.set(view.atlas, await bitmap(view.atlas));
    }
    current = { data, source, questions: qs, atlases, paper };
    state.edits = edits;
    index = carry ? Math.min(index, qs.length - 1) : 0;
    render();
    if (!carry && matchMedia("(max-width:740px)").matches) area.scrollIntoView({ block: "start" });
  } catch (e) {
    error(e);
    $("#status").textContent = before;
    $("#error").scrollIntoView({ block: "nearest" });
  } finally {
    button.disabled = false;
    area.inert = false;
    $("#lang").disabled = false;
    area.setAttribute("aria-busy", "false");
    busy = false;
  }
}

$("#lang").onclick = () => {
  zh = !zh;
  locale();
};
$("#sample").onchange = () => sample($("#sample").value);
$("#mode").onchange = () => {
  $("#upload").value = "";
  clear();
};
$("#source").oninput = () => clear();
$("#upload").onchange = () => clear();
$("#letter").oninput = () => {
  $("#mark").value = "";
};
$("#mark").onchange = () => {
  $("#letter").value = "";
};
$("#cancel").onclick = () => $("#editor").close();
$("#reset").onclick = () => {
  let edits = new Map(state.edits);
  edits.delete(position);
  $("#editor").close();
  run(edits, true);
};
$("#change").onsubmit = async (e) => {
  e.preventDefault();
  const value = $("#letter").value,
    file = $("#mark").files[0];
  const edits = new Map(state.edits);
  try {
    if (!file && [...value].length !== 1)
      throw Error(t("Type one sign or supply its image.", "请输入单个字形或上传一张图片。"));
    edits.set(position, file ? { mark: await fileContent(file) } : { text: value });
    if (edits.size > 16)
      throw Error(
        t("Restore a change before adding a seventeenth.", "请先恢复一处编辑，最多可更改 16 处。"),
      );
    $("#editor").close();
    run(edits, true);
  } catch (e) {
    $("#problem").textContent = e.message;
  }
};
$("#form").onsubmit = (e) => {
  e.preventDefault();
  run(new Map(state.edits), !!current);
};
$("#questions").oninput = () => {
  if (current)
    $("#status").textContent = t("Earlier questions · Read to update", "上次结果 · 请重新阅读");
};
$("#spell").onchange = () => {
  if (current) run(new Map(state.edits), true);
};
const key = param.get("sample");
sample(Object.hasOwn(examples, key) ? key : zh ? "river" : "letter");
locale();
if (param.get("run") === "1" && $("#sample").value !== "free") run(new Map());
