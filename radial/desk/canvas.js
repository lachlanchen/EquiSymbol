"use strict";
const $ = (k) => document.getElementById(k),
  all = (sel) => [...document.querySelectorAll(sel)];
const view = new URLSearchParams(window.location.search);
let en = view.get("lang") === "en";
const label = (zh, english) => (en ? english : zh);
const put = (id, word) => ($(id).textContent = word);
const show = (id, flag) => ($(id).hidden = !flag);
const activate = (id, flag) => ($(id).disabled = !flag);
const image = (b) => "data:image/png;base64," + b;
const copy = (x) => JSON.parse(JSON.stringify(x));
const pixels = (k) => k.getContext("2d", { willReadFrequently: true });
const raw = document.createElement("canvas"),
  zoom = $("loupe");
const mono = pixels(raw),
  glass = pixels(zoom);
let active = false;
let page,
  holes = new Set(),
  answer,
  initial,
  selected = 0,
  readback;
let sourceFile = null,
  swap = false,
  changed = false,
  brush = "ink",
  isDown = false,
  last = null;
const samples = {
  history: "甲骨文、金文、小□、隶书、楷书。",
  verse: "春眠不觉□，处处闻啼鸟。夜来风雨声，花落知多□。",
  english: "The sun rises in the east and sets in the w□st.",
};
const notices = (warn) => {
  show("notice", !!warn);
  put("notice", warn || "");
};
function note() {
  put("state", active ? label("处理中", "Working") : label("本机运行", "Local"));
}
function setBusy(value) {
  active = value;
  document.body.toggleAttribute("data-busy", value);
  for (const node of all(".workspace,.sets")) node.inert = value;
  $("switch").disabled = value;
  note();
}
async function work(f) {
  if (active) return;
  notices();
  setBusy(true);
  try {
    await f();
  } catch (e) {
    notices(e.message || String(e));
  } finally {
    setBusy(false);
    buttons();
  }
}
async function ask(step, fields) {
  const response = await fetch("/api/glyph", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ op: "canvas", step, ...fields }),
  });
  const text = await response.text();
  const result = JSON.parse(text.trim());
  if (!response.ok || result.error) throw Error(result.error || "HTTP " + response.status);
  if (result.event !== "canvas" || result.step !== step)
    throw Error(label("文件不完整，请重试。", "Incomplete reply. Please try again."));
  return result;
}
function fromFile(file) {
  if (!file || !file.size || file.size > 14 * 1024 * 1024)
    throw Error(label("请选择小于 14 MB 的非空文件。", "Choose a nonempty file up to 14 MB."));
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onerror = () => reject(Error(label("无法打开这个文件。", "Could not open this file.")));
    r.onload = () => resolve(r.result.split(",")[1]);
    r.readAsDataURL(file);
  });
}
function save(name, code, mime) {
  const bytes = Uint8Array.from(atob(code), (c) => c.charCodeAt(0));
  const href = URL.createObjectURL(new Blob([bytes], { type: mime }));
  const a = document.createElement("a");
  a.href = href;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(href), 60000);
}
function samplesActive(name) {
  for (const b of all(".sample")) {
    b.classList.toggle("selected", b.id === name);
    b.setAttribute("aria-pressed", String(b.id === name));
  }
}
function resetOutput() {
  answer = null;
  initial = null;
  readback = null;
  selected = 0;
  changed = false;
  isDown = false;
  last = null;
  raw.width = 0;
  raw.height = 0;
}
function stale() {
  page = null;
  holes.clear();
  swap = false;
  resetOutput();
  notices();
  samplesActive("");
  display();
}
function toggleFile(file) {
  sourceFile = file;
  show("attachment", !!file);
  show("type", !file);
  show("text", !file);
  show("add", !file);
  show("scanmode", !!file && file.kind === "image");
  if (file) put("filename", file.name);
}
function buttons() {
  const complete = !!answer,
    have = !!page && !!page.cells.length;
  active || note();
  for (const k of ["before", "next"]) activate(k, complete && answer.positions.length > 1 && !changed);
  for (const k of ["custom", "paint"]) activate(k, have && !changed);
  for (const k of ["forward", "saveEQG", "saveHTML"])
    activate(k, have && !changed && (complete || holes.size === 0));
  for (const k of ["ink", "eraser"]) activate(k, complete);
  for (const k of ["interpret", "stampOpen", "stampSave", "threshold"]) activate(k, complete && !changed);
  activate("add", !sourceFile);
  activate("unmask", have && holes.size > 0 && !changed);
  activate("apply", complete && changed);
  activate("undo", complete && (changed || answer.digest !== initial?.digest));
  activate("prepare", sourceFile || $("text").value);
  $("ink").classList.toggle("pressed", complete && brush === "ink");
  $("eraser").classList.toggle("pressed", complete && brush === "eraser");
  $("custom").classList.toggle("pressed", swap);
  put(
    "command",
    holes.size
      ? label(
          "补全 " + holes.size + " 处",
          holes.size === 1 ? "Fill the gap" : "Fill " + holes.size + " gaps",
        )
      : label("重画整页", "Redraw all"),
  );
  put(
    "instruction",
    changed
      ? label("请先应用修改或还原画面。", "Apply or reset the changes first.")
      : swap
        ? label(
            "选择一个要换入图片的位置，再打开单字图。",
            "Choose a position and then the image for that glyph.",
          )
        : label(
            "点选字形可遮盖或还原。没有空位时，可选择重画所有字形。",
            "Click to hide or reveal. With no gaps you can redraw every glyph.",
          ),
  );
  show("named", !!readback);
}
function cellNode(code, style, title, onClick) {
  const node = document.createElement(onClick ? "button" : "span");
  node.className = style;
  node.title = title;
  node.setAttribute("aria-label", title);
  const tile = document.createElement("img");
  tile.src = image(code);
  tile.alt = "";
  tile.draggable = false;
  node.appendChild(tile);
  if (onClick) node.onclick = onClick;
  return node;
}
function drawSource() {
  const here = $("source");
  here.replaceChildren();
  if (!page) {
    here.textContent = label("读入页面后，可以点选要补的位置。", "Open a page and choose cells to hide.");
    put("count", "");
    return;
  }
  put("count", label(page.cells.length + " 格", page.cells.length + " cells"));
  const frag = document.createDocumentFragment();
  page.cells.forEach((code, i) => {
    const hidden = holes.has(i),
      title = label("第 " + (i + 1) + " 格", "Cell " + (i + 1));
    const node = cellNode(code, "unit" + (hidden ? " cover" : ""), title, () => {
      if (active || changed) return;
      if (swap) {
        $("glyph").dataset.slot = String(i);
        $("glyph").click();
        return;
      }
      if (holes.has(i)) holes.delete(i);
      else holes.add(i);
      editSource(i);
    });
    node.dataset.pos = String(i + 1);
    node.setAttribute("aria-pressed", String(hidden));
    frag.append(node);
  });
  here.append(frag);
}
function editSource(focus) {
  const top = $("source").scrollTop;
  resetOutput();
  notices();
  display();
  $("source").scrollTop = top;
  if (focus !== undefined) $("source").children[focus]?.focus({ preventScroll: true });
}
function showInk() {
  const out = $("result");
  out.replaceChildren();
  if (!page || (!answer && holes.size)) {
    out.textContent = label("等待模型补字。", "Waiting for a drawing.");
    put("proof", "");
    put("runtime", "");
    put("outputCount", "");
    return;
  }
  const field = answer?.result || page;
  const focus = new Map((answer?.positions || []).map((k, i) => [k, i]));
  const frag = document.createDocumentFragment();
  field.cells.forEach((code, i) => {
    const j = focus.get(i);
    const title = label("第 " + (i + 1) + " 格", "Cell " + (i + 1));
    const node = cellNode(
      code,
      j == null ? "still" : "unit" + (j === selected ? " focused" : ""),
      title,
      j == null ? null : () => choose(j),
    );
    if (j != null) node.setAttribute("aria-pressed", String(j === selected));
    frag.append(node);
  });
  out.append(frag);
  const stamp = !!answer && answer.digest !== initial?.digest;
  put(
    "outputCount",
    !answer ? label("原图", "Source") : stamp ? label("已修改", "Edited") : label("模型输出", "Generated"),
  );
  put("runtime", answer && !stamp ? Math.round(1000 * answer.seconds) + " ms" : "");
  put(
    "proof",
    !answer
      ? label("尚未重画。导出会保留所有原图。", "Original images. No redraw.")
      : stamp
        ? label("已应用自定义像素。下载将包含修改。", "Your custom pixels are included in downloads.")
        : holes.size
          ? label(
              "绿色框中是新画出的字形。其余 " + (field.cells.length - holes.size) + " 格保留原始像素。",
              "New drawings are outlined. The other " +
                (field.cells.length - holes.size) +
                " cells retain their pixels.",
            )
          : label("模型看到了全部输入，按原顺序逐字重画。", "All cells were visible for this redraw."),
  );
}
function drawNames() {
  const box = $("letters");
  box.replaceChildren();
  if (!answer || !readback) {
    box.textContent = label("可独立读回新画出的字形。", "Read just the returned stamps.");
    return;
  }
  const frag = document.createDocumentFragment();
  readback.names.forEach((word, i) => {
    const node = document.createElement("button");
    node.className = "guess" + (i === selected ? " focused" : "");
    node.title = label("第 " + (answer.positions[i] + 1) + " 格", "Cell " + (answer.positions[i] + 1));
    if (word == null) {
      const tile = document.createElement("img");
      tile.src = image(answer.result.cells[answer.positions[i]]);
      tile.alt = label("保留原图", "Kept as ink");
      node.append(tile);
    } else {
      const term = document.createElement("strong");
      term.dir = "auto";
      term.textContent = { " ": "␣", "\n": "↵", "\t": "⇥" }[word] || word;
      node.append(term);
    }
    const mini = document.createElement("small");
    mini.textContent = (100 * readback.confidence[i]).toFixed(1) + "%";
    node.append(mini);
    node.onclick = () => choose(i);
    frag.append(node);
  });
  box.append(frag);
  const paper = readback.names.filter((x) => x == null).length;
  put(
    "retained",
    label(
      readback.names.length - paper + " 格读为文字，" + paper + " 格保留图像",
      readback.names.length - paper + " named · " + paper + " kept as ink",
    ),
  );
}
function focus() {
  const ok = !!answer;
  $("loupe").setAttribute("aria-disabled", String(!ok));
  show("empty", !ok);
  put("current", ok ? selected + 1 + " / " + answer.positions.length : "—");
  put(
    "location",
    ok
      ? label("第 " + (answer.positions[selected] + 1) + " 格", "Cell " + (answer.positions[selected] + 1))
      : label("灰度图", "Greyscale"),
  );
  if (!ok) return;
  glass.imageSmoothingEnabled = false;
  glass.drawImage(raw, selected * 16, 0, 16, 16, 0, 0, 256, 256);
  glass.beginPath();
  for (let i = 1; i < 16; i++) {
    glass.moveTo(0.5 + i * 16, 0);
    glass.lineTo(0.5 + i * 16, 256);
    glass.moveTo(0, 0.5 + i * 16);
    glass.lineTo(256, 0.5 + i * 16);
  }
  glass.strokeStyle = "rgba(102,119,103,.20)";
  glass.lineWidth = 1;
  glass.stroke();
}
function choose(k) {
  if (!answer || active || changed) return;
  selected = (k + answer.positions.length) % answer.positions.length;
  const hits = all("#result button");
  hits.forEach((b, j) => {
    b.classList.toggle("focused", j === selected);
    b.setAttribute("aria-pressed", String(j === selected));
  });
  const target = hits[selected];
  if (target && $("result").scrollHeight > $("result").clientHeight)
    $("result").scrollTop +=
      target.getBoundingClientRect().top - $("result").getBoundingClientRect().top - 35;
  all("#letters button").forEach((b, j) => b.classList.toggle("focused", j === selected));
  focus();
}
function display() {
  drawSource();
  showInk();
  focus();
  drawNames();
  buttons();
}
async function attach(a, newRun = false) {
  if (a.source !== page.surface || a.positions.length === 0) throw Error("Unexpected source.");
  const pic = new Image();
  pic.src = image(a.stamps);
  await pic.decode();
  if (pic.width !== a.positions.length * 16 || pic.height !== 16) throw Error("Unexpected size.");
  raw.width = pic.width;
  raw.height = 16;
  mono.drawImage(pic, 0, 0);
  if (newRun) {
    initial = copy(a);
    selected = 0;
    brush = "ink";
  }
  answer = a;
  changed = false;
  readback = null;
  last = null;
  isDown = false;
  display();
}
async function paint() {
  const p = await ask("paint", { frames: page.frames, gaps: [...holes].sort((a, b) => a - b) });
  swap = false;
  await attach(p, true);
}
async function install(o) {
  page = o.page;
  holes = new Set(o.gaps || []);
  swap = false;
  resetOutput();
  display();
  if (holes.size) await paint();
}
async function readSource() {
  let source;
  if (sourceFile) {
    const f = sourceFile;
    const kind = f.kind === "image" ? $("scanmode").value : f.kind;
    if (kind === "frames") source = { kind, frames: f.files };
    else if (f.files.length === 1) source = { kind, file: f.files[0] };
    else throw Error(label("多张图片请选字形流 PNG。", "Use Framed PNG for multiple pictures."));
  } else source = { kind: $("type").value, line: $("text").value };
  await install(await ask("source", source));
}
async function example(name) {
  stale();
  samplesActive(name);
  $("type").value = "type";
  if (name === "mixed") {
    const r = await fetch("/ink");
    if (!r.ok) throw Error("Sample unavailable.");
    toggleFile({
      name: label("原始图文样本", "Original mixed page"),
      files: [await fromFile(await r.blob())],
      kind: "sheet",
    });
  } else {
    toggleFile(null);
    $("text").value = samples[name];
  }
  await readSource();
}
async function files(fileList) {
  const rows = Array.from(fileList);
  if (!rows.length) return;
  stale();
  if (rows.reduce((n, f) => n + f.size, 0) > 14 * 1024 * 1024)
    throw Error(label("文件总大小超过 14 MB。", "14 MB total file limit."));
  const first = rows[0].name;
  const ext = first.toLowerCase().split(".").at(-1);
  const kind = ext === "eqg" ? "eqg" : ext === "html" ? "sheet" : "image";
  if (rows.length > 1) rows.sort((a, b) => a.name.localeCompare(b.name, "en", { numeric: true }));
  $("scanmode").value = rows.length > 1 ? "frames" : "photo";
  const f = {
    name: first + (rows.length === 1 ? "" : " + " + (rows.length - 1)),
    files: await Promise.all(rows.map(fromFile)),
    kind,
  };
  toggleFile(f);
  if (kind === "image" && rows.length === 1 && $("scanmode").value === "photo") {
    // A valid frame already contains its boundaries. Otherwise segment the photo.
    const o = await ask("source", { kind: "frames", frames: f.files }).catch(() => null);
    if (o) {
      $("scanmode").value = "frames";
      await install(o);
      return;
    }
  }
  await readSource();
}
async function savePage(format) {
  const o = answer?.result || page;
  const r = await ask("export", { frames: o.frames, format });
  if (r.surface !== o.surface) throw Error("Stale page.");
  save("glyphs." + format, r[format], format === "html" ? "text/html" : "application/octet-stream");
  if (format === "eqg")
    put(
      "proof",
      label(
        r.codewords + " 个编码位置，其中 " + r.images.length + " 个按地址还原图形。",
        r.codewords + " code positions · " + r.images.length + " image references.",
      ),
    );
}
async function interpret() {
  const r = await ask("read", { stamps: answer.stamps, minimum: Number($("threshold").value) });
  if (r.digest !== answer.digest) throw Error("Image changed.");
  readback = r;
  drawNames();
}
async function change(code) {
  const r = await ask("replace", { frames: page.frames, positions: answer.positions, stamps: code });
  if (r.positions.length !== answer.positions.length) throw Error("Different length.");
  await attach(r);
}
function draw(e) {
  if (!isDown || active || !answer) return;
  const bounds = zoom.getBoundingClientRect();
  const col = Math.floor(((e.clientX - bounds.x) * 16) / bounds.width);
  const row = Math.floor(((e.clientY - bounds.y) * 16) / bounds.height);
  if (col < 0 || col >= 16 || row < 0 || row >= 16) return;
  const [x0, y0] = last || [col, row];
  const n = Math.max(1, Math.abs(x0 - col), Math.abs(y0 - row));
  mono.fillStyle = brush === "ink" ? "#000" : "#fff";
  for (let i = 0; i <= n; i++)
    mono.fillRect(
      selected * 16 + Math.round(x0 + ((col - x0) * i) / n),
      Math.round(y0 + ((row - y0) * i) / n),
      1,
      1,
    );
  last = [col, row];
  if (!changed) {
    changed = true;
    readback = null;
    drawNames();
    buttons();
  }
  focus();
}
function localize() {
  document.documentElement.lang = en ? "en" : "zh-Hans";
  document.title = label("EquiSymbol · 字形画布", "EquiSymbol · Glyph canvas");
  for (const e of all("[data-en]")) {
    if (!e.dataset.zh) e.dataset.zh = e.textContent.trim();
    e.textContent = en ? e.dataset.en : e.dataset.zh;
  }
  $("text").placeholder = label(
    "输入一句话，想补的位置写 □",
    "Write a sentence. Use □ to mark missing cells.",
  );
  put("switch", en ? "中文" : "English");
  note();
  display();
}
function unbind(id, callback) {
  $(id).onchange = () => {
    const files = Array.from($(id).files);
    $(id).value = "";
    if (files.length) work(() => callback(files));
  };
}
$("switch").onclick = () => {
  en = !en;
  localize();
};
for (const item of all(".sample")) item.onclick = () => work(() => example(item.id));
$("text").oninput = stale;
$("text").onkeydown = (e) => {
  if (!e.isComposing && e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
    e.preventDefault();
    work(readSource);
  }
};
$("text").onpaste = (e) => {
  const filesIn = Array.from(e.clipboardData?.files || []);
  if (filesIn.length) {
    e.preventDefault();
    work(() => files(filesIn));
  }
};
$("type").onchange = () => {
  stale();
  if ($("text").value) work(readSource);
};
$("scanmode").onchange = () => {
  stale();
  if (sourceFile) work(readSource);
};
$("prepare").onclick = () => work(readSource);
$("add").onclick = () => {
  const a = $("text");
  a.setRangeText("□", a.selectionStart, a.selectionEnd, "end");
  stale();
  a.focus();
};
$("clear").onclick = () => {
  toggleFile(null);
  $("text").value = "";
  stale();
  $("text").focus();
};
$("return").onclick = () => {
  toggleFile(null);
  stale();
  $("text").focus();
};
$("browse").onclick = () => $("upload").click();
unbind("upload", files);
document.addEventListener("dragover", (e) => {
  e.preventDefault();
  if (!active) $("drop").classList.add("drag");
});
document.addEventListener("dragleave", (e) => {
  if (!e.relatedTarget) $("drop").classList.remove("drag");
});
document.addEventListener("drop", (e) => {
  e.preventDefault();
  $("drop").classList.remove("drag");
  if (!active && e.dataTransfer?.files?.length) work(() => files(e.dataTransfer.files));
});
$("paint").onclick = () => work(paint);
$("unmask").onclick = () => {
  holes.clear();
  editSource();
};
$("custom").onclick = () => {
  swap = !swap;
  buttons();
};
unbind("glyph", async (list) => {
  const address = Number($("glyph").dataset.slot);
  const r = await ask("stamp", { frames: page.frames, address, file: await fromFile(list[0]) });
  holes.delete(address);
  swap = false;
  samplesActive("");
  page = r.page;
  fromPage();
  editSource();
});
function fromPage() {
  toggleFile({ kind: "frames", files: page.frames, name: label("当前字形页", "Current glyph page") });
}
$("forward").onclick = () => {
  page = answer?.result || page;
  holes.clear();
  swap = false;
  fromPage();
  samplesActive("");
  editSource();
};
$("saveEQG").onclick = () => work(() => savePage("eqg"));
$("saveHTML").onclick = () => work(() => savePage("html"));
$("before").onclick = () => choose(selected - 1);
$("next").onclick = () => choose(selected + 1);
$("ink").onclick = () => {
  brush = "ink";
  buttons();
};
$("eraser").onclick = () => {
  brush = "erase";
  buttons();
};
zoom.onpointerdown = (e) => {
  if (!answer || active || e.button !== 0) return;
  e.preventDefault();
  zoom.setPointerCapture(e.pointerId);
  isDown = true;
  last = null;
  draw(e);
};
zoom.onpointermove = draw;
zoom.onpointercancel =
  zoom.onlostpointercapture =
  zoom.onpointerup =
    () => {
      isDown = false;
      last = null;
    };
zoom.onkeydown = (e) => {
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault();
    choose(selected + (e.key === "ArrowLeft" ? -1 : 1));
  }
};
$("undo").onclick = () => work(() => attach(initial));
$("apply").onclick = () => work(() => change(raw.toDataURL("image/png").split(",")[1]));
$("stampSave").onclick = () => save("stamps.png", answer.stamps, "image/png");
$("stampOpen").onclick = () => $("importInk").click();
unbind("importInk", async (list) => change(await fromFile(list[0])));
$("interpret").onclick = () => work(interpret);
$("threshold").onchange = () => {
  if (readback) work(interpret);
};
$("spelled").onclick = () => save("reading.eqg", readback.wire.eqg, "application/octet-stream");
localize();
const demo = view.get("demo");
work(() => example(Object.hasOwn(samples, demo) || demo === "mixed" ? demo : "history"));
