"use strict";
const el = (id) => document.getElementById(id),
  put = (id, s) => (el(id).textContent = s),
  show = (id, v) => (el(id).hidden = !v);
const params = new URLSearchParams(location.search);
const en = params.get("lang") === "en";
const t = (zh, english) => (en ? english : zh);
const cellsLabel = (n) => n + t(" 格", n === 1 ? " cell" : " cells");
if (en) {
  document.documentElement.lang = "en";
  document.title = "EquiSymbol · Writing in pictures";
  for (const node of document.querySelectorAll("[data-en]")) node.textContent = node.dataset.en;
  put("lang", "中文");
  for (const node of document.querySelectorAll("a")) node.search = "?lang=en";
}
el("lang").onclick = () => {
  const url = new URL(location);
  url.searchParams.set("lang", t("en", "zh"));
  location.href = url.href;
};
const samples = {
  qa: [
    t("谁把第一张照片放进了相册？", "Who put the first photograph in the album?"),
    "passage",
    t(
      "林老师在湖边拍了三张照片。回到学校以后，小周把第一张照片放进了相册，小李把另外两张贴在墙上。",
      "Ana took three photographs by the lake. Back at school, Tom put the first photograph in the album and Lee pinned the other two on the wall.",
    ),
  ],
  trans: [
    t(
      "请翻译成中文。\nThe children opened the book and looked at the pictures.",
      "Translate into English.\n孩子们打开书，看着里面的图画。",
    ),
    "none",
    "",
  ],
  story: [
    t(
      "请给我山字的读音，依次展示甲骨文和金文，并引用有编号的英文字源说明。",
      "How is 山 pronounced? Show the oracle bone and bronze forms in that order and quote the numbered source about its origin in English.",
    ),
    "room",
    "",
  ],
};
let sequence = Promise.resolve(),
  working = false,
  version = 0,
  page = { q: null, s: null },
  attaching = "q",
  response,
  pristine,
  transcript,
  index = 0,
  nib = null,
  inspecting = 0;
const inputTimers = {};
const imgsrc = (p) => "data:image/png;base64," + p;
const command = (op, step, rest) => {
  const task = async () => {
    const response = await fetch("/api/glyph", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ op, step, ...rest }),
    });
    const bundle = (await response.text())
      .trim()
      .split("\n")
      .filter(Boolean)
      .map((x) => JSON.parse(x));
    for (const event of bundle) if (event.error) throw Error(event.error);
    const done = bundle.find((x) => x.event === op && x.step === step);
    if (!response.ok || !done) throw Error(t("服务没有返回结果。", "No result from the local model."));
    return done;
  };
  const answer = sequence.then(task);
  sequence = answer.catch(() => {});
  return answer;
};
function message(note = "") {
  show("notice", !!note);
  put("notice", note);
}
function state(word) {
  put("state", word);
}
async function use(label, action) {
  if (working) return;
  working = true;
  message();
  const ticket = version;
  el("work").setAttribute("aria-busy", "true");
  el("work").inert = true;
  state(label);
  try {
    await action(ticket);
  } catch (e) {
    message(e.message);
    state(t("未完成", "Incomplete"));
  } finally {
    el("work").inert = false;
    el("work").setAttribute("aria-busy", "false");
    working = false;
  }
}
async function b64(file) {
  if (file.size > 10 * 1024 * 1024) throw Error(t("请使用小于 10 MB 的文件。", "Use a file below 10 MB."));
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).split(",")[1]);
    r.onerror = () => reject(Error("File read failed"));
    r.readAsDataURL(file);
  });
}
function pic(x) {
  const n = new Image();
  n.alt = "";
  n.src = imgsrc(x);
  n.draggable = false;
  return n;
}
function pack(field, p, mode) {
  page[field] = p;
  const stage = el(field + "Ink");
  stage.replaceChildren();
  const file = p && mode === "file";
  el(field).hidden = !!file;
  el(field + "Insert").hidden = !!file;
  el(field + "Attach").hidden = runs[field].length > 0;
  el(field + "Attach").querySelector("span").textContent = file
    ? t("改用文字", "Use text")
    : t("改用图片", "Use image");
  put(field + "Status", p ? cellsLabel(p.cells.length) + " · " + p.surface.slice(0, 8) : "");
  if (p)
    for (const [j, x] of p.cells.entries()) {
      const node = pic(x);
      activateMark(node, field, j);
      if (p.cells.length < 4 && file) node.className = "big";
      stage.append(node);
    }
}
function resetWords() {
  transcript = undefined;
  show("transcript", false);
  el("words").replaceChildren();
}
function invalidate() {
  version++;
  response = pristine = undefined;
  resetWords();
  show("empty", true);
  show("out", false);
  show("visit", false);
  message();
  state(t("就绪", "Ready"));
  el("reply").replaceChildren();
}
function usingSource() {
  return ["passage", "article"].includes(el("source").value);
}
function shapeMode() {
  return el("shape").checked ? "shape" : "type";
}
async function preview(k, n) {
  if (n !== version || page[k] || (!el(k).value && !runs[k].length) || el(k).hidden) return;
  const result = runs[k].length
    ? await command("written", "weave", { kind: shapeMode(), fields: fieldsFor(k) })
    : await command("canvas", "source", { kind: shapeMode(), line: el(k).value });
  if (n === version) pack(k, result.page, "type");
}
function previews(delay = 260) {
  const n = version;
  for (const k of ["q", "s"]) {
    clearTimeout(inputTimers[k]);
    if (k === "q" || usingSource())
      inputTimers[k] = setTimeout(() => {
        if (!working)
          preview(k, n).catch((e) => {
            if (n === version) message(e.message);
          });
      }, delay);
  }
}
function mode() {
  const k = el("source").value;
  show("sBox", usingSource());
  show("shelf", ["fit", "room"].includes(k));
}
function preset(name) {
  const [question, kind, evidence] = samples[name] || ["", "none", ""];
  invalidate();
  restoreBoxes("q");
  restoreBoxes("s");
  pack("s", null);
  pack("q", null);
  el("q").value = question;
  el("s").value = evidence;
  el("source").value = kind;
  for (const id in samples) el(id).setAttribute("aria-pressed", String(name === id));
  mode();
  previews(0);
}
for (const k of [...Object.keys(samples), "clear"]) el(k).onclick = () => preset(k);
el("source").onchange = () => {
  invalidate();
  mode();
  previews();
};
el("shape").onchange = () => {
  invalidate();
  for (const k of ["q", "s"]) if (!el(k).hidden) pack(k, null);
  previews(0);
};
// These are separate text controls and immutable picture runs. No placeholder
// character can collide with typed input, even in a script the font lacks.
const runs = { q: [], s: [] },
  activeBox = {};
let pendingInsert;
function fieldsFor(k) {
  const a = [el(k).value];
  for (const r of runs[k]) a.push(r.page.frames, r.tail.value);
  return a;
}
function restoreBoxes(k) {
  el(k + "Runs").replaceChildren();
  runs[k] = [];
  activeBox[k] = el(k);
}
function changed(k) {
  invalidate();
  pack(k, null);
  previews();
}
function editBox(k, area) {
  area.onfocus = () => {
    activeBox[k] = area;
  };
  area.oninput = () => changed(k);
  area.onkeydown = (e) => {
    if (!e.isComposing && e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      el("write").click();
    }
  };
  area.onpaste = (e) => {
    const list = Array.from(e.clipboardData?.files || []).filter((f) => f.type.startsWith("image/"));
    if (!list.length) return;
    e.preventDefault();
    upload(k, list, area);
  };
  area.ondragover = (e) => {
    if (Array.from(e.dataTransfer?.types || []).includes("Files")) e.preventDefault();
  };
  area.ondrop = (e) => {
    const list = Array.from(e.dataTransfer?.files || []);
    if (!list.length) return;
    e.preventDefault();
    upload(k, list, area);
  };
}
function removeRun(k, r) {
  const i = runs[k].indexOf(r);
  if (i < 0 || working) return;
  const previous = i ? runs[k][i - 1].tail : el(k);
  const split = previous.value.length;
  previous.value += r.tail.value;
  r.block.remove();
  runs[k].splice(i, 1);
  changed(k);
  previous.focus();
  previous.setSelectionRange(split, split);
}
function addRun(k, area, result) {
  const slot = area === el(k) ? 0 : runs[k].findIndex((r) => r.tail === area) + 1;
  if (area !== el(k) && !slot) throw Error(t("请重新选择插入位置。", "Place the cursor again."));
  const a = area.selectionStart,
    b = area.selectionEnd;
  // An index in the middle of a supplementary code point cannot delimit two fields.
  for (const point of [a, b]) {
    const before = area.value.charCodeAt(point - 1),
      after = area.value.charCodeAt(point);
    if (before >= 0xd800 && before <= 0xdbff && after >= 0xdc00 && after <= 0xdfff)
      throw Error(t("请在两个字符之间插入。", "Place the cursor between characters."));
  }
  const block = document.createElement("div"),
    tail = document.createElement("textarea"),
    row = document.createElement("div"),
    preview = document.createElement("div"),
    remove = document.createElement("button"),
    status = document.createElement("span");
  const run = { page: result.page, block, tail };
  row.className = "attached";
  preview.className = "run";
  for (const img of result.page.cells) preview.append(pic(img));
  status.textContent = routeLabel(result);
  remove.type = "button";
  remove.className = "flat";
  remove.textContent = t("移除", "Remove");
  remove.onclick = () => removeRun(k, run);
  row.append(preview, status, remove);
  tail.dir = "auto";
  tail.rows = 2;
  tail.maxLength = 768;
  tail.placeholder = t("在图后继续输入…", "Continue after the image…");
  tail.setAttribute("aria-label", t("图后的文字", "Text following the image"));
  tail.value = area.value.slice(b);
  area.value = area.value.slice(0, a);
  editBox(k, tail);
  block.append(row, tail);
  el(k + "Runs").insertBefore(block, runs[k][slot]?.block || null);
  runs[k].splice(slot, 0, run);
  activeBox[k] = tail;
  return tail;
}
function routeLabel(result) {
  const mode = result.capture?.mode;
  return (
    (mode === "whole" ? t("整图 · ", "Whole · ") : mode ? t("分格 · ", "Page · ") : "") +
    cellsLabel(result.page.cells.length)
  );
}
async function readFile(files) {
  const name = files[0].name.toLowerCase();
  const kind = name.endsWith(".html") ? "sheet" : name.endsWith(".eqg") ? "eqg" : el("format").value;
  if (files.length > 1 && kind !== "frames") throw Error(t("一次只选一页。", "Choose a single page."));
  const raw =
    kind === "frames" ? { frames: await Promise.all(files.map(b64)) } : { file: await b64(files[0]) };
  return kind === "photo"
    ? command("written", "photo", { kind, ...raw })
    : command("canvas", "source", { kind, ...raw });
}
async function upload(k, files, area) {
  if (!files.length || working) return;
  let destination;
  await use(t("正在读图", "Reading pixels"), async () => {
    if (area && runs[k].length >= 16)
      throw Error(t("一栏最多可插入 16 组图。", "Use up to 16 image runs per field."));
    const result = await readFile(files);
    if (area) {
      destination = addRun(k, area, result);
      invalidate();
      pack(k, null);
      await preview(k, version);
    } else {
      invalidate();
      restoreBoxes(k);
      pack(k, result.page, "file");
      put(k + "Status", routeLabel(result));
    }
    previews();
  });
  if (destination) {
    destination.focus();
    destination.setSelectionRange(0, 0);
    previews(0);
  }
}
function openFile(k, area = null) {
  pendingInsert = area;
  attaching = k;
  el("upload").value = "";
  el("upload").click();
}
for (const k of ["q", "s"]) {
  const a = el(k);
  a.placeholder = t(
    k === "q" ? "输入问题…" : "输入需要阅读的原文…",
    k === "q" ? "Type a question…" : "Write or paste a passage…",
  );
  editBox(k, a);
  el(k + "Insert").onclick = () => openFile(k, activeBox[k] || a);
  el(k + "Attach").onclick = () => {
    if (a.hidden) {
      invalidate();
      restoreBoxes(k);
      pack(k, null);
      a.value = "";
      a.focus();
      previews();
      return;
    }
    openFile(k);
  };
}
el("upload").onchange = () => {
  const area = pendingInsert;
  pendingInsert = null;
  return upload(attaching, Array.from(el("upload").files), area);
};
el("upload").oncancel = () => {
  pendingInsert = null;
};

const physical = (e) => (e === "stamp" ? 1 : typeof e === "number" ? e : 0);
const blank = () => ({ png: [], events: [] });
const packet = () => ({ png: [...response.page.cells], events: [...response.events] });
function coordinates(i) {
  let j = 0;
  for (const [event, x] of response.events.entries()) {
    const n = physical(x);
    if (j + n > i) return { event, start: j, n, stamp: x === "stamp" };
    j += n;
  }
  throw Error("Invalid action coordinate");
}
function prefix() {
  const at = coordinates(index),
    x = packet();
  x.events.length = at.event + 1;
  x.png.length = index + 1;
  if (!at.stamp) x.events[at.event] = index - at.start + 1;
  return x;
}
function lockButton() {
  const free = 256 - prefix().events.length,
    needed = Number(el("steps").value);
  const ok = free >= needed && index + 1 < 768;
  el("resume").disabled = !ok;
  put(
    "resumeInfo",
    ok
      ? t(
          "保留前 " + (index + 1) + " 格，其后重新生成。",
          "Keep the first " + (index + 1) + " cells and regenerate the rest.",
        )
      : t("请减少新动作上限或选择较早的一格。", "Reduce the action limit or select an earlier mark."),
  );
}
el("steps").onchange = () => {
  if (response?.page.cells.length) lockButton();
};
async function generate(n, prior) {
  await preview("q", n);
  if (usingSource()) await preview("s", n);
  if (!page.q || (usingSource() && !page.s))
    throw Error(t("请先提供输入。", "Provide the missing input."));
  const mode = el("source").value;
  const result = await command("written", "write", {
    question: page.q.frames,
    passage: usingSource() ? page.s.frames : null,
    prefix: prior,
    illustrated: mode === "article" || mode === "fit" || mode === "room",
    library: ["fit", "room"].includes(mode) ? mode : "off",
    limit: Number(el("steps").value),
  });
  if (
    n !== version ||
    result.asked !== page.q.surface ||
    (usingSource() && result.source !== page.s.surface)
  )
    throw Error(t("原始输入已变更。", "The input changed."));
  response = result;
  pristine = structuredClone(result);
  const size = response.page.cells.length;
  index = prior.png.length < size ? prior.png.length : Math.max(0, size - 1);
  resetWords();
  show("empty", false);
  show("out", true);
  const stop = {
    eos: t("自然结束", "Natural end"),
    limit: t("达到动作上限", "Action limit"),
    width: t("达到宽度上限", "Width limit"),
  };
  const caption = stop[result.end] || result.end;
  state(caption + " · " + (1000 * result.seconds).toFixed(0) + " ms");
  put("lab", t("本地研究模型", "Local research model") + " · " + result.weights.slice(0, 10));
  show("visit", !!result.visit);
  if (result.visit) {
    const v = result.visit;
    const note = {
      absent: t("找不到条目", "Entry missing"),
      no_request: t("未请求查书", "No lookup requested"),
      unreadable: t("无法读出查询词", "Unreadable request"),
      too_long: t("书页太长", "Article too long"),
      found: t("找到条目", "Article found"),
    };
    put(
      "visit",
      [note[v.status] || v.status, ...(v.fields || []), v.record?.slice(0, 10)]
        .filter(Boolean)
        .join(" · "),
    );
  }
  if (!size) message(t("本次没有输出字形。", "No visible marks were produced."));
  else if (response.events.some((x) => ["lookup", "field"].includes(x)))
    message(
      t(
        "输出含有查询动作，不能当作完整的文字答案。",
        "The reply contains a lookup action. It is incomplete as prose.",
      ),
    );
  draw();
  if (innerWidth < 760) el("out").scrollIntoView({ block: "start" });
}
el("write").onclick = () => use(t("正在书写…", "Writing…"), (n) => generate(n, blank()));
el("resume").onclick = () => use(t("正在续写…", "Continuing…"), (n) => generate(n, prefix()));

const zoom = el("zoom"),
  ctx = zoom.getContext("2d");
const unit = document.createElement("canvas"),
  pen = unit.getContext("2d");
let editing = false,
  penDown = false;
function tool(value) {
  nib = value;
  zoom.classList.toggle("active", nib !== null);
  for (const id of ["nib", "rub"]) el(id).setAttribute("aria-pressed", String(value === id));
}
function enlarge(img) {
  ctx.clearRect(0, 0, 160, 160);
  const scale = Math.min(160 / img.width, 160 / img.height);
  const w = Math.round(scale * img.width),
    h = Math.round(scale * img.height);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, Math.floor((160 - w) / 2), Math.floor((160 - h) / 2), w, h);
}
async function inspect(i, scroll = false) {
  const ticket = ++inspecting;
  tool(null);
  index = i;
  penDown = false;
  const n = response.page.cells.length;
  const at = coordinates(index);
  const mine = at.event < response.prior;
  const key = at.stamp ? t("新画的笔迹", "Drawn mark") : t("原图", "Original picture");
  put("kind", editing ? t("已修改的字形", "Edited strip") : mine ? t("保留的前缀", "Kept prefix") : key);
  put("index", index + 1 + " / " + n);
  el("back").disabled = !index;
  el("next").disabled = index === n - 1;
  const all = [...el("reply").children];
  all.forEach((b, j) => b.classList.toggle("on", i === j));
  if (scroll) all[i].scrollIntoView({ block: "nearest", inline: "nearest" });
  el("nib").disabled = el("rub").disabled = true;
  el("undo").disabled = !editing;
  lockButton();
  const img = pic(response.page.cells[i]);
  await img.decode();
  if (ticket !== inspecting) return;
  const note = at.stamp
    ? t(
        "在放大图上添笔或擦除，也可以换成任意图片。",
        "Draw or erase on the enlarged mark, or substitute an image.",
      )
    : t(
        "这里保留原始像素，可替换为另一幅图。",
        "These pixels retain their full resolution. You can replace the picture.",
      );
  const origin = pristine.trace[at.event - response.prior];
  const location =
    !editing && !mine && Number.isInteger(origin?.begin)
      ? t(" · 原页位置 ", " · Input ") + (origin.begin + index - at.start + 1)
      : "";
  const probability = transcript?.probabilities[i];
  put(
    "geometry",
    img.width +
      " × " +
      img.height +
      " px" +
      location +
      (typeof probability === "number" ? " · " + (probability * 100).toFixed(1) + "%" : ""),
  );
  put("hint", note);
  if (at.stamp) {
    unit.width = 16;
    unit.height = 16;
    pen.drawImage(img, 0, 0);
    el("nib").disabled = el("rub").disabled = false;
  }
  enlarge(img);
}
function markEntry(j, x) {
  const at = coordinates(j);
  const b = document.createElement("button"),
    img = pic(x);
  b.className = at.event < response.prior ? "given" : at.stamp ? "draw" : "lift";
  img.onload = () => {
    if (!at.stamp && (img.width !== 32 || img.height !== 32)) b.classList.add("original");
  };
  b.title = t("第 " + (j + 1) + " 格", "Cell " + (j + 1));
  b.setAttribute("aria-label", b.title);
  b.append(img);
  b.onclick = () => inspect(j);
  return b;
}
function draw(modified = false) {
  editing = modified;
  const cells = response.page.cells;
  const n = cells.length;
  el("reply").replaceChildren(...cells.map((x, i) => markEntry(i, x)));
  const prior = response.events.slice(0, response.prior).reduce((a, x) => a + physical(x), 0);
  put("count", cellsLabel(n));
  put(
    "events",
    editing
      ? t(
          "笔迹已改动。以下记录保留修改前的模型决策。",
          "Ink edited. The log preserves the original model decisions.",
        )
      : [
          t("保留 ", "Kept ") + prior,
          t("新动作 ", "New actions ") + response.trace.length,
          t("新字形 ", "New marks ") + (n - prior),
        ].join(" · "),
  );
  const names = [
    t("绘制", "Draw"),
    t("选取", "Lift"),
    t("结束", "End"),
    t("查询", "Lookup"),
    t("分隔", "Field"),
  ];
  put(
    "log",
    response.trace
      .map((v, j) => {
        const where = Number.isInteger(v.begin) ? "  [" + (v.begin + 1) + ", " + (v.end + 1) + "]" : "";
        return (
          String(j + 1).padStart(3) +
          "   " +
          names[v.verb] +
          where +
          "   " +
          v.width +
          t(" 格    ", " cells    ") +
          (100 * Math.exp(v.logp)).toFixed(1) +
          "%"
        );
      })
      .join("\n"),
  );
  for (const id of ["editor", "reply", "read", "min", "frame", "html", "map", "eqg", "seeMark"])
    show(id, n > 0);
  if (n) inspect(index);
}
function shift(n) {
  if (working || !response) return;
  const i = index + n;
  if (i >= 0 && i < response.page.cells.length) inspect(i, true);
}
el("back").onclick = () => shift(-1);
el("next").onclick = () => shift(1);
zoom.onkeydown = (e) => {
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault();
    shift(e.key === "ArrowLeft" ? -1 : 1);
  }
};
el("undo").onclick = () => {
  response = structuredClone(pristine);
  resetWords();
  draw();
  message();
};
for (const id of ["nib", "rub"]) el(id).onclick = () => tool(nib === id ? null : id);
function dab(ev) {
  const rect = zoom.getBoundingClientRect();
  const pos = (x, a, w) => Math.max(0, Math.min(15, Math.floor(((x - a) * 16) / w)));
  const x = pos(ev.clientX, rect.x, rect.width),
    y = pos(ev.clientY, rect.y, rect.height);
  pen.fillStyle = nib === "nib" ? "#111111" : "white";
  pen.fillRect(x, y, 1, 1);
  enlarge(unit);
  resetWords();
}
zoom.onpointerdown = (e) => {
  if (!nib || !coordinates(index).stamp || working) return;
  e.preventDefault();
  penDown = true;
  zoom.setPointerCapture(e.pointerId);
  dab(e);
};
zoom.onpointermove = (e) => {
  if (penDown) dab(e);
};
function finished() {
  if (!penDown) return;
  penDown = false;
  const last = nib;
  response.page.cells[index] = unit.toDataURL("image/png").split(",")[1];
  draw(true);
  tool(last);
}
zoom.onpointerup = zoom.onpointercancel = finished;
el("change").onclick = () => {
  el("replace").value = "";
  el("replace").click();
};
el("replace").onchange = () =>
  use(t("正在替换", "Replacing"), async () => {
    const f = el("replace").files[0];
    if (!f) return;
    const r = await command("canvas", "source", { kind: "drawing", file: await b64(f) });
    const at = coordinates(index);
    response.page.cells[index] = r.page.cells[0];
    if (at.stamp) response.events[at.event] = 1;
    resetWords();
    draw(true);
    state(t("已替换", "Replaced"));
  });
el("min").onchange = resetWords;
el("read").onclick = () =>
  use(t("正在读图", "Decoding"), async () => {
    const minimum = Number(el("min").value),
      result = await command("written", "read", { answer: packet(), minimum });
    if (!editing && result.surface !== response.page.surface) throw Error("Readout mismatch");
    if (result.names.length !== response.page.cells.length) throw Error("Width mismatch");
    transcript = result;
    const words = el("words");
    words.replaceChildren();
    let retained = 0;
    for (const [j, v] of result.names.entries()) {
      const p = result.probabilities[j];
      if (v !== null && (p === null || p >= minimum)) words.append(document.createTextNode(v));
      else {
        const img = pic(response.page.cells[j]);
        img.title = t("保留的原图", "Preserved image");
        words.append(img);
        retained++;
      }
    }
    put(
      "unread",
      t(
        retained + " 格保留原图。读法为模型建议，请核对原迹。",
        retained + " cells kept as images. Check suggested readings against the ink.",
      ),
    );
    show("transcript", true);
    state(t("已读出", "Decoded"));
    inspect(index);
  });
function save(name, b, kind = "binary") {
  const bytes = kind === "binary" ? Uint8Array.from(atob(b), (x) => x.charCodeAt(0)) : b;
  const file = new Blob([bytes], { type: "application/octet-stream" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(file);
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 20000);
}
for (const format of ["html", "eqg"])
  el(format).onclick = () =>
    use(t("正在校验文件", "Verifying export"), async () => {
      const result = await command("written", "export", { answer: packet(), format });
      if (!editing && result.surface !== response.page.surface) throw Error("Changed export");
      save("ink." + format, result[format]);
      state(t("已导出", "Exported"));
    });
el("frame").onclick = () => save("mark-" + (index + 1) + ".png", response.page.cells[index]);
el("coded").onclick = () => save("reading.eqg", transcript.projection.eqg);
el("map").onclick = () =>
  save(
    "boundaries.json",
    JSON.stringify({ format: "ink-events/1", events: response.events }) + "\n",
    "text",
  );
preset(Object.hasOwn(samples, params.get("example")) ? params.get("example") : "qa");

// A picture can be inspected or moved without invoking any recognizer.
const lightbox = el("lightbox");
let picture,
  detailSeq = 0;
function actionLabel(id, zh, english) {
  el(id).title = t(zh, english);
  el(id).setAttribute("aria-label", t(zh, english));
}
actionLabel("backMark", "上一格", "Previous cell");
actionLabel("nextMark", "下一格", "Next cell");
actionLabel("doneMark", "关闭", "Close");
function activateMark(node, k, j) {
  node.title = t("查看第 " + (j + 1) + " 格", "Inspect cell " + (j + 1));
  node.setAttribute("aria-label", node.title);
  node.setAttribute("role", "button");
  node.tabIndex = j === 0 ? 0 : -1;
  node.onclick = () => openMark(k, j);
  node.onkeydown = (ev) => {
    if (["Enter", " "].includes(ev.key)) {
      ev.preventDefault();
      node.click();
      return;
    }
    const step = { ArrowLeft: -1, ArrowRight: 1 }[ev.key];
    if (!step) return;
    ev.preventDefault();
    const row = node.parentElement.children;
    const next = row[j + step];
    if (next) {
      node.tabIndex = -1;
      next.tabIndex = 0;
      next.focus();
    }
  };
}
const nowInk = () => picture?.items[picture.slot];
const getMark = (png, view) => command("written", "mark", { png, view });
function visualSize(container, img) {
  const v = pic(img);
  v.onload = () => {
    if (v.naturalHeight <= 36 && v.naturalWidth <= 36) v.classList.add("pixel");
  };
  el(container).replaceChildren(v);
}
function announceMark(v) {
  put("markError", v);
  show("markError", !!v);
}
function whichMark(n) {
  const selected = picture.items[n];
  if (!selected) return;
  picture.slot = n;
  el("nearMark").setAttribute("aria-pressed", String(!!n));
  el("originalMark").setAttribute("aria-pressed", String(!n));
  put("nowMark", n ? t("例字", "Example") : t("原图", "Original"));
  put("nowHash", selected.digest.slice(0, 10));
  show("sendMark", true);
  show("addMark", !el("q").hidden && runs.q.length < 16);
  show(
    "attachMark",
    !!response?.page.cells.length && (picture.k !== "reply" || index !== picture.j || !!n),
  );
}
function markSize(item) {
  return item.width + " × " + item.height + " px";
}
function beginMark() {
  if (!picture || picture.busy) return false;
  picture.busy = true;
  announceMark("");
  lightbox.setAttribute("aria-busy", "true");
  for (const id of ["matchMark", "guessMark", "addMark", "attachMark", "saveCarrier"])
    el(id).disabled = true;
  return true;
}
function finishMark(n) {
  if (!picture || n !== detailSeq) return;
  picture.busy = false;
  lightbox.removeAttribute("aria-busy");
  for (const id of ["matchMark", "guessMark", "addMark", "attachMark", "saveCarrier"])
    el(id).disabled = false;
}
async function openMark(k, j) {
  const cells = k === "reply" ? response?.page.cells : page[k]?.cells;
  if (working || !cells?.[j]) return;
  const n = ++detailSeq;
  picture = { k, j, slot: 0, items: [], png: cells[j], version };
  for (const id of ["nearMark", "probes", "sendMark", "drawingNote", "letterNote", "scoredLabels"])
    show(id, false);
  el("originalMark").setAttribute("aria-pressed", "true");
  for (const id of ["matchMark", "guessMark"]) show(id, true);
  put(
    "location",
    { q: t("问题", "Question"), s: t("材料", "Source"), reply: t("回答", "Reply") }[k] +
      "  ·  " +
      (j + 1) +
      " / " +
      cells.length,
  );
  el("backMark").disabled = j === 0;
  el("nextMark").disabled = j + 1 === cells.length;
  put("rawSize", "…");
  visualSize("sourceDrawing", cells[j]);
  el("nearDrawing").replaceChildren();
  el("scoredLabels").replaceChildren();
  if (!lightbox.open) lightbox.showModal();
  lightbox.scrollTop = 0;
  beginMark();
  try {
    const v = await getMark(cells[j], "detail");
    if (n !== detailSeq) return;
    picture.items.push(v);
    put("rawSize", markSize(v));
    show("probes", v.compare && Math.min(v.width, v.height) > 1);
    whichMark(0);
  } catch (e) {
    if (n === detailSeq) announceMark(e.message);
  } finally {
    finishMark(n);
  }
}
function confidence(r) {
  const score = (r.confidence * 100).toFixed(1) + "%";
  if (r.cutoff === null)
    return t(
      "匹配分 " + score + "，验证集上没有合格阈值。",
      "Score " + score + ". No threshold qualified. ",
    );
  const limit = (r.cutoff * 100).toFixed(1) + "%";
  return t(
    "匹配分 " + score + "，" + (r.accepted ? "达到" : "未达到") + "阈值 " + limit + "。",
    "Score " + score + (r.accepted ? " reaches " : " falls below ") + limit + ". ",
  );
}
async function compareMark(view) {
  if (!beginMark()) return;
  const n = detailSeq,
    ask = view === "picture";
  const button = ask ? "matchMark" : "guessMark";
  const label = el(button).textContent;
  put(button, t("正在比较…", "Comparing…"));
  try {
    const r = await getMark(picture.png, view);
    if (n !== detailSeq) return;
    if (r.source !== picture.items[0].digest) throw Error(t("原图已变动。", "The input has changed."));
    if (ask) {
      if (r.nearest) {
        picture.items[1] = r.nearest;
        show("nearMark", true);
        put("nearSize", markSize(r.nearest));
        visualSize("nearDrawing", r.nearest.page.cells[0]);
        put(
          "drawingNote",
          t("HUST-OBC 例字。", "HUST-OBC example. ") +
            confidence(r) +
            t("只比较字形，原图未改。", "Original preserved."),
        );
      } else put("drawingNote", t("未检测到可比较的笔画。", "No comparable strokes."));
      show("drawingNote", true);
    } else {
      for (const name of r.proposals) {
        const mark = document.createElement("span");
        mark.textContent = name;
        el("scoredLabels").append(mark);
      }
      show("scoredLabels", !!r.proposals.length);
      put(
        "letterNote",
        r.proposals.length
          ? t("原图的候选字，按分数排列。", "Readings for the original. ") +
              confidence(r) +
              t("请核对字源。", "Check the source.")
          : t("没有可辨认的笔画。", "No strokes to read."),
      );
      show("letterNote", true);
    }
    show(button, false);
    show("probes", !(el("matchMark").hidden && el("guessMark").hidden));
  } catch (e) {
    if (n === detailSeq) announceMark(e.message);
  } finally {
    put(button, label);
    finishMark(n);
  }
}
el("doneMark").onclick = () => lightbox.close();
lightbox.addEventListener("close", () => {
  if (!lightbox.open) {
    detailSeq++;
    picture = null;
  }
});
for (const [btn, step] of [
  ["backMark", -1],
  ["nextMark", 1],
]) {
  el(btn).onclick = () => {
    if (picture && !picture.busy) openMark(picture.k, picture.j + step);
  };
}
window.addEventListener("keydown", (ev) => {
  if (!lightbox.open || ev.isComposing || ev.altKey || ev.ctrlKey || ev.metaKey) return;
  if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
    ev.preventDefault();
    el(ev.key === "ArrowLeft" ? "backMark" : "nextMark").click();
  }
});
el("seeMark").onclick = () => openMark("reply", index);
el("originalMark").onclick = () => whichMark(0);
el("nearMark").onclick = () => whichMark(1);
el("matchMark").onclick = () => compareMark("picture");
el("guessMark").onclick = () => compareMark("reading");
el("saveInk").onclick = () => save("mark.png", nowInk().page.cells[0]);
el("saveSheet").onclick = () => save("mark.html", nowInk().sheet);
el("saveCarrier").onclick = async () => {
  if (!beginMark()) return;
  const n = detailSeq,
    v = nowInk();
  try {
    const record = await getMark(v.page.cells[0], "code");
    if (n !== detailSeq) return;
    if (record.surface !== v.page.surface) throw Error(t("字形不一致。", "The picture changed."));
    save("mark.eqg", record.eqg);
  } catch (e) {
    if (n === detailSeq) announceMark(e.message);
  } finally {
    finishMark(n);
  }
};
el("addMark").onclick = async () => {
  if (!beginMark()) return;
  const n = detailSeq,
    k = "q",
    v = nowInk(),
    last = runs.q.at(-1)?.tail || el(k);
  try {
    const fields = fieldsFor(k);
    fields.push(v.page.frames, "");
    const r = await command("written", "weave", { kind: shapeMode(), fields });
    if (n !== detailSeq || picture.version !== version) return;
    if (r.page.cells.at(-1) !== v.page.cells[0])
      throw Error(t("图像传入失败。", "Image transfer failed."));
    last.setSelectionRange(last.value.length, last.value.length);
    const next = addRun(k, last, { page: v.page });
    lightbox.close();
    invalidate();
    pack(k, r.page, "type");
    next.focus();
  } catch (e) {
    if (n === detailSeq) announceMark(e.message);
  } finally {
    finishMark(n);
  }
};
el("attachMark").onclick = () => {
  if (!response || !picture || picture.busy || picture.version !== version) return;
  const v = nowInk();
  const at = coordinates(index);
  response.page.cells[index] = v.page.cells[0];
  if (at.stamp) response.events[at.event] = 1;
  lightbox.close();
  resetWords();
  draw(true);
  state(t("已替换", "Replaced"));
};
