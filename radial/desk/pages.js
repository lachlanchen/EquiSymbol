"use strict";
// The server holds no per-browser page or answer. Every request carries its own surface.
const $ = (id) => document.getElementById(id);
const text = (id, s) => {
  $(id).textContent = s;
};
const show = (id, v) => {
  $(id).hidden = !v;
};
const fmt = (n) => String(n + 1).padStart(3, "0");
const pc = (n) => (100 * n).toFixed(1) + "%";
const png = (s) => "data:image/png;base64," + s;
let english = localStorage.getItem("eq-language") === "en";
const t = (a, b) => (english ? b : a);
const forms = [
  ["把书里@前一个字抄给我。", "把书里和@相同的字抄给我。", "把书里@后一个字抄给我。"],
  [
    "On this page, copy the sign just before @.",
    "On this page, copy the sign that matches @.",
    "On this page, copy the sign just after @.",
  ],
];
let model = null,
  busy = false,
  view = null,
  image = null,
  example = false,
  cue = null,
  hover = -1,
  answer = null,
  matches = null,
  originalQuestion = null;
const box = $("paper"),
  strip = $("strip");
const words = [...document.querySelectorAll("[data-en]")].map((e) => [e, e.textContent]);
const pick = (i) => {
  $("question").value = forms[+english][i];
  active();
};
const active = () =>
  document.querySelectorAll("[data-form]").forEach((e) => {
    e.setAttribute("aria-pressed", String($("question").value === forms[+english][+e.dataset.form]));
  });
function localize() {
  document.documentElement.lang = english ? "en" : "zh-Hans";
  document.title = "EquiSymbol · " + t("古籍读图", "Page reader");
  for (const [e, zh] of words) e.textContent = english ? e.dataset.en : zh;
  $("typed").placeholder = t("输入一字", "Type a sign");
  text("locale", t("English", "中文"));
  if (model) text("engine", t("本机模型", "Local model") + " · " + model.desk.basis.toUpperCase());
}
function change(ids, disabled) {
  for (const id of ids) $(id).disabled = disabled;
}
function setBusy(on) {
  busy = on;
  document.body.classList.toggle("busy", on);
  change(["open", "useSign", "example", "typed", "locale", "question"], on || !model);
  change(["find"], on || !view || !cue);
  change(["fromLeaf"], on || !model || !view);
  change(["boxes"], on || !image || !view?.boxes?.length);
  change(["getPage"], on || !view);
  change(["nom-show", "nom-export"], on || !view?.readings);
  $("nom-weak").disabled = on || !view?.readings || !$("nom-show").checked;
  $("reuse").disabled = on || !view?.memory;
  change(["run"], on || !view || !cue);
  change(["override"], on || !answer);
  change(["undo"], on || !answer?.trace?.edited);
  change(["trace", "qwire", "bias", "slot"], on || !answer);
  $("question").readOnly = !!originalQuestion;
  for (const b of document.querySelectorAll("[data-form]")) b.disabled = on || !model;
}
function error(x) {
  text("error", x);
  show("error", !!x);
}
async function action(status, fn) {
  if (busy) return;
  error("");
  setBusy(true);
  text("elapsed", status);
  try {
    await fn();
  } catch (e) {
    error(e.message);
    text("elapsed", "");
  } finally {
    setBusy(false);
  }
}
function readFile(file) {
  if (!file || !file.size || file.size > 14 * 1024 * 1024)
    throw Error(t("请选择不超过 14 MB 的文件。", "Choose a file up to 14 MB."));
  return new Promise((res, rej) => {
    const reader = new FileReader();
    reader.onerror = () => rej(Error(t("文件读取失败", "File read failed")));
    reader.onload = () => res(reader.result.split(",")[1]);
    reader.readAsDataURL(file);
  });
}
function save(name, blob) {
  const node = document.createElement("a");
  node.href = URL.createObjectURL(blob);
  node.download = name;
  node.click();
  setTimeout(() => URL.revokeObjectURL(node.href), 5000);
}
function download(name, bytes, type) {
  if (bytes)
    save(
      name,
      new Blob([Uint8Array.from(atob(bytes), (c) => c.charCodeAt(0))], {
        type: type || "application/octet-stream",
      }),
    );
}
async function rpc(payload) {
  const response = await fetch("/api/glyph", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...payload, bundle: model.bundle }),
  });
  const obj = await response.json();
  if (!response.ok || obj.error) throw Error(obj.error || response.statusText);
  return obj;
}
function photo(id, url, alt) {
  const el = $(id);
  el.replaceChildren();
  if (!url) {
    el.textContent = "·";
    return;
  }
  const p = new Image();
  p.src = url;
  p.alt = alt;
  el.append(p);
}
function crop(j) {
  if (view?.items[j]?.src) return png(view.items[j].src);
  if (image && view?.boxes[j]) {
    const [x, y, r, b] = view.boxes[j].rect,
      c = document.createElement("canvas");
    c.width = r - x;
    c.height = b - y;
    c.getContext("2d").drawImage(image, x, y, r - x, b - y, 0, 0, r - x, b - y);
    return c.toDataURL();
  }
  return null;
}
function paint() {
  if (!image || !view) return;
  const ctx = box.getContext("2d");
  ctx.drawImage(image, 0, 0);
  function rect(i, color, width, fill) {
    if (!view.boxes[i]) return;
    const [x, y, r, b] = view.boxes[i].rect;
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fillRect(x, y, r - x, b - y);
    }
    ctx.strokeRect(x, y, r - x, b - y);
  }
  const w = Math.max(3, box.width / 270);
  if ($("boxes").getAttribute("aria-pressed") === "true")
    for (let i = 0; i < view.boxes.length; i++) rect(i, "#164b449f", Math.max(1, w * 0.34));
  if (cue?.at != null) rect(cue.at, "#f7edd4", w * 2);
  if (answer) {
    const i = answer.match.strongest;
    rect(i, "#fffdf5", w * 2.3);
    rect(i, "#126248", w, "#0285671a");
    for (let j of answer.positions.flat()) {
      rect(j, "#fffdf5", w * 2.1);
      rect(j, "#bb4318", w, "#e3691819");
    }
  }
  if (matches)
    for (const j of matches.positions) {
      rect(j, "#fffdf5", w * 2.1);
      rect(j, "#bb4318", w, "#e3691819");
    }
  if (hover >= 0) rect(hover, "#fff9df", w, "#fff9df35");
  show("tip", hover >= 0);
  if (hover >= 0) text("tip", "#" + fmt(hover));
}
function highlight() {
  let focus;
  for (let j = 0; j < strip.children.length; j++) {
    const btn = strip.children[j];
    btn.classList.toggle("matched", answer?.match.strongest === j);
    btn.classList.toggle(
      "written",
      !!answer?.positions.flat().includes(j) || !!matches?.positions.includes(j),
    );
    btn.classList.toggle("selected", cue?.at === j);
    if (
      answer?.positions[0]?.[0] === j ||
      matches?.positions[0] === j ||
      (!matches && !answer && cue?.at === j)
    )
      focus = btn;
  }
  if (focus) strip.scrollLeft = focus.offsetLeft - strip.offsetLeft - strip.clientWidth / 2;
  paint();
}
function names() {
  const record = view?.readings;
  show("readings-panel", !!record);
  if (!record) return;
  const reading = $("nom-show").checked;
  const include = $("nom-weak").checked;
  $("nom-weak").disabled = busy || !reading;
  const n = record.mask.filter(Boolean).length;
  const count = record.mask.length;
  text(
    "nom-summary",
    t(
      "字库有 " +
        record.alphabet.toLocaleString("zh-CN") +
        " 个字。" +
        count +
        " 张裁图中有 " +
        n +
        " 张达到注字门槛。候选可能有误，提问用原图。",
      n +
        " of " +
        count +
        " crops met the threshold among " +
        record.alphabet.toLocaleString("en-US") +
        " possible characters. Readings can be wrong. Questions use the original images.",
    ),
  );
  for (let j = 0; j < strip.children.length; j++) {
    const tag = strip.children[j].querySelector(".possible");
    tag.hidden = !reading;
    const accept = record.mask[j];
    const c = record.candidates[j];
    tag.textContent = reading && (accept || include) ? c : "–";
    tag.classList.toggle("weaker", !accept);
    tag.title =
      reading && (accept || include)
        ? "U+" + c.codePointAt(0).toString(16).toUpperCase()
        : t("保留原图", "Keep the drawing");
  }
}
function series() {
  strip.replaceChildren();
  for (let j = 0; j < view.items.length; j++) {
    const b = document.createElement("button"),
      url = crop(j);
    if (url) {
      const pic = new Image();
      pic.src = url;
      pic.alt = "";
      b.append(pic);
    }
    b.append(document.createTextNode(fmt(j)));
    if (view.readings) {
      const tag = document.createElement("span");
      tag.className = "possible";
      b.append(tag);
    }
    b.onclick = () => usePosition(j);
    b.onmouseenter = () => {
      hover = j;
      paint();
    };
    b.onmouseleave = () => {
      hover = -1;
      paint();
    };
    b.onfocus = b.onmouseenter;
    b.onblur = b.onmouseleave;
    strip.append(b);
  }
  names();
  strip.scrollLeft = 0;
}
function locate(e) {
  if (!view) return -1;
  const r = box.getBoundingClientRect(),
    x = ((e.clientX - r.left) * box.width) / r.width,
    y = ((e.clientY - r.top) * box.height) / r.height;
  let score = Infinity,
    ans = -1;
  view.boxes.forEach(({ rect: [a, b, c, d] }, i) => {
    if (x < a || x >= c || y < b || y >= d) return;
    const s = (a + c - 2 * x) ** 2 + (b + d - 2 * y) ** 2;
    if (s < score) {
      score = s;
      ans = i;
    }
  });
  return ans;
}
function reset() {
  answer = null;
  matches = null;
  show("occurrences", false);
  $("spots").replaceChildren();
  show("returned", false);
  show("pending", true);
  text("elapsed", "");
  text(
    "metrics",
    t("先用字形提问，再查看模型的输出分布。", "Ask with a sign to see the output distribution."),
  );
  $("bars").getContext("2d").clearRect(0, 0, 720, 92);
  highlight();
  setBusy(busy);
}
function changeCue(c, url, label) {
  cue = c;
  if (originalQuestion) {
    originalQuestion = null;
    $("question").readOnly = false;
    pick(0);
  }
  text("choiceType", label);
  photo("key", url, label);
  if (!c?.type) $("typed").value = "";
  reset();
}
function usePosition(i) {
  if (busy || i < 0 || !view) return;
  changeCue({ at: i }, crop(i), t("本页", "On page") + " · " + fmt(i));
}
async function openPage(file, demo) {
  const tagged = !demo && /\.eqg$/i.test(file.name);
  let b = null,
    img = null;
  if (demo) b = await (await fetch("/leaf/first")).blob();
  else b = file;
  const raw = await readFile(b);
  if (!tagged) {
    img = new Image();
    const url = URL.createObjectURL(b);
    try {
      img.src = url;
      await img.decode();
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  const reply = await rpc({ op: "layout", prepare: true, ...(tagged ? { page: raw } : { image: raw }) });
  if (img && (img.naturalWidth !== reply.size[0] || img.naturalHeight !== reply.size[1]))
    throw Error(t("图像方向不一致", "Image orientation mismatch"));
  image = img;
  example = demo;
  if (
    reply.readings &&
    (reply.readings.source !== reply.page.fingerprint || reply.readings.mask.length !== reply.page.cells)
  )
    throw Error(t("字形流不同", "Different page stream"));
  view = {
    ...reply.page,
    boxes: reply.boxes,
    time: reply.seconds,
    memory: reply.memory,
    readings: reply.readings,
  };
  $("nom-show").checked = !!view.readings?.allow_selective;
  $("nom-weak").checked = false;
  show("memory-panel", !!view.memory);
  show("empty", false);
  show("paper", !!img);
  if (img) {
    box.width = img.naturalWidth;
    box.height = img.naturalHeight;
  } else if (view.preview) {
    image = new Image();
    image.src = png(view.preview);
    await image.decode();
    box.width = image.naturalWidth;
    box.height = image.naturalHeight;
    show("paper", true);
  }
  show("source", demo);
  text("sheetname", demo ? "Hán-Nôm · 01" : file.name);
  hover = -1;
  series();
  stats();
  $("slot").max = view.cells;
  if (demo) {
    const blob = await (await fetch("/leaf/detail")).blob();
    const ref = await readFile(blob);
    changeCue({ image: ref }, png(ref), t("跨页样字", "Different page"));
    pick(0);
  } else changeCue(null, null, t("请选字", "Choose a sign"));
}
function stats() {
  if (!view) return;
  text(
    "total",
    view.cells +
      t(" 字位", " positions") +
      (view.boxes.length
        ? " · " + new Set(view.boxes.map((x) => x.column)).size + t(" 列", " columns")
        : "") +
      " · " +
      view.time.toFixed(2) +
      " s",
  );
}
async function importCue(file) {
  let value = await readFile(file);
  if (/\.eqv$/i.test(file.name)) {
    changeCue({ eqv: value }, null, ".eqv");
  } else if (/\.eqg$/i.test(file.name)) {
    const packet = await rpc({ op: "peek-leaf", input: value });
    if (packet.cells === 1) {
      changeCue({ glyph: value }, png(packet.items[0].src), ".eqg");
    } else {
      changeCue(
        { question: value },
        png(packet.items.find((x) => !x.text).src),
        t("完整提问", "Saved query") + " · .eqg",
      );
      originalQuestion = value;
      $("question").value = packet.text.replace("￼", "@");
      active();
    }
  } else {
    changeCue({ image: value }, "data:" + file.type + ";base64," + value, t("图片输入", "Image"));
  }
}
function drawField(s) {
  const c = $("bars").getContext("2d"),
    d = s.conditional;
  c.clearRect(0, 0, 720, 92);
  const max = matches ? 1 : Math.max(...d);
  d.forEach((v, i) => {
    c.fillStyle = (matches?.positions || answer?.positions.flat() || []).includes(i)
      ? "#b94520"
      : "#21604d";
    c.fillRect((i * 720) / d.length, 88, Math.max(1, 720 / d.length - 1), -Math.max(2, (v * 85) / max));
  });
}
function reveal() {
  const a = answer;
  if (!a) return;
  const idx = a.match.strongest,
    spots = a.positions.flat(),
    n = a.output.cells;
  const word = t("返回", "Output");
  show("pending", false);
  show("returned", true);
  text(
    "elapsed",
    (a.trace.edited ? t("手动干预", "Edited") : t("模型原答", "Unedited")) +
      " · " +
      a.model_seconds.toFixed(2) +
      " s",
  );
  photo("needle", png(a.cue.items[0].src), t("输入", "Prompt"));
  if (cue.type || cue.eqv) photo("key", png(a.cue.items[0].src), "");
  photo("found", idx == null ? null : crop(idx), t("相似字", "Match"));
  photo("actual", a.originals.length ? png(a.originals[0]) : null, word);
  text("match", idx == null ? t("未匹配", "No match") : t("匹配", "Match") + " · " + fmt(idx));
  text("written", spots.length ? word + " · " + spots.map(fmt).join(" / ") : t("页外", "Off page"));
  text(
    "stop",
    (a.trace.edited ? "Δ · " : "") +
      n +
      " " +
      (n === 1 ? "glyph" : "glyphs") +
      " · " +
      a.trace.output.stop.toUpperCase(),
  );
  show("long", n > 1 || !a.originals.length);
  photo("long", a.output.preview ? png(a.output.preview) : null, word);
  show("picture", a.originals.length === 1);
  show("field", !!a.output.features?.wires?.["0"] && n === 1);
  const s = a.trace.steps[0],
    confidence = Math.exp(s.logp);
  let warnings = [];
  if (a.trace.edited) warnings.push(t("已手动改动第一步输出概率。", "The first output field was edited."));
  if (!spots.length || n !== 1 || a.trace.output.stop !== "eos")
    warnings.push(
      t("未得到单个页内字形并正常结束。", "The reply is not one page crop followed by a stop."),
    );
  if (idx == null || confidence < 0.5)
    warnings.push(t("该结果存在不确定性，请核对原页。", "Uncertain match. Check the source."));
  text("warning", warnings.join(" "));
  text(
    "metrics",
    (a.reused
      ? t("已复用本页特征。", "Page features reused. ")
      : t("已重新读取全页。", "Page re-encoded. ")) +
      t("第一步选中概率 ", "First action ") +
      pc(confidence) +
      t("，视觉匹配权重 ", " · Match weight ") +
      pc(a.match.probability) +
      t(
        "。下图为各字位的条件概率，包括最后的提问字形。",
        ". Conditional weights across positions, ending with the query.",
      ),
  );
  if (!a.trace.edited) $("slot").value = (idx ?? spots[0] ?? 0) + 1;
  drawField(s);
  highlight();
}
async function run(edit = false) {
  if (!cue || !view) return;
  let shift;
  if (edit) {
    if (!$("slot").reportValidity() || !$("bias").reportValidity()) return;
    shift = { position: Number($("slot").value) - 1, nats: Number($("bias").value) };
  }
  await action(t("正在读图…", "Reading…"), async () => {
    show("returned", false);
    show("pending", true);
    matches = null;
    show("occurrences", false);
    highlight();
    const reply = await rpc({
      op: "leaf",
      page: view.eqg,
      page_fingerprint: view.fingerprint,
      memory: $("reuse").checked && view.memory ? view.memory : undefined,
      cue,
      ask: $("question").value,
      shift,
    });
    if (reply.page !== view.fingerprint) throw Error(t("字形流已变化", "Page mismatch"));
    answer = reply;
    reveal();
  });
}
function accept(id, fn) {
  $(id).onchange = (e) => {
    const f = e.target.files?.[0];
    e.target.value = "";
    if (f) action(t("正在读取…", "Reading…"), () => fn(f));
  };
}
$("locale").onclick = () => {
  let i = forms[+english].indexOf($("question").value);
  english = !english;
  localStorage.setItem("eq-language", english ? "en" : "zh");
  localize();
  stats();
  names();
  if (i >= 0 && !originalQuestion) pick(i);
  if (matches) showMatches();
  else if (answer && i >= 0 && !originalQuestion) reset();
  else reveal();
};
$("reuse").onchange = () => reset();
accept("sheet", (f) => openPage(f, false));
accept("glyph", importCue);
$("open").onclick = () => $("sheet").click();
$("useSign").onclick = () => $("glyph").click();
$("example").onclick = () => action(t("正在分字…", "Finding signs…"), () => openPage(null, true));
$("typed").oninput = (e) => {
  if (e.isComposing) return;
  const word = e.target.value;
  if (!word) {
    changeCue(null, null, "");
    return;
  }
  changeCue({ type: word }, null, t("标准字形", "Typeset"));
  text("key", word);
};
$("typed").oncompositionend = (e) => $("typed").oninput(e);
$("question").oninput = () => {
  active();
  reset();
};
document.querySelectorAll("[data-form]").forEach(
  (b) =>
    (b.onclick = () => {
      if (originalQuestion) {
        originalQuestion = null;
        changeCue(null, null, t("请选字", "Choose a sign"));
        $("question").readOnly = false;
      }
      pick(+b.dataset.form);
      reset();
      $("question").focus();
    }),
);
$("ask").onsubmit = (e) => {
  e.preventDefault();
  run(false);
};
$("override").onclick = () => run(true);
$("undo").onclick = () => run(false);
$("trace").onclick = () =>
  save(
    "glyph-trace.json",
    new Blob([JSON.stringify(answer.trace, null, 2)], { type: "application/json" }),
  );
$("reply").onclick = () => download("answer.eqg", answer.output.eqg);
$("field").onclick = () => download("glyph.eqv", answer.output.features.wires[0]);
$("picture").onclick = () => download("glyph.png", answer.originals[0], "image/png");
$("nom-show").onchange = names;
$("nom-weak").onchange = names;
$("nom-export").onclick = () =>
  action(t("核对原图…", "Checking images…"), async () => {
    const reply = await rpc({
      op: "ink-paper",
      page: view.eqg,
      source: view.fingerprint,
      lang: english ? "en" : "zh",
    });
    if (reply.source !== view.fingerprint) throw Error(t("裁图改变", "Changed crops"));
    download("ink.html", reply.paper, "text/html;charset=utf-8");
  });
$("getPage").onclick = () => download("page.eqg", view.eqg);
$("qwire").onclick = () => download("question.eqg", answer.question.eqg);
$("boxes").onclick = () => {
  $("boxes").setAttribute("aria-pressed", String($("boxes").getAttribute("aria-pressed") !== "true"));
  paint();
};
box.onpointermove = (e) => {
  const i = locate(e);
  if (hover !== i) {
    hover = i;
    paint();
  }
};
box.onpointerleave = () => {
  hover = -1;
  paint();
};
box.onclick = (e) => usePosition(locate(e));
for (const event of ["dragenter", "dragover", "drop"])
  window.addEventListener(event, (e) => {
    e.preventDefault();
    if (event === "drop" && e.dataTransfer.files.length && model)
      action(t("正在分字…", "Finding signs…"), () => openPage(e.dataTransfer.files[0], false));
  });
function signButton(node, index, src, onClick) {
  const b = document.createElement("button");
  b.type = "button";
  if (src) {
    const img = new Image();
    img.alt = "";
    img.src = src;
    img.loading = "lazy";
    b.append(img);
  }
  b.append(document.createTextNode(fmt(index)));
  b.onclick = onClick;
  node.append(b);
  return b;
}

function showMatches() {
  if (!matches) return;
  show("returned", false);
  show("pending", false);
  show("occurrences", true);
  const n = matches.positions.length,
    rendered = matches.trace.mode === "print";
  text("elapsed", t("整页检索", "Page search") + " · " + matches.model_seconds.toFixed(2) + " s");
  text(
    "searchTitle",
    n
      ? t("找到 " + n + " 处候选", n + (n === 1 ? " possible match" : " possible matches"))
      : t("未找到可靠匹配", "No confident matches"),
  );
  text("searchMode", rendered ? t("印刷字形", "Typeset") : t("原图字形", "Ink"));
  photo("key", matches.cue.items[0]?.src ? png(matches.cue.items[0].src) : null, t("样字", "Cue"));
  $("spots").replaceChildren();
  matches.positions.forEach((j, index) => {
    const data = matches.output.items[index]?.src;
    const b = signButton($("spots"), j, crop(j) || (data && png(data)), () => {
      const target = strip.children[j];
      if (target) {
        target.focus({ preventScroll: true });
        target.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "center" });
      }
    });
    b.onfocus = b.onmouseenter = () => {
      hover = j;
      paint();
    };
    b.onblur = b.onmouseleave = () => {
      hover = -1;
      paint();
    };
    b.title = t("在字形流中定位", "Show in page stream") + " · " + matches.trace.logits[j].toFixed(2);
  });
  $("getSet").disabled = !n;
  text(
    "searchNote",
    n
      ? t(
          "按阅读顺序保留原图，请对照原页核实。",
          "Original crops in reading order. Check against the page.",
        )
      : t(
          "未超过门槛也可能是漏字。可以换一个样字再试。",
          "A missed sign is possible. Try another example.",
        ),
  );
  text(
    "metrics",
    t("选取分数达到门槛的全部字位。门槛 ", "All positions scoring at least ") +
      matches.trace.threshold.toFixed(3) +
      t("。柱高是分数的 S 形变换。", " on the logit scale. Bars show the sigmoid."),
  );
  drawField({ conditional: matches.trace.logits.map((v) => 1 / (1 + Math.exp(-v))) });
  highlight();
}

$("getSet").onclick = () => download("matches.eqg", matches.output.eqg);
$("getScores").onclick = () =>
  save("search.json", new Blob([JSON.stringify(matches.trace, null, 2)], { type: "application/json" }));
$("find").onclick = () => {
  if (!view || !cue || busy) return;
  reset();
  action(t("正在查找…", "Searching…"), async () => {
    const r = await rpc({
      op: "find-sign",
      page: view.eqg,
      page_fingerprint: view.fingerprint,
      cue,
      memory: $("reuse").checked && view.memory ? view.memory : undefined,
    });
    if (r.page !== view.fingerprint || r.positions.length !== r.output.cells)
      throw Error(t("字形流不一致", "Output stream mismatch"));
    matches = r;
    showMatches();
  });
};

async function importLeaf(file) {
  const encoded = /\.eqg$/i.test(file.name),
    raw = await readFile(file);
  const other = await rpc({ op: "layout", ...(encoded ? { page: raw } : { image: raw }) });
  const grid = $("otherSpots");
  grid.replaceChildren();
  text("otherSummary", file.name + " · " + other.page.cells + t(" 字位", " positions"));
  other.page.items.forEach((cell, position) => {
    signButton(grid, position, cell.src && png(cell.src), () => {
      $("donor").close();
      action(t("取出样字…", "Opening sign…"), async () => {
        const s = await rpc({
          op: "take-sign",
          page: other.page.eqg,
          page_fingerprint: other.page.fingerprint,
          position,
        });
        changeCue(
          { glyph: s.eqg },
          s.items[0]?.src ? png(s.items[0].src) : null,
          t("另页", "Other page") + " · " + fmt(position),
        );
      });
    });
  });
  $("donor").showModal();
  grid.scrollTop = 0;
}
$("closeDonor").onclick = () => $("donor").close();
$("donor").onclose = () => $("otherSpots").replaceChildren();
$("fromLeaf").onclick = () => $("donorFile").click();
accept("donorFile", importLeaf);
async function boot() {
  localize();
  setBusy(true);
  pick(0);
  try {
    const r = await fetch("/api/model");
    if (!r.ok) throw Error(t("本地服务未就绪", "No connection to the local model"));
    const m = await r.json();
    if (!m.desk?.extensions?.page_glyphs)
      throw Error(t("未加载古籍读图模型", "The page reader is not loaded"));
    model = m;
    document.body.classList.add("ready");
    localize();
    show("retrieve", !!model.desk.extensions.find_glyphs);
    show("example", !!model.desk.extensions.page_glyphs.examples);
    setBusy(false);
    if (!$("example").hidden) $("example").click();
  } catch (e) {
    error(e.message);
    text("engine", t("未连接", "Offline"));
  }
}
boot();
