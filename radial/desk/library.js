"use strict";
const $ = (s) => document.querySelector(s);
let params = new URLSearchParams(location.search),
  zh = params.get("lang") === "zh";
const t = (en, cn) => (zh ? cn : en);
const ids = ["question", "source"];
let latest = null,
  busy = false;
const input = {},
  editState = {};
const samples = {
  mountain: [
    "Mountain · 山",
    "山的字源",
    "consult",
    "Please show 山 with its pinyin and tone. Print a bronze inscription example, followed by a seal script example, and quote the entry for the origin in English.",
    "",
  ],
  reading: [
    "Two cities",
    "两座城市",
    "read",
    "What is the capital of France?",
    "Paris is the capital of France. Rome is the capital of Italy.",
  ],
  ink: ["Chinese to English", "中译英", "write", "Translate into English.\n这是一张图片。", ""],
  cover: [
    "Masked prediction",
    "遮盖预测",
    "predict",
    "What is the capital of France?",
    "Paris is the capital of France. Rome is the capital of Italy.",
  ],
  river: [
    "Water · 水",
    "水的字源",
    "consult",
    "Please show 水 with its pinyin and tone. Print a bronze inscription example, followed by a seal script example, and quote the entry for the origin in English.",
    "",
  ],
  empty: ["Clear inputs", "清空输入", "prepare", "", ""],
};
const methods = {
  prepare: [
    "Inspect glyphs",
    "查看字形",
    "Use horizontal print for page images. A single mark keeps its original pixels.",
    "页面图片适合横排印刷体。单个字形保留原始像素。",
  ],
  read: [
    "Read a passage",
    "从原文摘取回答",
    "Select one span of the supplied passage. A selected span can still answer the wrong question.",
    "模型在原文中选择一段。选中的原文也可能答非所问。",
  ],
  predict: [
    "Predict a hidden state",
    "预测被遮盖的表征",
    "Cover source positions and predict their representations. A second pass shows the full-view target.",
    "遮盖原文中的指定位置并预测其表征，再另行计算完整页面的目标表征。",
  ],
  write: [
    "Write freely",
    "自由书写",
    "The pen can draw new marks or lift from the input. The optional passage goes directly to the pen.",
    "模型可绘制字形，也可从输入提取。选填的原文直接交给书写模型。",
  ],
  consult: [
    "Look up and write",
    "查书并书写",
    "The model selects a title and opens at most one page from the local training dictionary. Missing pages stay missing.",
    "模型选出词头，从本地训练词典中最多查一页。没有收录时不另找替代。",
  ],
};
const kinds = {
  text: ["Text", "文字"],
  tokens: ["Token IDs", "词元 ID"],
  image: ["Page image", "页面图片"],
  mark: ["One mark", "单个字形"],
  ink: ["Saved ink", "保存的字形流"],
};
const titles = () => ({
  question: t("Question", "问题"),
  source: t("Passage", "原文"),
  answer: t("Answer", "回答"),
  separator: t("Separator", "分隔符"),
  document: t("Dictionary page", "词典页"),
});
let areaTitle = titles();
const say = (dict, id) => t(...dict[id]);
function el(tag, cn = "", text = "") {
  const e = document.createElement(tag);
  if (cn) e.className = cn;
  e.textContent = text;
  return e;
}
function btn(label, fn, cn = "") {
  let e = el("button", cn, label);
  e.type = "button";
  e.onclick = fn;
  return e;
}
function option(s, v, name) {
  s.add(new Option(name, v));
}
function localize() {
  areaTitle = titles();
  document.documentElement.lang = t("en", "zh-Hans");
  for (let n of document.querySelectorAll("[data-zh]")) {
    n.dataset.en ??= n.textContent;
    n.textContent = t(n.dataset.en, n.dataset.zh);
  }
  for (let n of document.querySelectorAll("[data-title]")) {
    n.dataset.english ??= n.getAttribute("aria-label");
    n.setAttribute("aria-label", t(n.dataset.english, n.dataset.title));
  }
  document.title = "EquiSymbol · " + t("Glyph workbench", "字形工作台");
  $("#lang").textContent = t("中文", "EN");
  $(".prior").href = "/excerpt?lang=" + t("en", "zh");
}
function msg(s = "") {
  let n = $("#error");
  n.textContent = s;
  n.hidden = !s;
}
function status(s) {
  $("#status").textContent = s;
}
function clear(reveal = true) {
  if (reveal) {
    latest = null;
    $("#results").hidden = true;
    $("#welcome").hidden = false;
  }
  msg();
  status(t("Ready", "就绪"));
}
function reset(id) {
  editState[id] = { from: null, edits: new Map() };
  clear();
  $("#sample").value = "";
}
function panelMode() {
  let m = $("#method").value;
  $("#source").hidden = m === "consult";
  $("#sitebox").hidden = m !== "predict";
  $("#parameters").hidden = !["write", "consult"].includes(m);
  $("#explain").textContent = t(methods[m][2], methods[m][3]);
  $("#run").textContent = t(...methods[m]);
  $("#preview").hidden = m === "prepare";
  $(".pair").classList.toggle("single", m === "prepare");
}
function component(id, kind, value, index) {
  let box = el("div", "part"),
    header = el("div", "edge row"),
    select = el("select", "mini");
  let state = { kind, value, file: null };
  select.setAttribute("aria-label", areaTitle[id] + " " + (index + 1));
  for (let name in kinds) option(select, name, say(kinds, name));
  select.value = kind;
  let caption = el("span", "part-no", areaTitle[id] + (index ? " · " + (index + 1) : ""));
  header.append(caption, select);
  if (index > 0)
    header.append(
      btn(
        "×",
        () => {
          input[id].splice(index, 1);
          refresh(id);
          reset(id);
        },
        "remove",
      ),
    );
  box.append(header);
  function draw() {
    while (box.children.length > 1) box.lastChild.remove();
    let fileMode = !["text", "tokens"].includes(state.kind);
    if (fileMode) {
      let label = el("label", "drop");
      let control = el("input");
      control.type = "file";
      let ink = state.kind === "ink";
      control.accept = ink ? ".html" : "image/png,image/jpeg,image/webp";
      let hint = el(
        "span",
        "",
        state.file
          ? state.file.name
          : ink
            ? t("Open an ink .html file", "选择字形流 .html 文件")
            : t("Pick or drop an image · up to 4 MP", "选择或拖入图片 · 最多 400 万像素"),
      );
      label.append(control, hint);
      box.append(label);
      const set = (f) => {
        if (!f) return;
        state.file = f;
        hint.textContent = f.name;
        reset(id);
      };
      control.onchange = () => set(control.files[0]);
      label.ondragover = (e) => e.preventDefault();
      label.ondrop = (e) => {
        e.preventDefault();
        set(e.dataTransfer.files[0]);
      };
    } else {
      let a = el("textarea");
      a.rows = id === "question" ? 3 : 4;
      a.spellcheck = false;
      a.maxLength = state.kind === "tokens" ? 50000 : 4096;
      a.value = state.value;
      a.setAttribute("aria-label", caption.textContent);
      a.placeholder =
        state.kind === "tokens"
          ? t("Native IDs separated by commas", "原生词元编号，用逗号分开")
          : id === "question"
            ? t("Enter a question or an instruction", "输入问题或指令")
            : t("Add a passage for the reader", "输入阅读原文");
      a.oninput = () => {
        state.value = a.value;
        reset(id);
      };
      a.onpaste = (e) => {
        let f = Array.from(e.clipboardData.files).find((f) => f.type.startsWith("image/"));
        if (!f) return;
        e.preventDefault();
        state.kind = select.value = "image";
        state.value = "";
        state.file = f;
        reset(id);
        draw();
      };
      a.onkeydown = (e) => {
        if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
          e.preventDefault();
          run($("#method").value);
        }
      };
      box.append(a);
    }
  }
  select.onchange = () => {
    state.kind = select.value;
    state.file = null;
    state.value = "";
    reset(id);
    draw();
  };
  draw();
  return { state, box, draw };
}
function refresh(id) {
  const items = input[id] || [];
  let root = $("#" + id);
  root.replaceChildren();
  input[id] = items.map(({ state }, i) => {
    let obj = component(id, state.kind, state.value, i);
    obj.state.file = state.file;
    obj.draw();
    root.append(obj.box);
    return obj;
  });
  if (items.length < 16)
    root.append(
      btn(
        t("+ Append input", "+ 追加输入"),
        () => {
          input[id].push({ state: { kind: "text", value: "", file: null } });
          refresh(id);
          reset(id);
        },
        "link append",
      ),
    );
}
function put(id, kind, value = "", file = null) {
  input[id] = [{ state: { kind, value, file } }];
  refresh(id);
  reset(id);
}
function example(k) {
  const [, , mode, a, b] = samples[k];
  $("#method").value = mode;
  put("question", "text", a);
  put("source", "text", b);
  $("#sample").value = k;
  $("#sites").value = k === "cover" ? "1, 2, 3, 4, 5" : "1";
  $("#limit").value = 128;
  panelMode();
  params.set("sample", k);
  history.replaceState(null, "", "?" + params);
}
function bytes(file) {
  return new Promise((ok, no) => {
    if (file.size > 10 * 1024 * 1024) {
      no(Error(t("Choose a smaller file", "请选择更小的文件")));
      return;
    }
    let r = new FileReader();
    r.onload = () => ok(r.result.split(",")[1]);
    r.onerror = () => no(Error(t("Cannot open this file", "无法打开文件")));
    r.readAsDataURL(file);
  });
}
function nums(s) {
  const v = s
    .replace(/^\s*\[/, "")
    .replace(/\]\s*$/, "")
    .trim()
    .split(/[\s,，]+/);
  if (!v.length || v.some((x) => !/^[0-9]+$/.test(x) || !Number.isSafeInteger(Number(x))))
    throw Error(t("Use whole numbers", "请填写整数"));
  return v.map(Number);
}
async function collect(id) {
  let parts = [];
  for (let { state: o } of input[id]) {
    if (o.kind === "text" && !o.value) continue;
    if (!["text", "tokens"].includes(o.kind) && !o.file)
      throw Error(t("Choose a file for ", "请为此输入选择文件 · ") + areaTitle[id]);
    let value = o.kind === "text" ? o.value : o.kind === "tokens" ? nums(o.value) : await bytes(o.file);
    parts.push({ [o.kind]: value });
  }
  if (!parts.length) return null;
  const { from, edits } = editState[id];
  return { parts, from, edits: [...edits].map(([at, put]) => ({ at, put })) };
}
function save(blob, name) {
  let a = el("a");
  a.download = name;
  a.href = URL.createObjectURL(blob);
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}
function inkFile(view) {
  return new File(
    [Uint8Array.from(atob(view.file), (c) => c.charCodeAt(0))],
    "ink-" + view.fingerprint.slice(0, 10) + ".html",
    { type: "text/html" },
  );
}
function links(parent, view, reuse = false) {
  if (!view?.file) return;
  let bar = el("div", "row links");
  bar.append(
    btn(
      t("Save ink", "保存字形流"),
      () => {
        let file = inkFile(view);
        save(file, file.name);
      },
      "link",
    ),
  );
  if (reuse)
    bar.append(
      btn(
        t("Use as input", "用作新输入"),
        () => {
          put("question", "ink", "", inkFile(view));
          $("#method").value = "prepare";
          panelMode();
          $("#form").scrollIntoView({ block: "start" });
        },
        "link",
      ),
    );
  parent.append(bar);
}

function section(title, label = "") {
  let card = el("section", "section"),
    top = el("div", "edge");
  top.append(el("h3", "", title), el("span", "measure", label));
  card.append(top);
  return card;
}
function exact(out, p) {
  if (!p.letters) return;
  let s = p.letters.map((c) => c ?? "◫").join("");
  if (!s) return;
  const gaps = p.letters.filter((c) => c === null).length;
  let line = el("div", "transcript");
  line.append(
    el("div", "index", t("Glyph labels", "字形标记") + (gaps ? t(" · ◫ unassigned", " · ◫ 无编码") : "")),
    el("p", "", s),
  );
  out.append(line);
  if (p.tokens?.length) {
    let d = el("details");
    d.append(
      el("summary", "", t("Native IDs", "原生词元编号") + " · " + p.tokens.length),
      el("code", "", p.tokens.join(", ")),
    );
    out.append(d);
  }
}
function letter(p, i) {
  if (!p?.letters) return "";
  let s = p.letters[i];
  return s === null ? "◫" : s === "\n" ? "↵" : s === " " ? "␣" : s;
}
function atlas(view) {
  if (!view?.atlas) return null;
  let im = new Image();
  im.src = "data:image/png;base64," + view.atlas;
  return (i, side = 36) => {
    let canvas = el("canvas");
    canvas.width = canvas.height = side * 2;
    function paint() {
      const r = view.side;
      canvas
        .getContext("2d")
        .drawImage(
          im,
          (i % view.columns) * r,
          Math.floor(i / view.columns) * r,
          r,
          r,
          0,
          0,
          side * 2,
          side * 2,
        );
    }
    if (im.complete && im.naturalWidth) paint();
    else im.addEventListener("load", paint, { once: true });
    return canvas;
  };
}
function inspectBox(draw, i, label) {
  let part = el("div", "closeup");
  part.append(draw(i, 82), el("span", "", label));
  return part;
}
function pick(view, description, marked, choose, focus = 0) {
  let root = el("div", "picker"),
    grid = el("div", "tiles"),
    detail = el("div", "detail"),
    nav = el("div", "edge nav");
  const draw = atlas(view),
    n = view.count,
    size = 48;
  if (!n || !draw) return el("div", "muted", t("The model emitted no marks.", "模型没有输出字形。"));
  let last = -1;
  function update(i) {
    const page = Math.floor(i / size);
    if (last !== page) {
      grid.replaceChildren();
      nav.replaceChildren();
      let first = page * size,
        end = Math.min(n, first + size);
      for (let j = first; j < end; j++) {
        let b = btn("", () => update(j), "tile" + (marked(j) ? " flagged" : ""));
        b.append(draw(j));
        b.title = description(j);
        b.setAttribute("aria-label", b.title);
        b.dataset.index = j;
        grid.append(b);
      }
      if (n > size) {
        let prev = btn("←", () => update(first - size)),
          next = btn("→", () => update(end));
        prev.disabled = first === 0;
        next.disabled = end === n;
        prev.setAttribute("aria-label", t("Previous", "上一组"));
        next.setAttribute("aria-label", t("Next", "下一组"));
        nav.append(prev, el("span", "measure", first + 1 + "–" + end + " / " + n), next);
      }
      last = page;
    }
    for (let b of grid.children) b.setAttribute("aria-pressed", String(Number(b.dataset.index) === i));
    detail.replaceChildren();
    choose(i, detail, draw);
    root.dispatchEvent(new CustomEvent("selectsite", { detail: i }));
  }
  root.append(grid, nav, detail);
  root.inspect = update;
  update(Math.min(n - 1, Math.max(0, focus)));
  return root;
}
function overlay(page, strip, focus) {
  const tag = el("figure", "camera"),
    surface = el("canvas"),
    image = new Image();
  surface.setAttribute("aria-label", t("Measured page and source cells", "测量页与字形范围"));
  const [width, height] = page.size;
  let current = focus;
  const draw = (i) => {
    current = i;
    if (!image.naturalWidth) return;
    surface.width = image.naturalWidth;
    surface.height = image.naturalHeight;
    const ctx = surface.getContext("2d");
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, surface.width, surface.height);
    ctx.drawImage(image, 0, 0);
    ctx.scale(surface.width / width, surface.height / height);
    for (const [j, x0, y0, x1, y1] of page.boxes) {
      ctx.lineWidth = ((i === j ? 2.6 : 1) * width) / surface.width;
      ctx.strokeStyle = i === j ? "#c2541f" : "#2a776991";
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      if (i === j) {
        ctx.fillStyle = "#ffac5f66";
        ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      }
    }
  };
  image.onload = () => draw(current);
  image.src = "data:image/png;base64," + page.image;
  surface.onclick = (e) => {
    const b = surface.getBoundingClientRect();
    const x = ((e.clientX - b.left) * width) / b.width,
      y = ((e.clientY - b.top) * height) / b.height;
    const match = page.boxes.find(([j, x0, y0, x1, y1]) => x0 <= x && x < x1 && y0 <= y && y < y1);
    if (match) strip.inspect(match[0]);
  };
  strip.addEventListener("selectsite", (e) => draw(e.detail));
  tag.append(
    surface,
    el(
      "figcaption",
      "muted",
      t("Select a box to inspect the original crop.", "点击方框查看原始裁切。") +
        " · " +
        width +
        " × " +
        height,
    ),
  );
  return tag;
}
function showField(data, id) {
  const p = data[id];
  if (!p) return;
  const view = p.working,
    older = p.original ?? view,
    original = atlas(older);
  let card = section(areaTitle[id], t(view.count + " glyphs", view.count + " 个字形"));
  let change = new Set(p.changed),
    mask = new Set(id === "source" ? data.prediction?.indices : []);
  let from = data.selection && id === "question" ? data.selection.start : 0,
    to = from ? data.selection.stop : 0;
  if (id === "question" && data.selection) to = data.selection.stop;
  let focus = from || [...mask][0] || [...change][0] || 0;
  const changes = editState[id];
  changes.from = older.fingerprint;
  if (changes.edits.size) focus = Array.from(changes.edits.keys()).at(-1);
  const touched = (i) => mask.has(i) || change.has(i) || (i >= from && i < to) || p.sites[i].edited;
  if (p.changed.length)
    card.append(
      el(
        "div",
        "muted",
        t(
          p.changed.length + " working marks differ from the originals.",
          p.changed.length + " 个工作字形与原图不同。",
        ),
      ),
    );
  let strip = pick(
    view,
    (i) => areaTitle[id] + " " + (i + 1) + " " + letter(p, i),
    touched,
    (i, row, working) => {
      let selection = el("div", "zoom"),
        meta = el("div", "info"),
        h = p.sites[i];
      selection.append(
        inspectBox(original, i, t("Observed", "原始")),
        inspectBox(working, i, t("Working", "工作")),
      );
      let origin = h.edited
        ? t("Explicit edit", "手动修改")
        : h.matched
          ? t("Optical match", "视觉匹配")
          : h.matched === false
            ? t("Original retained", "保留原图")
            : t("Original", "原始输入");
      meta.append(
        el("strong", "", t("Site ", "位置 ") + (i + 1) + "   " + letter(p, i)),
        el("span", "muted", origin),
      );
      if (h.code) meta.append(el("code", "", h.code.join(" · ")));
      if (h.uncertain) meta.append(el("span", "caution", t("Check this reading", "请核对字形")));
      if (mask.has(i)) meta.append(el("span", "accent", t("Hidden in prediction", "预测时已遮盖")));
      if (i >= from && i < to) meta.append(el("span", "accent", t("Selected as title", "选为词头")));
      selection.append(meta);
      row.append(selection);
      let controls = el("div", "edit"),
        a = el("input");
      a.placeholder = t("New glyph", "替换字形");
      a.setAttribute("aria-label", a.placeholder);
      let modify = async (put) => {
        if (busy) return;
        if (put === null) changes.edits.delete(i);
        else changes.edits.set(i, put);
        await run("prepare");
      };
      controls.append(
        a,
        btn(t("Replace", "替换"), () => {
          if (Array.from(a.value).length !== 1) {
            a.focus();
            a.setCustomValidity(t("Enter one character", "请输入一个字符"));
            a.reportValidity();
            return;
          }
          modify({ text: a.value });
        }),
      );
      a.oninput = () => a.setCustomValidity("");
      let upl = el("input");
      upl.type = "file";
      upl.hidden = true;
      upl.accept = "image/jpeg,image/png,image/webp";
      upl.onchange = async () => {
        if (upl.files[0]) {
          try {
            await modify({ mark: await bytes(upl.files[0]) });
          } catch (e) {
            msg(e.message);
          }
        }
      };
      controls.append(
        upl,
        btn(t("Use image", "换成图片"), () => upl.click()),
      );
      if (h.matched) controls.append(btn(t("Keep crop", "保留原图"), () => modify("original")));
      if (h.edited) controls.append(btn(t("Undo", "撤销"), () => modify(null)));
      if (id === "source" && $("#method").value === "predict")
        controls.append(
          btn(t("Hide this site", "遮盖此处"), () => {
            $("#sites").value = String(i + 1);
            run("predict");
          }),
        );
      row.append(controls);
    },
    focus,
  );
  for (const page of p.pages) card.append(overlay(page, strip, focus));
  card.append(strip);
  links(card, view);
  exact(card, p);
  if (p.original) {
    let d = el("details");
    d.append(el("summary", "", t("Observed glyphs", "原始字形流")));
    links(d, older);
    card.append(d);
  }
  $("#streams").append(card);
}
function showAnswer(data) {
  if (data.selection) {
    let sel = data.selection,
      card = section(t("Selected title", "模型选择的词头"), sel.start + 1 + "–" + sel.stop);
    let row = el("div", "selection"),
      draw = atlas(sel.subject);
    for (let i = 0; i < sel.subject.count; i++) row.append(draw(i));
    let explain = el(
      "div",
      "muted",
      t("Model scores · first ", "模型分数 · 第一项 ") +
        sel.confidence.toFixed(3) +
        t(", second ", "，第二项 ") +
        sel.second.toFixed(3),
    );
    card.append(row, explain);
    if (data.status === "absent")
      card.append(
        el(
          "p",
          "notice",
          t(
            "This title has no entry in the loaded collection. No answer was generated.",
            "当前词典没有收录这个词头。模型未生成回答。",
          ),
        ),
      );
    if (data.document)
      card.append(
        el(
          "code",
          "",
          t("Training dictionary · ", "训练词典 · ") +
            data.document.digest.slice(0, 14) +
            t(" · " + data.document.cells + " cells", " · " + data.document.cells + " 格"),
        ),
      );
    $("#top").append(card);
  }
  const ans = data.answer;
  if (!ans) return;
  const names = {
    draw: t("Drawn by the pen", "模型绘制"),
    lift: t("Lifted", "提取"),
    quote: t("Quoted", "摘引"),
  };
  let card = section(t("Model output", "模型输出"), ans.count + " · " + ans.stop);
  let older = atlas(data.before || ans);
  const address = (c) => {
    if (!c.field) return names[c.action];
    let f = data.selection && c.field === "source" ? "document" : c.field;
    return names[c.action] + " · " + areaTitle[f] + " " + (c.position + 1);
  };
  if (ans.count) {
    let im = el("img", "summary");
    im.src = "data:image/png;base64," + ans.atlas;
    im.alt = t("The emitted glyphs", "实际输出的字形");
    im.width = ans.columns * 32;
    card.append(im);
  }
  if (ans.interpretation !== undefined) {
    card.append(
      el("div", "index", t("Model transcription · may be wrong", "模型释读 · 可能有误")),
      el("p", "leadout", ans.interpretation),
    );
  }
  let totals = { quote: 0, lift: 0, draw: 0 };
  for (let c of ans.origins) totals[c.action]++;
  let row = el("div", "row byline");
  for (let key in totals) if (totals[key]) row.append(el("span", "pill", names[key] + "  " + totals[key]));
  card.append(row);
  let viewer = pick(
    ans,
    (i) => address(ans.origins[i]),
    (i) => ans.origins[i].action !== "draw",
    (i, d, draw) => {
      const c = ans.origins[i];
      let zoom = el("div", "zoom"),
        meta = el("div", "info");
      zoom.append(inspectBox(draw, i, t("Emitted", "输出")));
      if (c.field) zoom.append(inspectBox(older, i, t("Observed", "原始")));
      meta.append(
        el("strong", "", address(c)),
        el("span", "muted", t("Output site ", "输出位置 ") + (i + 1)),
      );
      if (c.where?.box) meta.append(el("code", "", c.where.box.join(", ")));
      if (c.emitted !== c.observed)
        meta.append(el("span", "caution", t("Different ink at this site", "此处的原图与输出不同")));
      meta.append(el("code", "", c.emitted.slice(0, 16)));
      zoom.append(meta);
      d.append(zoom);
    },
    Math.max(
      0,
      ans.origins.findIndex((c) => c.action !== "draw"),
    ),
  );
  card.append(viewer);
  links(card, ans, true);
  if (data.before) {
    let d = el("details");
    d.append(
      el("summary", "", t("Originals at cited sites · alternative display", "引用处换回原图 · 对照视图")),
    );
    links(d, data.before);
    card.append(d);
  }
  exact(card, ans);
  if (ans.packet) {
    let d = el("details");
    d.append(
      el("summary", "", t("Protected copy address", "受保护的摘引地址")),
      el("code", "", ans.packet),
    );
    card.append(d);
  }
  $("#top").append(card);
}

function cos(a, b) {
  let x = 0,
    y = 0,
    z = 0;
  a.forEach((u, j) => {
    x += u * b[j];
    y += u * u;
    z += b[j] * b[j];
  });
  return y * z === 0 ? "—" : (x / Math.sqrt(y * z)).toFixed(3);
}
function showLatent(p) {
  let card = section(t("Masked prediction", "遮盖预测"), p.prediction[0].length + t(" dimensions", " 维"));
  card.append(
    el(
      "p",
      "muted",
      t(
        "Each bar shows a vector component. Teal is positive and ochre negative. Cosine similarity compares each prediction with the full-view state. It is not character accuracy.",
        "每条代表一个向量分量。蓝绿色为正，赭色为负。余弦相似度比较预测和完整视图的表征，不能据此判断字符正确率。",
      ),
    ),
  );
  const roles = [
    ["prediction", t("With question", "有问题")],
    ["erased", t("Question erased", "擦去问题")],
    ["diagnostic", t("Full view · after prediction", "完整视图 · 预测后")],
  ];
  p.indices.forEach((i, j) => {
    let wrap = el("div", "vector");
    wrap.append(el("strong", "", t("Site ", "位置 ") + (i + 1)));
    let peak = Math.max(1e-8, ...roles.flatMap(([k]) => p[k][j].map(Math.abs)));
    for (let [k, title] of roles) {
      let row = el("div", "edge");
      row.append(
        el("span", "", title),
        el("span", "measure", k === "diagnostic" ? t("target", "目标") : cos(p[k][j], p.diagnostic[j])),
      );
      const canvas = el("canvas");
      canvas.width = 1120;
      canvas.height = 86;
      let g = canvas.getContext("2d");
      const vals = p[k][j],
        w = canvas.width / vals.length;
      vals.forEach((v, m) => {
        g.fillStyle = v >= 0 ? "#086758" : "#b85e29";
        g.fillRect(m * w, 43, w, (-42 * v) / peak);
      });
      wrap.append(row, canvas);
    }
    card.append(wrap);
  });
  $("#top").append(card);
}
function render(data) {
  $("#welcome").hidden = true;
  $("#results").hidden = false;
  $("#top").replaceChildren();
  $("#streams").replaceChildren();
  if (data.prediction) showLatent(data.prediction);
  else showAnswer(data);
  for (let id of ids) showField(data, id);
  if (data.method === "prepare")
    $("#top").append(
      el(
        "div",
        "tip",
        t(
          "These are the model inputs. Select a site to replace its working mark. Then run a task.",
          "这里是模型输入。点选位置可替换工作字形，然后选择任务运行。",
        ),
      ),
    );
  status(t("Complete", "完成") + " · " + data.seconds.toFixed(2) + " s");
}
async function run(method) {
  if (busy) return;
  busy = true;
  msg();
  status(t("Reading…", "处理中…"));
  $("#welcome").hidden = true;
  $("#results").hidden = true;
  $(".viewer").setAttribute("aria-busy", "true");
  $("#form").inert = true;
  $("#sample").disabled = true;
  $("#lang").disabled = true;
  try {
    const question = await collect("question"),
      source = $("#source").hidden ? null : await collect("source");
    if (!question) throw Error(t("Enter a question or a visual input.", "请输入问题或提供视觉输入。"));
    if (!source && ["read", "predict"].includes(method))
      throw Error(t("Give the model a passage to read.", "请填写原文或上传原文图片。"));
    const req = {
      op: "workbench",
      method,
      question,
      source,
      anonymous: $("#anonymous").checked,
      limit: Number($("#limit").value),
    };
    if (method === "predict") req.sites = nums($("#sites").value).map((x) => x - 1);
    const payload = JSON.stringify(req);
    if (new Blob([payload]).size > 20 * 1024 * 1024)
      throw Error(t("Choose smaller inputs", "请选择更小的输入文件"));
    let response = await fetch("/api/glyph", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload,
    });
    let rows = (await response.text())
      .trim()
      .split("\n")
      .map((s) => JSON.parse(s));
    let out = rows.at(-1);
    if (!response.ok || out.error || out.event !== "workbench")
      throw Error(out.error || t("Unexpected response", "响应格式不符"));
    latest = out;
    render(out);
    if (matchMedia("(max-width: 810px)").matches) $(".viewer").scrollIntoView({ block: "start" });
  } catch (e) {
    if (latest) $("#results").hidden = false;
    msg(
      t("Run failed. ", "本次运行失败。 ") +
        e.message +
        (latest ? t(" The earlier result is shown below.", " 下方保留上次结果。") : ""),
    );
    status(t("Check input", "检查输入"));
  } finally {
    busy = false;
    $(".viewer").setAttribute("aria-busy", "false");
    $("#form").inert = false;
    $("#sample").disabled = false;
    $("#lang").disabled = false;
  }
}
function controls() {
  localize();
  let old = $("#method").value,
    key = $("#sample").value;
  $("#sample").replaceChildren();
  option($("#sample"), "", t("Try an input…", "选择示例…"));
  for (let k in samples) option($("#sample"), k, say(samples, k));
  $("#sample").value = key;
  $("#method").replaceChildren();
  for (let k in methods) option($("#method"), k, say(methods, k));
  $("#method").value = old || "read";
  panelMode();
}
$("#lang").onclick = () => {
  zh = !zh;
  params.set("lang", t("en", "zh"));
  history.replaceState(null, "", "?" + params);
  controls();
  ids.forEach(refresh);
  if (latest) render(latest);
  else clear();
};
$("#method").onchange = () => {
  panelMode();
  clear();
};
$("#sample").onchange = (e) => {
  if (e.target.value) example(e.target.value);
};
$("#preview").onclick = () => run("prepare");
$("#form").onsubmit = (e) => {
  e.preventDefault();
  run($("#method").value);
};
$("#anonymous").onchange = () => clear();
$("#record").onclick = () => {
  if (latest)
    save(
      new Blob([JSON.stringify(latest)], { type: "application/json" }),
      "EquiSymbol-" + latest.method + ".json",
    );
};
controls();
example(Object.hasOwn(samples, params.get("sample")) ? params.get("sample") : "reading");
