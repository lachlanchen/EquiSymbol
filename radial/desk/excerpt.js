"use strict";
const el = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const en = params.get("lang") === "en";
const t = (zh, english) => (en ? english : zh);
if (en) {
  document.documentElement.lang = "en";
  document.title = "EquiSymbol · Visual excerpts";
  document.querySelectorAll("[data-en]").forEach((n) => (n.textContent = n.dataset.en));
  document.querySelectorAll("a[href^='/']").forEach((n) => (n.href = n.getAttribute("href") + "?lang=en"));
  el("lang").textContent = "中文";
}
const values = {
  question: t("谁把第一张照片放进了相册？", "Who put the first photograph in the album?"),
  page: t(
    "林老师在湖边拍了三张照片。回到学校以后，小周把第一张照片放进了相册，小李把另外两张贴在墙上。",
    "Ana took three photographs by the lake. Back at school, Tom put the first photograph in the album and Lee pinned the other two on the wall.",
  ),
};
const form = {},
  clock = new Intl.NumberFormat(en ? "en" : "zh", { maximumFractionDigits: 2 });
let active = null,
  patch = null,
  request = 0,
  focusMark = null,
  locked = false;
const newElement = (tag, text, style) => {
  const n = document.createElement(tag);
  if (text !== null) n.textContent = text;
  if (style) n.className = style;
  return n;
};
const makeButton = (text, fn, style = "") => {
  const n = newElement("button", text, style);
  n.type = "button";
  n.addEventListener("click", fn);
  return n;
};
const choice = (select, value, title) => {
  const n = newElement("option", title);
  n.value = value;
  select.append(n);
};
const uri = (blob) => "data:image/png;base64," + blob;
el("lang").onclick = () => {
  const url = new URL(location.href);
  url.searchParams.set("lang", t("en", "zh"));
  location.href = url.href;
};
function message(text) {
  el("status").textContent = text;
}
function stale() {
  request++;
  active = null;
  patch = null;
  focusMark = null;
  el("empty").hidden = false;
  for (const id of ["chosen", "lens", "sourcecard", "original"]) el(id).hidden = true;
  el("time").textContent = "";
  message("");
}
function interaction() {
  const s = form.page;
  el("swap").hidden = Boolean(
    s.files.length ||
      s.select.value !== "text" ||
      !(s.box.value.includes(t("小周", "Tom")) && s.box.value.includes(t("小李", "Lee"))),
  );
}
function changes() {
  stale();
  interaction();
}
async function asFile(f) {
  if (!f || f.size < 1 || f.size > 10 << 20)
    throw Error(t("请上传 10 MiB 以内的非空文件。", "Choose a nonempty file up to 10 MiB."));
  return await new Promise((resolve, reject) => {
    const read = new FileReader();
    read.onload = () => resolve(read.result.split(",")[1]);
    read.onerror = () => reject(Error(t("读图失败。", "Could not read the file.")));
    read.readAsDataURL(f);
  });
}
const markName = t("原图一格", "One mark");
function showFiles(s) {
  s.list.replaceChildren();
  for (const [i, f] of s.files.entries()) {
    const line = newElement("div", null, "file");
    if (f.kind === "mark") {
      const photo = newElement("img");
      photo.alt = markName;
      photo.src = uri(f.data);
      line.append(photo);
    }
    const description = t("插在第 " + f.at + " 个位置后", "Offset " + f.at);
    line.append(newElement("span", f.name + " · " + description));
    if (!f.fixed) {
      const select = newElement("select");
      select.setAttribute("aria-label", t("图片方式", "Picture format"));
      choice(select, "photo", t("自动分格", "Automatic"));
      choice(select, "mark", markName);
      choice(select, "frame", t("带框 PNG", "Frame PNG"));
      select.value = f.kind;
      select.onchange = () => {
        f.kind = select.value;
        showFiles(s);
        changes();
      };
      line.append(select);
    }
    const rm = makeButton("×", () => {
      s.files.splice(i, 1);
      showFiles(s);
      changes();
    });
    rm.setAttribute("aria-label", t("移除附件", "Remove attachment"));
    line.append(rm);
    s.list.append(line);
  }
  s.select.disabled = Boolean(s.files.length);
  s.open.parentElement.hidden = s.select.value !== "text";
}
function add(s, item) {
  if (s.files.length >= 16)
    throw Error(t("每个输入最多插入 16 项。", "Use up to 16 attachments per field."));
  if (s.select.value !== "text") throw Error(t("先切换回打字。", "Switch to text input first."));
  s.files.push(item);
  s.files.sort((x, y) => x.at - y.at);
  showFiles(s);
  changes();
}
async function attach(s, f) {
  if (!f) return;
  const at = s.box.selectionStart;
  const text = s.box.value;
  try {
    const stream = /\.(html?|eqg)$/i.test(f.name);
    const data = await asFile(f);
    if (text !== s.box.value)
      throw Error(t("文字已改变，请重新选择。", "The text changed. Please reselect the file."));
    add(s, { name: f.name, kind: stream ? "stream" : "photo", fixed: stream, data, at });
  } catch (e) {
    message(e.message);
  }
}
function setup(id) {
  const root = el("editor").content.cloneNode(true);
  const title = id === "page" ? t("原文", "Source") : t("问题", "Question");
  const box = root.querySelector("textarea");
  const label = root.querySelector("label");
  label.htmlFor = id;
  label.textContent = title;
  box.id = id;
  const s = (form[id] = {
    id,
    box,
    select: root.querySelector(".kind"),
    open: root.querySelector(".open"),
    list: root.querySelector(".files"),
    hint: root.querySelector(".hint"),
    files: [],
    before: "",
  });
  const modes = () => {
    const normal = s.select.value === "text";
    box.placeholder = !normal
      ? s.select.value === "bytes"
        ? t("各段原始字节的 Base64 字符串数组", "JSON array of base64 token bytes")
        : t("输入 ID 的 JSON 数组", "JSON array of token IDs")
      : id === "page"
        ? t("输入材料，也可粘贴图片", "Type or paste a passage or picture")
        : t("输入要问的问题", "Ask a question");
    s.hint.textContent = normal ? "" : t("只用词表还原字节", "Decodes input bytes only");
    box.maxLength = normal ? 4096 : 131072;
    showFiles(s);
  };
  s.select.setAttribute("aria-label", title + t("输入方式", " input"));
  s.select.onchange = () => {
    box.value = s.before = "";
    modes();
    changes();
  };
  box.rows = id === "page" ? 5 : 2;
  box.oninput = () => {
    const text = box.value;
    let left = 0,
      right = 0;
    while (left < Math.min(text.length, s.before.length) && text[left] === s.before[left]) left++;
    while (
      right < Math.min(text.length, s.before.length) - left &&
      text[text.length - right - 1] === s.before[s.before.length - right - 1]
    )
      right++;
    for (const item of s.files) {
      if (item.at > left)
        item.at = Math.max(
          left,
          item.at >= s.before.length - right
            ? item.at + text.length - s.before.length
            : text.length - right,
        );
    }
    showFiles(s);
    s.before = text;
    changes();
  };
  box.onpaste = (event) => {
    const f = event.clipboardData.files[0];
    if (f) {
      event.preventDefault();
      attach(s, f);
    }
  };
  box.ondragover = (e) => e.preventDefault();
  box.ondrop = (e) => {
    e.preventDefault();
    attach(s, e.dataTransfer.files[0]);
  };
  s.open.onchange = () => {
    const f = s.open.files[0];
    s.open.value = "";
    attach(s, f);
  };
  modes();
  el("sides").append(root);
}
for (const id of ["question", "page"]) setup(id);
function fill(clear) {
  for (const s of Object.values(form)) {
    s.files = [];
    s.select.value = "text";
    s.select.dispatchEvent(new Event("change"));
    s.before = s.box.value = clear ? "" : values[s.id];
  }
  changes();
}
el("example").onclick = () => fill(false);
el("clear").onclick = () => {
  fill(true);
  el("question").focus();
};
el("swap").onclick = () => {
  const p = form.page;
  const a = t("小周", "Tom"),
    b = t("小李", "Lee");
  p.before = p.box.value = p.box.value.replace(en ? /Tom|Lee/g : /小周|小李/g, (x) => (x === a ? b : a));
  changes();
};
function parts(s) {
  if (s.select.value !== "text") {
    let data;
    try {
      data = JSON.parse(s.box.value);
    } catch (e) {
      throw Error(t("请检查词元数组。", "Check the token array."));
    }
    return [{ [s.select.value]: data }];
  }
  const out = [];
  let lo = 0;
  const text = s.box.value;
  const emit = (i) => {
    if (i > lo) {
      const segment = text.slice(lo, i);
      if (/[\uD800-\uDFFF]/u.test(segment))
        throw Error(t("不能将一个编码单元拆开。", "Place the insertion between characters."));
      out.push({ text: segment });
      lo = i;
    }
  };
  for (const f of s.files) {
    emit(f.at);
    out.push({ [f.kind]: f.data });
  }
  emit(text.length);
  if (!out.length) {
    s.box.focus();
    throw Error(t("请填写问题和材料。", "Supply both the question and source."));
  }
  return out;
}
function save(name, data, mime) {
  const binary = atob(data);
  const body = Uint8Array.from(binary, (c) => c.charCodeAt(0));
  const a = newElement("a");
  const url = URL.createObjectURL(new Blob([body], { type: mime }));
  a.download = name;
  a.href = url;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}
function contents(key, i) {
  const source = key === "q" ? active.question : active.page;
  const where = i + (key === "r" ? active.result.start : 0);
  return { blob: source.pictures[source.order[where]], at: where, can: key !== "q" };
}
function focusCell(key, i, seek = false) {
  if (!active) return;
  const s = contents(key, i);
  const old = focusMark;
  if (old) {
    const prev = el(old.key).children[old.i];
    if (prev) {
      prev.classList.remove("current");
      prev.tabIndex = -1;
    }
  }
  const root = el(key);
  const button = root.children[i];
  root.querySelectorAll("[tabindex='0']").forEach((n) => (n.tabIndex = -1));
  button.tabIndex = 0;
  button.classList.add("current");
  if (seek) button.focus();
  if (old && old.key !== key && el(old.key).children.length) el(old.key).children[old.i].tabIndex = 0;
  focusMark = { key, i, ...s };
  el("lens").hidden = false;
  el("replace").hidden = !s.can;
  el("index").textContent = (s.can ? t("原文", "Source") : t("问题", "Question")) + " · " + (s.at + 1);
  const zoom = el("zoom");
  zoom.alt = el("index").textContent;
  zoom.onload = () =>
    (el("dimensions").textContent = zoom.naturalWidth + " × " + zoom.naturalHeight + " px");
  zoom.src = uri(s.blob);
}
function strip(key, label, n) {
  const node = el(key);
  node.setAttribute("aria-label", label);
  node.replaceChildren();
  for (let i = 0; i < n; i++) {
    const s = contents(key, i);
    const isChosen = key === "p" && active.result.start <= i && i < active.result.stop;
    const mark = newElement("img");
    mark.alt = "";
    mark.src = uri(s.blob);
    const b = makeButton("", () => focusCell(key, i), isChosen ? "selected" : "");
    b.setAttribute("aria-label", label + " " + (i + 1) + (isChosen ? t("，已选", ", selected") : ""));
    b.tabIndex = i === 0 ? 0 : -1;
    b.append(mark);
    b.onkeydown = (e) => {
      let j;
      switch (e.key) {
        case "ArrowLeft":
          j = i - 1;
          break;
        case "ArrowRight":
          j = i + 1;
          break;
        case "Home":
          j = 0;
          break;
        case "End":
          j = n - 1;
          break;
        default:
          return;
      }
      e.preventDefault();
      focusCell(key, Math.max(0, Math.min(n - 1, j)), true);
    };
    node.append(b);
  }
}
function show(x, edit) {
  active = x;
  patch = edit;
  focusMark = null;
  const r = x.result;
  el("empty").hidden = true;
  el("chosen").hidden = false;
  el("sourcecard").hidden = false;
  el("original").hidden = !patch;
  strip("p", t("材料", "Source"), x.page.order.length);
  strip("q", t("问题", "Question"), x.question.order.length);
  strip("r", t("选中", "Selected"), r.stop - r.start);
  el("time").textContent = clock.format(x.seconds.read * 1000) + " ms · " + t("推理", "reader");
  el("bounds").textContent = x.page.order.length + t(" 格", " marks") + " · " + x.page.ink.slice(0, 8);
  const count = r.stop - r.start;
  const numbers = count === 1 ? String(r.stop) : r.start + 1 + "–" + r.stop;
  const origin = t("原文第 " + numbers + " 格", "Source " + numbers);
  const note = !x.projection
    ? t("仅显示原图", "Only source pictures shown")
    : x.projection.text === null
      ? t("含未标注的图像", "Includes untranscribed pictures")
      : t("文字来自输入的原始拼写", "Spelling from the input");
  el("wording").textContent = x.projection?.text ?? "";
  el("origin").textContent = origin + " · " + note;
  el("axes").textContent = x.axes
    .filter((a) => a.mode)
    .map((a) => [a.mode, a.stop - a.start + t(" 格", " marks")].join(" · "))
    .join(" / ");
  const facts = el("facts");
  facts.replaceChildren();
  function fact(key, val) {
    facts.append(newElement("dt", key), newElement("dd", String(val)));
  }
  const score = (n) => (n == null ? "—" : n.toPrecision(5));
  fact(t("区间", "Interval"), "[" + r.start + ", " + r.stop + ")");
  fact(t("首选", "Best"), score(r.probability));
  fact(t("次选", "Next"), score(r.second));
  fact(t("位置编码", "Position bytes"), atob(r.address).length + " B");
  fact(t("附图", "Attached images"), r.packet.bank);
  fact(t("本地识别码", "Reader weights"), x.model.slice(0, 12));
  fact(t("所选原图", "Selected ink"), r.ink);
  if (x.projection?.native_ids != null)
    fact(t("本地词元", "Native IDs"), x.projection.native_ids.join(" "));
  if (x.projection?.origins?.some((o) => o.pieces))
    fact(t("输入词元重叠", "Input piece ranges"), JSON.stringify(x.projection.origins));
  const stages = [
    [t("输入", "Input"), "inputs"],
    [t("载入", "Restore"), "restore"],
    [t("推理", "Reader"), "read"],
    [t("输出", "Output"), "exports"],
  ];
  for (const [name, k] of stages) fact(name, clock.format(x.seconds[k] * 1000) + " ms");
  const list = el("downloads");
  list.replaceChildren();
  function file(title, name, bytes, mime) {
    list.append(makeButton(title, () => save(name, bytes, mime)));
  }
  file("EQG", "answer.eqg", r.packet.eqg, "application/octet-stream");
  file("HTML", "answer.html", r.sheet, "text/html");
  file("EDGE", "answer.edge", r.address, "application/octet-stream");
  r.frames.forEach((b, i) =>
    file(
      "PNG" + (r.frames.length === 1 ? "" : " " + (i + 1)),
      "answer-" + (i + 1) + ".png",
      b,
      "image/png",
    ),
  );
  focusCell("r", 0);
  const band = el("p");
  const first = band.children[r.start].getBoundingClientRect();
  const last = band.children[r.stop - 1].getBoundingClientRect();
  const bounds = band.getBoundingClientRect();
  if (first.top < bounds.top || last.bottom > bounds.bottom) {
    band.scrollTop +=
      first.top - bounds.top - Math.max(6, (band.clientHeight - (last.bottom - first.top)) / 2);
  }
  if (window.innerWidth < 790) el("answer").scrollIntoView({ block: "start" });
}
el("save").onclick = () => {
  if (focusMark) save("cell-" + (focusMark.at + 1) + ".png", focusMark.blob, "image/png");
};
el("paste").onclick = () => {
  if (!focusMark) return;
  try {
    add(form.page, {
      kind: "mark",
      fixed: true,
      data: focusMark.blob,
      at: form.page.box.value.length,
      name: markName,
    });
  } catch (e) {
    message(e.message);
  }
};
el("original").onclick = () => {
  if (active) run(null);
};
el("substitute").onchange = async (event) => {
  const f = event.target.files[0];
  event.target.value = "";
  const s = focusMark,
    old = active;
  if (!s?.can || !f || !old || locked) return;
  try {
    const data = await asFile(f);
    if (active !== old) throw Error(t("原文已改变。", "Source changed."));
    await run({ bind: old.initial, at: s.at, mark: data });
  } catch (e) {
    message(e.message);
  }
};
async function run(edit) {
  if (locked) return;
  const turn = ++request;
  locked = true;
  el("submit").disabled = el("names").disabled = true;
  message(t("正在读图…", "Reading…"));
  try {
    const obj = {
      op: "excerpt",
      question: parts(form.question),
      page: parts(form.page),
      projection: el("names").checked,
    };
    if (edit) obj.edit = edit;
    const res = await fetch("/api/glyph", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(obj),
    });
    const body = (await res.text()).trim();
    if (turn !== request) return;
    const x = JSON.parse(body);
    if (!res.ok || x.error || x.event !== "excerpt")
      throw Error(x.error || t("无法完成。", "Unable to complete the request."));
    show(x, edit);
    message("");
  } catch (e) {
    if (turn === request) message(e.message);
  } finally {
    el("submit").disabled = el("names").disabled = false;
    locked = false;
  }
}
el("names").onchange = () => {
  if (active) run(patch);
};
el("ask").onsubmit = (e) => {
  e.preventDefault();
  run(patch);
};
fill(false);
