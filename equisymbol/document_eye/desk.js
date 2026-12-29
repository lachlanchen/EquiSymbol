"use strict";
const $ = (id) => document.getElementById(id);
const make = (tag, text, cls) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
const zh = {
  title: "阅读台",
  headline: "读图问答",
  reset: "全部清除",
  page: "资料",
  q: "问题",
  file: "图像或字形流",
  document: "PDF、图像或字形流",
  text: "文字",
  ids: "原生词元编号",
  none: "不附资料",
  drop: "选择、拖入或粘贴页面",
  reuse: "在内存中保留这份资料两分钟，方便继续提问",
  mode: "阅读方式",
  action: "阅读",
  waiting: "在这里查看阅读结果",
  note: "打开标注图核对原文。保存字形流即可再次使用选中的笔画。",
  close: "关闭",
  local: "在本机处理 · 不上传至云端",
};
let cn = navigator.language.toLowerCase().startsWith("zh");
let system = null,
  previous = null,
  prefs = {},
  picture = null,
  running = false,
  fresh = false;
let custom = { page: null, question: null },
  links = new Set();
const tr = (a, b) => (cn ? b : a);
const format = () => $("pageType").value;
const reading = () => $("mode").value;
const options = () => ({
  extract: [
    tr("Source marks", "摘取原文"),
    tr(
      "The small reader selects marks in order. Its spelling is a rough estimate. Check the original strokes.",
      "小模型按顺序选择字形。转写可能有误，请核对原始笔画。",
    ),
  ],
  wide: [
    tr("Full page", "整页细读"),
    tr(
      "Use the higher-resolution page for a short written answer. The highlighted marks come from a separate reading.",
      "用高分辨率整页作答。标注来自小模型的独立阅读。",
    ),
  ],
  guided: [
    tr("Selected regions", "分区阅读"),
    tr(
      "Let the small reader choose which areas to show to the writer. Some context can be lost.",
      "小模型选择需要放大阅读的区域。部分上下文可能丢失。",
    ),
  ],
  whole: [
    tr("Compact page", "整页速读"),
    tr(
      "Fit the whole page in a smaller view. Small print may disappear.",
      "缩小整页后作答。细小文字可能难以辨认。",
    ),
  ],
  compare: [
    tr("Compare views", "核对双视图"),
    tr(
      "Read the full page and selected regions separately. The same writer can make the same mistake twice.",
      "分别阅读整页和选区。同一模型可能重复同一个错误。",
    ),
  ],
  ask: [
    tr("Ask directly", "直接提问"),
    tr(
      "Ask the visual language model without a document. The answer is generated from the question alone.",
      "仅凭当前问题作答。模型生成的内容可能有误。",
    ),
  ],
  illustrate: [
    tr("Illustrated entry", "字源图例"),
    system?.shelf
      ? tr(
          "Consult the illustrated dictionary and local books. Some titles are absent.",
          "查询图解字典和本机书籍。部分条目尚未收录。",
        )
      : tr(
          "Consult the illustrated dictionary. A missing entry will be left blank.",
          "查询图解字典。未找到条目时不会编造图例。",
        ),
  ],
});
const original = {};
document.querySelectorAll("[data-t]").forEach((el) => {
  original[el.dataset.t] = el.textContent;
});
const prompts = () => ({
  page: tr("Paste the document text here", "在此粘贴资料原文"),
  question: tr("Type your question here", "请输入你的问题"),
  ids: tr("Native token IDs, separated by spaces", "输入原生词元编号，以空格分隔"),
  file: tr("Choose or paste a question image or EQG", "选择或粘贴问题图片或字形流"),
});

function heading() {
  $("device").textContent = system?.writer
    ? tr("Local GPU", "本机 GPU")
    : tr("Local CPU", "本机 CPU");
  $("release").textContent = system
    ? (system.eye.parameters / 1e6).toFixed(1) +
      "M · " +
      system.eye.release.slice(0, 10) +
      (system.writer ? " + " + system.writer.backbone : "")
    : "";
  document.querySelector('[data-t="headline"]').textContent =
    format() === "none"
      ? tr("Ask the reader", "向模型提问")
      : tr(original.headline, zh.headline);
  $("legend").textContent =
    format() === "none"
      ? tr(
          "Type, paste an image or reuse a glyph stream. Each question starts a fresh reading.",
          "输入文字、粘贴图片或使用字形流。每次提问都是全新的阅读。",
        )
      : tr(
          "Use the whole page. The reader finds the marks and returns the original strokes beside its reading.",
          "直接使用完整页面。阅读器自动定位字形，并保留原始笔画供核对。",
        );
}
function layout() {
  if (!system) return;
  heading();
  const alone = format() === "none";
  const current = reading();
  const names = system.modes.filter((k) => ["ask", "illustrate"].includes(k) === alone);
  $("mode").replaceChildren(...names.map((k) => new Option(options()[k][0], k)));
  $("mode").value = names.includes(current)
    ? current
    : prefs[alone] || (!alone && names.includes("wide") ? "wide" : names[0]);
  $("pageBox").hidden = alone;
  $("drop").hidden = format() !== "file";
  $("pageInput").hidden = alone || format() === "file";
  $("pageInput").required = !$("pageInput").hidden;
  $("reuseBox").hidden = $("drop").hidden || custom.page?.name.toLowerCase().endsWith(".eqg");
  $("questionInput").hidden = $("questionType").value === "file";
  $("questionInput").required = !$("questionInput").hidden;
  $("qDrop").hidden = !$("questionInput").hidden;
  for (const side of ["page", "question"]) {
    $(side + "Input").placeholder = prompts()[$(side + "Type").value === "ids" ? "ids" : side];
  }
  $("questionName").textContent = custom.question?.name || prompts().file;
  const pdf = format() === "file" && custom.page?.name.toLowerCase().endsWith(".pdf");
  $("explain").textContent = options()[reading()][1] + (pdf ? tr(
    " Use a trusted, unlocked PDF up to 256 MiB and 2,048 pages. The first visual pass can take several minutes.",
    " 请选择可信、无密码的 PDF，大小不超过 256 MiB，页数不超过 2,048 页。首次扫描全书可能需要几分钟。",
  ) : "");
  $("action").textContent = running
    ? tr("Reading…", "阅读中…")
    : alone
      ? tr("Ask", "提问")
      : tr("Read", "阅读");
}
function language() {
  document.documentElement.lang = cn ? "zh" : "en";
  document.title = tr("Reading desk", "阅读台") + " · EquiSymbol";
  $("language").textContent = cn ? "English" : "中文";
  $("language").lang = cn ? "en" : "zh";
  document.querySelectorAll("[data-t]").forEach((e) => {
    const k = e.dataset.t;
    e.textContent = cn ? zh[k] : original[k];
  });
  for (const key of ["page", "question"]) {
    const title = key === "page" ? tr("Document", "资料") : tr("Question", "问题");
    $(key + "Type").setAttribute("aria-label", title + tr(" format", "格式"));
    $(key + "Input").setAttribute("aria-label", title);
  }
  layout();
  if (previous) render(previous);
}
function error(kind) {
  const msg = {
    size: tr(
      "Choose up to 256 MiB for a PDF or 32 MiB for an image or glyph stream.",
      "PDF 上限为 256 MiB，图像或字形流上限为 32 MiB。",
    ),
    offline: tr(
      "Could not reach the local reader. Check the running program.",
      "无法连接本机阅读器，请检查程序。",
    ),
    busy: tr(
      "The reader is busy. Try again after the current reading.",
      "阅读器正在处理上一条请求，请稍后重试。",
    ),
    input: tr(
      "Check the file and question. For a page use up to 8,192 marks or a 64 MP image and ask in at most 96 marks. For an unprinted character, try a picture.",
      "请检查格式和问题。页面最多 8192 个字形或 6400 万像素，问题最多 96 个字形。无法显示的字可使用图片。",
    ),
    ids: tr("Enter nonnegative integers separated by spaces.", "请输入以空格分隔的非负整数。"),
    missing: tr(
      "Choose a document or select No document. Include a question.",
      "请选择资料（或不附资料），并提供问题。",
    ),
    verify: tr(
      "The saved marks did not match their source. No reading was returned.",
      "保存的字形和原图不同，未返回结果。",
    ),
    reader: tr(
      "Reading failed. Check the input and available memory.",
      "阅读失败，请检查输入和可用内存。",
    ),
  };
  $("warn").hidden = !kind;
  $("warn").textContent = kind ? msg[kind] || msg.reader : "";
}
function receive(side, file) {
  if (!file || running) return;
  clearOutputs();
  error(null);
  const eqg = file.name.toLowerCase().endsWith(".eqg");
  const pdf = side === "page" && file.name.toLowerCase().endsWith(".pdf");
  if (!file.size || file.size > (pdf ? 256 : 32) * 1024 * 1024) {
    error("size");
    return;
  }
  if (!eqg && !pdf && !["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
    error("input");
    return;
  }
  if (side === "page") {
    if (picture) URL.revokeObjectURL(picture);
    picture = eqg || pdf ? null : URL.createObjectURL(file);
    if (picture) $("preview").src = picture;
    else $("preview").removeAttribute("src");
    $("preview").hidden = !picture;
    $("invite").hidden = true;
    $("pageName").textContent = file.name;
    forget();
  }
  custom[side] = file;
  $(side + "Type").value = "file";
  layout();
}
async function payload(side) {
  const kind = $(side + "Type").value;
  if (kind === "none") return null;
  if (kind === "file") {
    const file = custom[side];
    if (!file) throw Error("missing");
    if (side === "page" && file.name.toLowerCase().endsWith(".pdf")) return file;
    const s = await new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(r.result);
      r.onerror = () => reject(Error("input"));
      r.readAsDataURL(file);
    });
    return {
      kind: file.name.toLowerCase().endsWith(".eqg") ? "eqg" : "photo",
      value: s.slice(s.indexOf(",") + 1),
    };
  }
  const str = $(side + "Input").value;
  if (!str.trim()) throw Error("missing");
  if (kind === "text") return { kind, value: str };
  if (!/^\d+(?:\s+\d+)*$/.test(str.trim())) throw Error("ids");
  return { kind, value: str.trim().split(/\s+/).map(Number) };
}
function clearOutputs() {
  previous = null;
  $("large").removeAttribute("src");
  for (const url of links) URL.revokeObjectURL(url);
  links.clear();
  $("results").replaceChildren();
  $("results").hidden = true;
  $("idle").hidden = false;
}
function dataUrl(blob) {
  const link = URL.createObjectURL(blob);
  links.add(link);
  return link;
}
function source(data, type) {
  const raw = atob(data),
    arr = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) arr[i] = raw.charCodeAt(i);
  return dataUrl(new Blob([arr], { type }));
}

function render(payload) {
  clearOutputs();
  previous = payload;
  const { record: r, files } = payload,
    root = $("results"),
    urls = new Map();
  $("idle").hidden = true;
  root.hidden = false;
  function url(key) {
    if (!urls.has(key))
      urls.set(
        key,
        source(files[key], key.endsWith(".png") ? "image/png" : "application/octet-stream"),
      );
    return urls.get(key);
  }
  function figure(container, key, title, kind = "crop") {
    if (!files[key]) return;
    const f = make("figure", undefined, kind),
      button = make("button"),
      img = make("img");
    button.type = "button";
    img.alt = title;
    img.src = url(key);
    button.title = tr("View original size", "查看原图");
    button.onclick = () => {
      $("large").src = img.src;
      $("large").alt = title;
      $("zoom").showModal();
    };
    button.append(img);
    f.append(button, make("figcaption", title));
    container.append(f);
  }
  function downloads(container, names) {
    const row = make("div", undefined, "actions");
    for (const [name, title] of Object.entries(names)) {
      if (!files[name]) continue;
      const a = make("a", title);
      a.download = name;
      a.href = url(name);
      row.append(a);
    }
    if (row.childNodes.length) container.append(row);
  }
  function label(container, title, tag) {
    const heading = make("div", undefined, "row");
    heading.append(make("h3", title));
    if (tag) heading.append(make("span", tag, "tag"));
    container.append(heading);
  }
  function section(title, tag) {
    const el = make("section");
    label(el, title, tag);
    root.append(el);
    return el;
  }
  function details(title) {
    const el = make("details");
    el.append(make("summary", title));
    root.append(el);
    return el;
  }
  function warning(el, msg) {
    el.append(make("p", msg, "message"));
  }
  function transcript(el, str) {
    if (str) el.append(make("p", str, "reading"));
  }
  const header = make("div", undefined, "row");
  header.append(
    make("h2", tr("Reading", "阅读结果")),
    make("span", payload.seconds.toFixed(2) + " s", "tag"),
  );
  root.append(header);
  if (r.volume) {
    const v = r.volume;
    const part = section(tr("Selected page", "定位到的页面"), v.selected + " / " + v.pages);
    const nearby = v.order.slice(1, 4).join(", ");
    if (nearby) part.append(make("p", tr("Also ranked highly · ", "其他候选页 · ") + nearby));
    if (!v.matches || v.ties > 1) warning(part, tr(
      "The page choice is uncertain. Check this page before using the answer.",
      "选页依据不足，请先核对原文。"
    ));
    if (v.clipped_pages) warning(part, tr(
      "Some pages exceeded the mark limit and were searched in part.",
      "部分页面的字形数量超出上限，检索仅涵盖部分内容。"
    ));
  }
  if (payload.observation_reused)
    root.append(
      make(
        "p",
        tr(
          "Page reused. The new question was read independently.",
          "复用已读页面，本轮问题独立作答。",
        ),
      ),
    );
  if (r.reply) {
    const part = section(options()[r.mode][0], r.reply.stop);
    if (!r.reply.present)
      warning(
        part,
        tr(
          "No answer was returned. The model may have missed the entry.",
          "没有返回答案，可能未找到条目。",
        ),
      );
    else {
      if (r.reply.stop === "cap")
        warning(
          part,
          tr(
            "Reached the writing limit. This answer is incomplete.",
            "达到书写上限，答案不完整。",
          ),
        );
      figure(part, "answer.png", tr("Model output · click to enlarge", "模型输出 · 点击放大"));
      transcript(part, r.reply.text);
      downloads(part, {
        "answer.eqg": tr("Save answer glyphs", "保存答案字形"),
        "answer.png": "PNG",
        "drawings.eqg": tr("Historical drawings", "历史字形"),
      });
      figure(part, "reference.png", tr("Illustrated source", "图例原文"), "view");
    }
  } else {
    if (r.evidence.source.clipped)
      warning(
        root,
        tr(
          "Some source marks exceeded the reader’s limit. Check the image.",
          "字形数量超过上限，部分原文未参与选区，请核对图片。",
        ),
      );
    if (r.mode === "compare") {
      const a = r.written.guided,
        b = r.written.wide;
      let same = Boolean(
        a.answer.valid &&
          b.answer.valid &&
          a.answer.text?.trim() &&
          a.answer.text === b.answer.text,
      );
      const changed = a.bands.score > 0 && a.view !== b.view;
      const title = !changed
        ? tr("No separate region view was available.", "未能形成独立选区。")
        : same
          ? tr(
              "The writer returned identical text on both views. Both answers can still be wrong.",
              "两次阅读得到相同文字，但仍可能有误。",
            )
          : tr(
              "The replies differ or are incomplete. Check both views against the source.",
              "两次回答不同或不完整，请对照原图核实。",
            );
      warning(root, title);
    }
    for (const [name, w] of Object.entries(r.written)) {
      const part = section(
        options()[name][0],
        w.page_positions + tr(" positions", " 个视觉位置"),
      );
      const a = w.answer;
      if (!a.valid)
        warning(
          part,
          tr("Unfinished output. Check the original page.", "输出不完整，请核对原图。"),
        );
      figure(
        part,
        name + "-written.png",
        tr("Written reply · click to enlarge", "模型书写 · 点击放大"),
      );
      transcript(part, a.text);
      downloads(part, {
        [name + "-written.eqg"]: tr("Save reply glyphs", "保存回答字形"),
        [name + "-written.png"]: "PNG",
      });
      if (w.trace) {
        const t = w.trace,
          count = t.sites.length,
          n = t.offsets.length;
        if (t.reason) {
          warning(
            part,
            tr("This reply could not be traced to the source.", "本次回答无法与原文对齐。"),
          );
        } else {
          const line =
            tr("Possible source matches", "可能对应的原字形") + " · " + count + " / " + n;
          part.append(make("p", line));
          if (t.missing.length) {
            const gap =
              t.missing
                .slice(0, 16)
                .map((n) => n + 1)
                .join(", ") + (t.missing.length > 16 ? " …" : "");
            warning(
              part,
              tr("No clear match for reply positions ", "下列回答字形的位置未找到清晰匹配 ") +
                gap,
            );
          }
          if (count) {
            const panel = details(tr("Check where the words appear", "核对回答对应的原文"));
            panel.append(
              make(
                "p",
                tr(
                  "Only the matched marks are shown. A spelling match alone does not confirm the answer.",
                  "仅展示匹配的字形。字形吻合不代表答案正确。",
                ),
              ),
            );
            figure(panel, name + "-marks.png", tr("Matched source marks", "匹配的原字形"));
            figure(
              panel,
              name + "-matches.png",
              tr("Locations proposed for this reply", "本次回答可能对应的位置"),
              "view",
            );
            downloads(panel, {
              [name + "-marks.eqg"]: tr("Save matched glyphs", "保存匹配的字形"),
              [name + "-matches.png"]: tr("Save locations", "保存标注图"),
            });
          }
        }
      }
      const d = details(tr("Page shown to the writer", "查看模型看到的画面"));
      figure(d, name + "-view.png", options()[name][0], "view");
      downloads(d, {
        [name + "-view.png"]: tr("Save view", "保存视图"),
        [name + "-decisions.eqg"]: tr("Decision stream", "决策字形流"),
      });
    }
    const e = r.evidence,
      part = section(
        tr("Selected source marks", "摘取的原始字形"),
        e.sites.length + " / " + e.source.sites,
      );
    if (r.mode !== "extract")
      part.append(
        make(
          "p",
          tr(
            "These marks were selected separately. They may disagree with the written reply.",
            "字形由小模型独立选取，可能与书写的回答不一致。",
          ),
        ),
      );
    if (e.sites.length) {
      figure(
        part,
        "answer.png",
        tr("Original marks in reading order", "按阅读顺序排列的原字形"),
      );
      part.append(make("p", tr("Approximate spelling", "转写估计") + " · " + e.readback));
      downloads(part, {
        "answer.eqg": tr("Save selected marks", "保存选中字形"),
        "answer.png": "PNG",
      });
    } else
      warning(
        part,
        e.stop === "no_marks"
          ? tr("No marks detected on this page.", "未在页面中检测到字形。")
          : tr("The reader did not select any marks.", "模型没有选出字形。"),
      );
    figure(
      part,
      "selection.png",
      tr("Source with selection · click to enlarge", "原文及选区 · 点击放大"),
      "view",
    );
    const d = details(tr("Source and question files", "资料和问题文件"));
    figure(d, "question.png", tr("Question seen by the reader", "阅读器看到的问题"));
    downloads(d, {
      "selection.png": tr("Save highlighted page", "保存标注图"),
      "source.eqg": tr("Page glyphs", "页面字形"),
      "question.eqg": tr("Question glyphs", "问题字形"),
      "question.png": tr("Question image", "问题图片"),
    });
  }
  const row = make("div", undefined, "actions"),
    link = make("a", tr("Download reading record", "下载阅读记录"));
  link.download = "reading.json";
  link.href = dataUrl(new Blob([JSON.stringify(r, null, 2)], { type: "application/json" }));
  row.append(link);
  root.append(row);
}

async function request(url, value, file = null) {
  let answer;
  let body = JSON.stringify(value);
  if (file) {
    const meta = new TextEncoder().encode(body);
    const header = new DataView(new ArrayBuffer(4));
    header.setUint32(0, meta.length);
    body = new Blob([header.buffer, meta, file]);
  }
  try {
    answer = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": file ? "application/octet-stream" : "application/json" },
      body,
      cache: "no-store",
    });
  } catch {
    throw Error("offline");
  }
  const data = await answer.json();
  if (!answer.ok) throw Error(data.error || "reader");
  return data;
}
function forget() {
  if (fresh) request("/forget", {}).catch(() => {});
  fresh = false;
}
function waiting(text) {
  $("waiting").textContent = text || tr(original.waiting, zh.waiting);
  $("note").hidden = !!text;
  $("output").setAttribute("aria-busy", String(!!text));
}
async function submit(event) {
  event.preventDefault();
  if (!system || running) return;
  error(null);
  clearOutputs();
  running = true;
  $("controls").disabled = $("reset").disabled = $("language").disabled = true;
  layout();
  const pdf = format() === "file" && custom.page?.name.toLowerCase().endsWith(".pdf");
  waiting(pdf ? tr("Searching the rendered pages…", "正在逐页检索…") : tr("Reading…", "阅读中…"));
  try {
    const [question, page] = await Promise.all([payload("question"), payload("page")]);
    const reuse = (pdf || page?.kind === "photo") && $("reuse").checked;
    fresh = reuse;
    render(
      pdf
        ? await request("/book", { question, mode: reading(), reuse }, page)
        : await request("/read", { question, page, mode: reading(), reuse }),
    );
    if (matchMedia("(max-width:790px)").matches) $("output").scrollIntoView({ block: "start" });
  } catch (e) {
    error(e.message);
  } finally {
    running = false;
    $("controls").disabled = $("reset").disabled = $("language").disabled = false;
    waiting(null);
    layout();
  }
}
$("reading").onsubmit = submit;
$("language").onclick = () => {
  cn = !cn;
  language();
};
$("mode").onchange = () => {
  prefs[format() === "none"] = reading();
  layout();
};
$("reuse").onchange = () => {
  if (!$("reuse").checked) forget();
};
$("reset").onclick = () => {
  forget();
  clearOutputs();
  error(null);
  $("reading").reset();
  prefs = {};
  custom = { page: null, question: null };
  if (picture) URL.revokeObjectURL(picture);
  picture = null;
  $("preview").removeAttribute("src");
  $("preview").hidden = true;
  $("invite").hidden = false;
  $("pageName").textContent = "PDF · PNG · JPEG · WebP · EQG";
  layout();
  $("questionInput").focus();
};
$("close").onclick = () => $("zoom").close();
$("zoom").onclick = (e) => {
  if (e.target === $("zoom")) $("zoom").close();
};
for (const side of ["page", "question"]) {
  const name = side + "Type";
  $(name).onchange = () => {
    clearOutputs();
    if (side === "page") forget();
    layout();
  };
  $(side + "File").onchange = (e) => {
    receive(side, e.target.files[0]);
    e.target.value = "";
  };
  const drop = $(side === "page" ? "drop" : "qDrop");
  drop.ondragover = (e) => {
    e.preventDefault();
    drop.classList.add("drag");
  };
  drop.ondragleave = () => drop.classList.remove("drag");
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove("drag");
    receive(side, e.dataTransfer.files[0]);
  };
  $(side + "Input").onkeydown = (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      $("reading").requestSubmit();
    }
  };
}
document.addEventListener("paste", (e) => {
  const file = e.clipboardData.files[0];
  if (!file || running || !system) return;
  e.preventDefault();
  const side =
    format() === "none" || $("qDrop").contains(e.target) || e.target === $("questionInput")
      ? "question"
      : "page";
  receive(side, file);
});
window.addEventListener("pagehide", forget);
language();
fetch("/model", { cache: "no-store" })
  .then((r) => r.json())
  .then((m) => {
    system = m;
    $("alone").hidden = $("alone").disabled = !m.writer;
    $("controls").disabled = false;
    layout();
  })
  .catch(() => error("offline"));
