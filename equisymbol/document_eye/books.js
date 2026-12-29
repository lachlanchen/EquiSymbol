"use strict";
const $ = (id) => document.getElementById(id);
const node = (name, text, cls) => {
  const el = document.createElement(name);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
const labels = {
  library: "书架",
  desk: "阅读台",
  title: "向藏书提问",
  clear: "清空",
  within: "范围",
  input: "问题",
  text: "文字",
  file: "图像或字形流",
  ids: "词元编号",
  action: "找到后",
  submit: "查找页面",
  browse: "浏览藏书",
  home: "全部图书",
  results: "搜索结果",
  page: "页码",
  overlay: "显示选区",
  zoom: "放大",
  answer: "回答",
  read: "阅读本页",
  save: "保存阅读记录",
  close: "关闭",
  private: "图书和问题仅在本机处理。",
  caution: "请对照原书核实回答。",
};
const english = Object.fromEntries(
  [...document.querySelectorAll("[data-i]")].map((e) => [e.dataset.i, e.textContent]),
);
let zh = navigator.language.toLowerCase().startsWith("zh");
const t = (en, cn) => (zh ? cn : en);
const modeName = (key) =>
  ({
    wide: t("Read full page", "阅读整页"),
    guided: t("Focus on lines", "聚焦相关行"),
    extract: t("Select source marks", "提取原字形"),
    whole: t("Read reduced page", "阅读缩略页"),
    search: t("List matches", "只列出结果"),
    compare: t("Compare two views", "对照两种读法"),
  })[key];
let meta = null,
  results = null,
  current = null,
  image = null,
  response = null,
  active = false,
  attached = null;
let accent = [],
  urls = [];
function modes() {
  return ["wide", "guided", "extract", "compare", "whole", "search"].filter(
    (k) => k === "search" || meta.reader.modes.includes(k),
  );
}
function querySettings(next = false) {
  const file = $("kind").value === "file";
  $("query").hidden = file;
  $("query").required = !file;
  $("fileBox").hidden = !file;
  $("fileName").textContent = attached?.name || t("Choose an image or .eqg", "选择图像或 .eqg 文件");
  $("query").placeholder =
    $("kind").value === "ids"
      ? t("Space-separated native token IDs", "原生词元编号，用空格隔开")
      : t("A word, a character or a question", "输入单词、汉字或问题");
  $("query").setAttribute("aria-label", t("Question", "问题"));
  if (next && !file) $("query").focus();
}
function language() {
  document.documentElement.lang = zh ? "zh-Hans" : "en";
  document.title = t("Library", "书架") + " · EquiSymbol";
  $("language").textContent = t("中文", "English");
  $("language").lang = t("zh", "en");
  for (const e of document.querySelectorAll("[data-i]"))
    e.textContent = (zh ? labels : english)[e.dataset.i];
  for (const [key, en, cn] of [
    ["prev", "Previous page", "上一页"],
    ["next", "Next page", "下一页"],
    ["picture", "Page preview", "原页预览"],
  ]) {
    $(key).setAttribute("aria-label", t(en, cn));
  }
  querySettings();
  if (!meta) return;
  const n = meta.volumes.length,
    p = meta.pages.toLocaleString();
  $("device").textContent = meta.reader.writer
    ? t("Local · GPU", "本机 · GPU")
    : t("Local · CPU", "本机 · CPU");
  $("stat").textContent = t(n + " books · " + p + " pages", n + " 本书 · " + p + " 页");
  const choice = $("mode").value,
    b = $("book").value;
  $("mode").replaceChildren(...modes().map((k) => new Option(modeName(k), k)));
  if (modes().includes(choice)) $("mode").value = choice;
  $("book").replaceChildren(
    new Option(t("All books", "所有图书"), ""),
    ...meta.volumes.map((d) => new Option(d.name, d.name)),
  );
  $("book").value = b;
  $("library").replaceChildren();
  for (const d of meta.volumes) {
    const a = node("button", undefined, "book"),
      image = node("img"),
      div = node("span", undefined, "cover");
    image.src = "data:image/jpeg;base64," + d.cover;
    image.alt = "";
    div.append(image);
    a.append(
      div,
      node("b", d.name),
      node("small", d.pages + t(d.pages === 1 ? " page" : " pages", " 页")),
    );
    a.onclick = () =>
      work(async () => {
        results = null;
        $("book").value = d.name;
        await show(d.name, 1);
      });
    $("library").append(a);
  }
  if (current) {
    list();
    report();
  }
  update();
}
function update() {
  if (active || !meta) return;
  $("inputs").disabled = false;
  $("status").textContent = results
    ? t(
        "First " +
          results.results.length +
          " of " +
          results.pages +
          " pages · " +
          (results.elapsed * 1000).toFixed(0) +
          " ms for search",
        "已检索 " +
          results.pages +
          " 页，显示前 " +
          results.results.length +
          " 页 · 检索耗时 " +
          (results.elapsed * 1000).toFixed(0) +
          " 毫秒",
      ) +
      (results.ties > 1
        ? t(" · " + results.ties + " tied at the top", " · " + results.ties + " 页并列第一")
        : "")
    : response
      ? t(
          "Check the answer against this page. Select an image to enlarge it.",
          "请对照原页核实回答。点击图像可以放大。",
        )
      : current
        ? t("Enter a question and choose Read this page.", "输入问题后，可点击“阅读本页”。")
        : t(
            "Type a question, or paste an image. No upload to a remote server.",
            "可输入文字或粘贴问题截图，无需上传到远程服务器。",
          );
  $("read").disabled = !current;
  $("prev").disabled = !current || current.page === 1;
  $("next").disabled = !current || current.page === current.pages;
}
function fail(why) {
  $("error").hidden = false;
  $("error").textContent = why;
}
async function send(library, payload = {}) {
  const r = await fetch("/read", {
    method: "POST",
    body: JSON.stringify({ library, ...payload }),
    headers: { "Content-Type": "application/json" },
    cache: "no-store",
    credentials: "omit",
  });
  if (!r.ok) {
    if (r.status === 409)
      throw Error(t("The reader is busy in another tab.", "另一标签页正在使用模型。"));
    if (r.status === 400 || r.status === 413)
      throw Error(
        t(
          "Check the page number and question. Use up to 96 marks or a shorter image.",
          "请检查页码和问题，使用不超过 96 个字形的文字或更短的截图。",
        ),
      );
    if (r.status === 422) throw Error(t("Page verification failed.", "原页校验失败。"));
    throw Error(t("The local reader could not finish this request.", "本机模型未能完成请求。"));
  }
  return r.json();
}
async function work(run) {
  if (active) return;
  active = true;
  $("error").hidden = true;
  $("inputs").disabled = true;
  $("status").textContent = t("Reading…", "正在阅读…");
  document.body.classList.add("pending");
  for (const k of ["language", "prev", "next", "number", "clear", "read", "homeBtn"])
    $(k).disabled = true;
  try {
    await run();
  } catch (error) {
    fail(
      error instanceof TypeError
        ? t("Could not reach the local reader. Check the terminal.", "无法连接本机阅读器，请检查终端。")
        : error.message,
    );
  } finally {
    active = false;
    document.body.classList.remove("pending");
    for (const k of ["language", "prev", "next", "number", "clear", "homeBtn"]) $(k).disabled = false;
    if (!meta) $("status").textContent = "";
    update();
  }
}
function free() {
  for (const url of urls) URL.revokeObjectURL(url);
  urls = [];
  accent = [];
  $("answer").replaceChildren();
  $("details").onclick = null;
  $("downloads").hidden = true;
  $("marks").checked = false;
  $("marks").disabled = true;
}
function reset() {
  free();
  $("list").replaceChildren();
  $("workspace").hidden = true;
  $("home").hidden = !meta;
  $("error").hidden = true;
  $("save").removeAttribute("href");
  $("large").removeAttribute("src");
  $("picture").width = 1;
  $("picture").height = 1;
  document.body.classList.remove("reading");
  current = null;
  response = null;
  results = null;
  image = null;
  update();
}
function clear() {
  reset();
  attached = null;
  $("file").value = "";
  $("query").value = "";
  $("kind").value = "text";
  $("book").value = "";
  querySettings(true);
}
function list() {
  const area = $("list");
  area.replaceChildren();
  if (!results) {
    $("choices").querySelector("h2").textContent = t("In this book", "本书");
    area.append(node("p", current.name, "meta"));
    return;
  }
  $("choices").querySelector("h2").textContent = t("Results", "搜索结果");
  for (const v of results.results) {
    const button = node("button"),
      title = node("b", v.book);
    title.append(node("small", t("Page " + v.page, "第 " + v.page + " 页")));
    button.append(node("span", String(v.rank).padStart(2, "0"), "n"), title);
    button.setAttribute("aria-current", String(v.book === current.name && v.page === current.page));
    button.onclick = () => work(() => show(v.book, v.page));
    area.append(button);
  }
}
function draw() {
  if (!current || !image) return;
  const canvas = $("picture");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const g = canvas.getContext("2d");
  g.drawImage(image, 0, 0);
  if ($("marks").checked) {
    g.fillStyle = "rgba(252,199,49,.30)";
    g.strokeStyle = "rgba(163,83,12,.78)";
    g.lineWidth = Math.max(1, image.naturalWidth / 1300);
    for (const box of accent) {
      const [x, y, r, b] = box;
      g.fillRect(x, y, r - x, b - y);
      g.strokeRect(x, y, r - x, b - y);
    }
  }
}
async function show(book, page) {
  const next = await send("image", { book, page });
  if (next.name !== book || next.page !== page) throw Error(t("Page mismatch", "页码不符"));
  const raw = new Image();
  raw.src = "data:image/png;base64," + next.png;
  await raw.decode();
  if (raw.naturalWidth !== next.width || raw.naturalHeight !== next.height)
    throw Error(t("Page size changed", "页面大小不符"));
  image = raw;
  current = next;
  response = null;
  document.body.classList.add("reading");
  $("name").textContent = book;
  $("number").value = page;
  $("number").max = next.pages;
  $("count").textContent = "/ " + next.pages;
  $("save").href = raw.src;
  $("save").download = "page-" + page + ".png";
  $("home").hidden = true;
  $("workspace").hidden = false;
  list();
  report();
  draw();
}
function zoom(src, name) {
  $("large").src = src;
  $("large").alt = name;
  $("enlarged").textContent = name;
  $("viewer").showModal();
  $("enlargement").scrollTo(0, 0);
}
function pageZoom() {
  if (current) zoom($("picture").toDataURL(), current.name + " · " + current.page);
}
$("zoom").onclick = $("picture").onclick = pageZoom;
$("picture").onkeydown = (e) => {
  if (["Enter", " "].includes(e.key)) {
    e.preventDefault();
    pageZoom();
  }
};
$("close").onclick = $("large").onclick = () => $("viewer").close();
$("viewer").onclose = () => $("large").removeAttribute("src");
$("marks").onchange = draw;
function photo(dst, key, title) {
  const data = response.files[key];
  if (!data) return;
  const img = node("img");
  img.src = "data:image/png;base64," + data;
  img.alt = title;
  img.title = title;
  img.tabIndex = 0;
  img.onclick = () => zoom(img.src, title);
  img.onkeydown = (e) => {
    if (["Enter", " "].includes(e.key)) {
      e.preventDefault();
      img.click();
    }
  };
  dst.append(img);
}
function link(key, title) {
  const a = node("a", title);
  a.href = "data:application/octet-stream;base64," + response.files[key];
  a.download = key;
  return a;
}
function group(label) {
  const box = node("details");
  box.append(node("summary", label));
  return box;
}
function report() {
  free();
  const root = $("answer");
  if (!response) {
    root.append(
      node(
        "p",
        t(
          "Check this page and select Read this page to ask a question about it.",
          "核对页面，点击“阅读本页”即可就本页内容提问。",
        ),
        "meta",
      ),
    );
    draw();
    return;
  }
  const r = response.record,
    e = r.evidence,
    files = response.files;
  const caption = node(
    "p",
    current.name +
      " · " +
      t("p. ", "第 ") +
      current.page +
      t("", " 页") +
      " · " +
      r.book.elapsed.toFixed(2) +
      " s",
    "meta",
  );
  root.append(caption);
  const written = Object.entries(r.written);
  for (const [key, w] of written) {
    const section = node("section"),
      a = w.answer;
    section.append(node("h3", modeName(key)));
    if (!a.valid || !["stop", "close"].includes(a.stop)) {
      section.append(
        node("p", t("Incomplete reply. Check the page.", "回答不完整，请核对原文。"), "warn"),
      );
    }
    photo(section, key + "-written.png", t("Written glyphs", "输出字形"));
    if (a.text) section.append(node("p", a.text, "output"));
    const links = node("div", undefined, "links");
    links.append(
      link(key + "-written.eqg", t("Save glyphs", "保存字形")),
      link(key + "-written.png", t("Save image", "保存图像")),
    );
    section.append(links);
    const evidence = group(t("Inspect this view", "查看模型看到的图像"));
    photo(evidence, key + "-view.png", modeName(key));
    if (files[key + "-marks.png"]) {
      photo(evidence, key + "-marks.png", t("Proposed matches", "可能匹配的字形"));
      photo(evidence, key + "-matches.png", t("Locations on the page", "原文位置"));
      evidence.append(
        node(
          "p",
          t("A matching shape can occur in a wrong answer.", "字形匹配不代表回答正确。"),
          "meta",
        ),
      );
    }
    section.append(evidence);
    root.append(section);
  }
  const selection = written.length
    ? group(t("Source marks selected independently", "独立提取的原页字形"))
    : node("section");
  if (!written.length) selection.append(node("h3", modeName("extract")));
  if (files["answer.png"]) {
    photo(selection, "answer.png", t("Source marks", "原页字形"));
    selection.append(
      node("p", t("Optical reading, subject to errors", "光学转写，可能有误"), "meta"),
      node("p", e.readback, "output"),
      link("answer.eqg", t("Save source glyphs", "保存原始字形")),
    );
  } else selection.append(node("p", t("No marks selected.", "未选中字形。"), "meta"));
  if (e.source.clipped)
    selection.append(
      node("p", t("The reader reached its page limit.", "本页超出最大识别范围。"), "warn"),
    );
  root.append(selection);
  const original = group(t("Question and full glyph stream", "问题与整页字形流"));
  photo(original, "question.png", t("Pictured question", "问题图像"));
  const links = node("div", undefined, "links");
  for (const key of ["question.eqg", "source.eqg", "selection.png"]) {
    if (files[key]) links.append(link(key, key));
  }
  original.append(links);
  root.append(original);
  accent = e.boxes;
  $("marks").disabled = !accent.length;
  $("marks").checked = !!accent.length;
  if (accent.length)
    root.append(
      node(
        "p",
        t(
          "Highlights show the small reader’s selection. It can differ from the written reply.",
          "高亮来自小模型独立选取的原文字形，可能与回答不同。",
        ),
        "meta",
      ),
    );
  $("downloads").hidden = false;
  const addr = URL.createObjectURL(
    new Blob([JSON.stringify(r, null, 2)], { type: "application/json" }),
  );
  urls.push(addr);
  $("details").onclick = () => {
    const a = node("a");
    a.href = addr;
    a.download = "reading.json";
    a.click();
  };
  draw();
}
function fileData(f) {
  return new Promise((ok, bad) => {
    const io = new FileReader();
    io.onload = () => ok(io.result.split(",")[1]);
    io.onerror = () => bad(Error(t("Unable to read the file.", "无法读取文件。")));
    io.readAsDataURL(f);
  });
}
async function question() {
  const kind = $("kind").value;
  if (kind === "file") {
    if (!attached || !attached.size || attached.size > 32 * 2 ** 20)
      throw Error(
        t("Choose an image or EQG file up to 32 MiB.", "请选择不超过 32 MiB 的图像或 EQG 文件。"),
      );
    return { kind: /\.eqg$/i.test(attached.name) ? "eqg" : "photo", value: await fileData(attached) };
  }
  const text = $("query").value.trim();
  if (!text) throw Error(t("Enter your question first.", "请先输入问题。"));
  if (kind === "ids") {
    const tokens = text.split(/[\s,]+/);
    if (!tokens.every((x) => /^\d+$/.test(x)))
      throw Error(t("Enter whole token IDs separated by spaces.", "请输入以空格分隔的词元编号。"));
    return { kind, value: tokens.map(Number) };
  }
  if ([...text].length > 96) throw Error(t("Use up to 96 characters.", "请输入不超过 96 个字符。"));
  return { kind, value: text };
}
async function answer(q, match = false) {
  response = null;
  report();
  $("status").textContent = t("Reading page ", "正在阅读第 ") + current.page + "…";
  const mode = $("mode").value;
  const actual = mode === "search" ? modes()[0] : mode;
  const data = await send("answer", {
    book: current.name,
    page: current.page,
    mode: actual,
    question: q,
  });
  const r = data.record;
  if (
    r.book.rgb !== current.source ||
    r.book.name !== current.name ||
    r.book.page !== current.page ||
    (match && r.evidence.question.rgb !== results.query)
  ) {
    throw Error(
      t("The page or question changed. Run the search again.", "页面或问题已改变，请重新检索。"),
    );
  }
  response = data;
  report();
}
$("form").onsubmit = (event) => {
  event.preventDefault();
  work(async () => {
    const q = await question();
    reset();
    $("status").textContent = t("Comparing page images…", "正在匹配原页图像…");
    const r = await send("search", { book: $("book").value || null, question: q });
    results = r;
    const first = r.results[0];
    await show(first.book, first.page);
    if (current.source !== first.rgb) throw Error(t("Index mismatch", "索引校验失败"));
    if (!r.matches) {
      fail(
        t(
          "No matching shapes. Try another question or open a page by number.",
          "未识别到相符的字形。请尝试其他问题，或直接输入页码。",
        ),
      );
    } else if ($("mode").value !== "search") await answer(q, true);
  });
};
$("read").onclick = () => work(async () => answer(await question()));
$("clear").onclick = clear;
$("homeBtn").onclick = () => {
  reset();
  $("book").value = "";
};
$("language").onclick = () => {
  zh = !zh;
  language();
};
$("prev").onclick = () => work(() => show(current.name, current.page - 1));
$("next").onclick = () => work(() => show(current.name, current.page + 1));
$("turn").onsubmit = (e) => {
  e.preventDefault();
  work(async () => {
    try {
      await show(current.name, Number($("number").value));
    } finally {
      $("number").value = current.page;
    }
  });
};
function changed() {
  if (response) {
    response = null;
    report();
  }
  $("error").hidden = true;
  if (results) {
    results = null;
    if (current) list();
  }
  update();
}
$("book").onchange = () => reset();
$("query").oninput = changed;
$("kind").onchange = () => {
  changed();
  querySettings(true);
};
function attach(file) {
  if (active) return;
  attached = file;
  $("kind").value = "file";
  changed();
  querySettings();
}
$("file").onchange = (e) => {
  if (e.target.files[0]) attach(e.target.files[0]);
};
document.addEventListener("dragover", (e) => {
  e.preventDefault();
});
document.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files[0]) attach(e.dataTransfer.files[0]);
});
document.addEventListener("paste", (e) => {
  const f = e.clipboardData?.files[0];
  if (f) {
    e.preventDefault();
    attach(f);
  }
});
document.addEventListener("keydown", (e) => {
  if (
    e.key === "/" &&
    !e.ctrlKey &&
    !e.metaKey &&
    !e.altKey &&
    !["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName) &&
    !active &&
    !$("viewer").open
  ) {
    e.preventDefault();
    $("query").focus();
  }
});
work(async () => {
  meta = await send("contents");
  language();
  $("home").hidden = false;
});
