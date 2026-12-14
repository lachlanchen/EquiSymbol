(() => {
  "use strict";
  const el = (id) => document.getElementById(id);
  const sample = {
    story: [
      "Who put the first photograph in the album?",
      "Ana took three photographs by the lake. Back at school, Tom put the first photograph in the album and Lee pinned the other two on the wall.",
    ],
    chinese: [
      "谁把第一张照片放进了相册？",
      "林老师在湖边拍了三张照片。回到学校以后，小周把第一张照片放进了相册，小李把另外两张贴在墙上。",
    ],
    orbit: ["What orbits the Earth?", "The Earth orbits the Sun. The Moon orbits the Earth."],
  };
  const demos = ["story", "chinese", "orbit"];
  const labels = { q: ["问题", "Question"], p: ["原文", "Passage"] };
  const kinds = {
    plain: ["文字", "Text"],
    native: ["词元 ID", "Token IDs"],
    utf8: ["UTF-8 字节", "UTF-8 bytes"],
    bytes: ["字节片段", "Byte pieces"],
  };
  const photos = {
    auto: ["自动分格", "Automatic"],
    lines: ["横排", "Lines"],
    vertical: ["竖排", "Columns"],
    mark: ["一个字形", "One mark"],
  };
  const names = {
    mark: ["单个图片", "One image"],
    lines: ["横排", "Lines"],
    columns: ["竖排", "Columns"],
    frame: ["无损字形页", "Lossless frame"],
  };
  const isEnglish = location.hash === "#en" || new URLSearchParams(location.search).get("lang") === "en";
  let en = isEnglish;
  const t = (zh, english) => (en ? english : zh);
  let engine,
    codec,
    renderText,
    ready = false;
  const info = {},
    fields = ["q", "p"];
  const images = { q: null, p: null };
  const versions = { q: 0, p: 0 };
  const rasterFiles = { q: null, p: null };
  const histories = [];
  let state = null,
    result = null,
    edit = null,
    painted = null,
    revision = 0;

  function localize() {
    document.documentElement.lang = en ? "en" : "zh-Hans";
    document.title = t("EquiSymbol · 视觉阅读器", "EquiSymbol · Visual reader");
    document
      .querySelectorAll("[data-zh]")
      .forEach((node) => (node.textContent = t(node.dataset.zh, node.dataset.en)));
    el("language").textContent = en ? "中文" : "English";
    el("availability").textContent = ready ? t("本地推理", "On device") : t("加载中", "Loading");
    el("type").setAttribute("aria-label", t("字体", "Typeface"));
    el("paper").setAttribute("aria-label", t("原文选区", "Selected pixels"));
    for (const id of fields) {
      const field = el(id + "Kind"),
        value = field.value || "plain";
      options(id, value);
      field.setAttribute("aria-label", t(...labels[id]) + t("格式", " format"));
      el(id + "Pick").setAttribute(
        "aria-label",
        t("选择", "Select ") + t(...labels[id]) + t("图片", " image"),
      );
      el(id + "Preview").alt = t(...labels[id]) + t("图片", " image");
    }
    if (ready) {
      el("hash").textContent = t("权重文件 ", "Weights ") + info.data_sha256;
      el("runtime").textContent =
        "Wasm SIMD · " +
        info.format.toUpperCase() +
        " · " +
        (info.weights / 1000).toFixed(1) +
        " kB " +
        t("参数数据", "parameters");
    }
    help();
  }
  function options(id, label) {
    const sel = el(id + "Kind");
    const entries = images[id] ? photos : kinds;
    sel.replaceChildren(...Object.entries(entries).map(([key, vals]) => new Option(t(...vals), key)));
    sel.value = Object.hasOwn(entries, label) ? label : images[id] ? "auto" : "plain";
    const code = sel.value !== "plain";
    el(id).classList.toggle("code", code);
    el(id).placeholder = code ? t("输入 JSON 数组", "Paste a JSON array") : t("在此输入", "Type here");
  }
  function help() {
    const tips = [];
    if (fields.some((id) => images[id]))
      tips.push(
        t(
          "自动分格适合清晰单栏文字。上传的字形页会根据原始边框恢复。",
          "Automatic splitting works best on clear single-column text. Saved frames retain their exact cells.",
        ),
      );
    if (fields.some((id) => !images[id] && el(id + "Kind").value !== "plain"))
      tips.push(
        t(
          "用 JSON 数组输入编号，或用 Base64 字符串数组输入字节片段。",
          "Use a JSON list of integers, or base64 strings for byte pieces.",
        ),
      );
    el("instructions").textContent = tips.join(" ");
    el("instructions").hidden = !tips.length;
    el("swap").hidden = !!images.p || el("pKind").value !== "plain" || !namesInDraft();
  }
  function namesInDraft() {
    const text = el("p").value;
    if (text.includes("小周") && text.includes("小李")) return ["小周", "小李"];
    if (/\bTom\b/.test(text) && /\bLee\b/.test(text)) return ["Tom", "Lee"];
    return null;
  }
  function warn(e) {
    el("warning").textContent = e?.message || String(e || "");
    el("warning").hidden = !e;
  }
  function flash(message) {
    const prev = el("status").textContent;
    el("status").textContent = message;
    setTimeout(() => {
      if (el("status").textContent === message) el("status").textContent = prev;
    }, 1600);
  }
  function empty() {
    result = null;
    state = null;
    histories.length = 0;
    revision++;
    document.body.removeAttribute("data-complete");
    for (const id of [
      "where",
      "status",
      "score",
      "latency",
      "qstrip",
      "pstrip",
      "count",
      "note",
      "qlabel",
      "plabel",
      "fields",
      "inventory",
      "address",
      "projection",
    ])
      el(id).replaceChildren();
    el("answer").textContent = t("点击“阅读”运行模型", "Press Read to run the model");
    el("signal").getContext("2d").clearRect(0, 0, 96, 24);
    for (const id of ["saveStrip", "saveFrame", "saveText", "saveAddress", "undo", "saveSource"])
      el(id).disabled = true;
    warn(null);
    help();
  }
  function removeImage(id) {
    versions[id]++;
    images[id] = null;
    if (rasterFiles[id]) URL.revokeObjectURL(rasterFiles[id]);
    rasterFiles[id] = null;
    el(id + "Preview").removeAttribute("src");
    el(id + "Display").hidden = true;
    el(id + "File").value = "";
    el(id).hidden = false;
    options(id, "plain");
  }
  function draft(id) {
    if (images[id]) return PocketCamera.segment(images[id], el(id + "Kind").value);
    const type = el("type").value,
      kind = el(id + "Kind").value,
      raw = el(id).value;
    if (!raw.trim()) throw new Error(t("请填写问题和原文", "Provide both a question and a passage"));
    if (kind === "plain") return { cells: renderText(raw, type), route: kind };
    let list;
    try {
      list = JSON.parse(raw);
    } catch {
      throw new Error(t("词元或字节需要 JSON 数组", "Use a JSON array for tokens or bytes"));
    }
    const { text, offsets } = codec.read(list, kind);
    return { cells: renderText(text, type, offsets), route: kind };
  }
  function imageCells(id) {
    const data = state[id];
    const title = t(...labels[id]),
      route = t(...(kinds[data.route] || names[data.route]));
    const items = document.createDocumentFragment();
    for (let j = 0; j < data.cells.length; j++) {
      const row = data.cells[j],
        b = document.createElement("button");
      b.className = "tile";
      b.dataset.cell = j;
      if (id === "p" && j >= result.win.start && j < result.win.start + result.win.length)
        b.classList.add("picked");
      if (row.custom) b.classList.add("custom");
      b.title = title + " " + (j + 1) + " · " + row.width + " × " + row.height;
      b.setAttribute("aria-label", b.title);
      b.append(PocketInput.canvas(row));
      b.addEventListener("click", () => openCell(id, j));
      items.append(b);
    }
    el(id + "label").textContent = title + " · " + data.cells.length + "\n" + route;
    el(id + "strip").replaceChildren(items);
  }
  function chart() {
    if (!result) return;
    const { observation: obs, win } = result;
    const parts = obs.ink.length / 256;
    el("inventory").textContent = t(
      parts + " 张不同的图，按下面的顺序进入模型。",
      "The model sees " + parts + " distinct images in this order.",
    );
    const fragment = document.createDocumentFragment();
    for (const j of obs.ids) {
      const field = PocketFrame.rgba(16, 16);
      for (let i = 0; i < 256; i++) {
        const v = 255 - obs.ink[256 * j + i];
        for (let k = 0; k < 3; k++) field.rgba[i * 4 + k] = v;
      }
      fragment.append(PocketInput.canvas(field));
    }
    el("fields").replaceChildren(fragment);
    const signal = el("signal").getContext("2d");
    for (let i = 0; i < 2304; i++) {
      signal.fillStyle =
        win.word[i >> 3] & (128 >> (i & 7)) ? (i < 2048 ? "#03564c" : "#bc642c") : "#e5f6ee";
      signal.fillRect(i % 96, Math.floor(i / 96), 1, 1);
    }
    el("address").textContent =
      t("起点（从 0 开始）", "Start (zero based) ") +
      win.start +
      " · " +
      t("长度 ", "Length ") +
      win.length +
      " · 288 B";
  }
  function display() {
    const { win, ink, projection, latency } = result;
    const howFar = win.start + win.length;
    // Break only between pictures. Export always returns the uninterrupted strip.
    const lines = [[]];
    let width = 0;
    for (const cell of ink) {
      if (width + cell.width > 330) {
        lines.push([]);
        width = 0;
      }
      lines.at(-1).push(cell);
      width += cell.width;
    }
    const parts = lines.map(PocketInput.strip);
    const scale = Math.min(
      3,
      310 / Math.max(...parts.map((x) => x.width)),
      120 / Math.max(...parts.map((x) => x.height)),
    );
    el("answer").replaceChildren(
      ...parts.map((src) => {
        const c = PocketInput.canvas(src);
        c.style.width = Math.min(320, Math.max(1, src.width * scale)) + "px";
        c.setAttribute("aria-label", t("选出的原图", "Original pixels"));
        return c;
      }),
    );
    el("paper").scrollLeft = 0;
    el("where").textContent =
      t("第 ", "Cells ") + (win.start + 1) + (win.length === 1 ? "" : "–" + howFar) + t(" 格", "");
    const label = projection
      ? t("文字投影  ", "Source text  ") + JSON.stringify(projection.text)
      : t("原图保留 · 无可靠文字编码", "Original ink · no verified spelling");
    el("status").textContent = label;
    el("score").textContent = t("区间分数 ", "Span score ") + (100 * win.probability).toFixed(1) + "%";
    el("latency").textContent = latency.toFixed(1) + " ms · " + t("视觉推理", "vision");
    const n = state.q.cells.length + state.p.cells.length;
    el("count").textContent =
      n + " / 960 " + t("格", "cells") + " · " + t("最多返回 96 格", "96 per answer");
    const resized = [...state.q.cells, ...state.p.cells].filter((x) => x.reduced).length;
    el("note").textContent =
      (resized ? resized + t(" 格已缩小 · ", " resized · ") : "") +
      t("选区为绿色，橙点为编辑过的格子", "Green selection · orange edit");
    for (const id of fields) imageCells(id);
    el("projection").textContent = projection
      ? JSON.stringify(projection, null, 0)
      : t(
          "选区包含无文字标签的图片。请保存原图或无损字形页。",
          "The selection includes an unnamed picture. Save the original ink or its lossless frame.",
        );
    for (const id of ["saveStrip", "saveFrame", "saveAddress", "saveSource"]) el(id).disabled = false;
    el("saveText").disabled = !projection;
    el("undo").disabled = !histories.length;
    if (el("detail").open) chart();
    document.body.dataset.complete = String(++revision);
  }
  function read(fromDraft = false) {
    if (!ready) return;
    warn(null);
    try {
      if (!state || fromDraft) {
        empty();
        state = { q: draft("q"), p: draft("p") };
      }
      const q = state.q.cells,
        p = state.p.cells;
      if (!q.length || !p.length || q.length + p.length > 960)
        throw new Error(t("问题和原文合计须在 960 格内", "Use at most 960 marks across both fields"));
      const start = performance.now();
      const observation = engine.observe(q, p);
      const win = engine.score(observation);
      const ink = p.slice(win.start, win.start + win.length);
      const latency = performance.now() - start;
      const projection = PocketInput.project(ink, codec);
      result = { observation, win, ink, projection, latency };
      display();
    } catch (e) {
      empty();
      warn(e);
    }
  }
  async function upload(id, file) {
    if (!file) return;
    const serial = ++versions[id];
    try {
      const src = await PocketCamera.from(file);
      if (serial !== versions[id]) return;
      removeImage(id);
      images[id] = src;
      rasterFiles[id] = URL.createObjectURL(file);
      el(id + "Preview").src = rasterFiles[id];
      el(id + "Display").hidden = false;
      el(id).hidden = true;
      options(id, "auto");
      empty();
      if (ready && (images.q || el("q").value) && (images.p || el("p").value)) read();
    } catch (e) {
      if (serial === versions[id]) warn(e);
    }
  }
  function demo(name) {
    fields.forEach((id, i) => {
      removeImage(id);
      el(id).value = sample[name][i];
    });
    empty();
    read();
  }
  function download(content, filename) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(content);
    a.download = filename;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  }
  async function saveImage(get, name) {
    try {
      download(await PocketFrame.png(get()), name + ".png");
    } catch (e) {
      warn(e);
    }
  }

  function clearPad() {
    painted = null;
    const ctx = el("sketch").getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, 64, 64);
    el("insert").disabled = el("replace").disabled = true;
  }
  function openCell(id, j) {
    const src = state[id].cells[j];
    edit = { id, j, src, revision };
    el("editorTitle").textContent = t(...labels[id]) + " · " + (j + 1);
    el("editorInfo").textContent =
      src.width +
      " × " +
      src.height +
      " px" +
      (src.overlap ? t(" · 词元区间 ", " · Tokens ") + JSON.stringify(src.overlap) : "") +
      (src.bounds ? " · " + JSON.stringify(src.bounds) : "");
    el("origin").replaceChildren(PocketInput.canvas(src));
    el("before").disabled = j === 0;
    el("after").disabled = j === state[id].cells.length - 1;
    el("remove").disabled = state[id].cells.length === 1;
    clearPad();
    el("cell").showModal();
  }
  let pen = null;
  function draw(e, first) {
    if (!first && pen !== e.pointerId) return;
    const c = el("sketch"),
      g = c.getContext("2d"),
      rect = c.getBoundingClientRect();
    const x = (64 * (e.clientX - rect.left)) / rect.width,
      y = (64 * (e.clientY - rect.top)) / rect.height;
    if (first) {
      pen = e.pointerId;
      c.setPointerCapture(pen);
      g.beginPath();
      g.moveTo(x - 0.005, y);
    }
    g.lineWidth = 4.2;
    g.lineCap = "round";
    g.lineJoin = "round";
    g.strokeStyle = "#132e2c";
    g.lineTo(x, y);
    g.stroke();
    painted = PocketInput.image(c);
    el("replace").disabled = false;
    el("insert").disabled = state.q.cells.length + state.p.cells.length >= 960;
  }
  function apply(kind) {
    if (!edit || edit.revision !== revision) return;
    const { id, j } = edit;
    const a = state[id].cells.slice();
    if (kind === "insert" || kind === "replace") {
      if (!painted) return;
      const insert = kind === "insert";
      if (insert && state.q.cells.length + state.p.cells.length >= 960) return;
      a.splice(j + Number(insert), insert ? 0 : 1, { ...painted, custom: true });
    } else if (kind === "remove") {
      if (a.length <= 1) return;
      a.splice(j, 1);
    } else {
      const other = j + (kind === "before" ? -1 : 1);
      if (other < 0 || other >= a.length) return;
      [a[other], a[j]] = [
        { ...a[j], custom: true },
        { ...a[other], custom: true },
      ];
    }
    histories.push(state);
    if (histories.length > 24) histories.shift();
    state = { ...state, [id]: { ...state[id], cells: a } };
    el("cell").close();
    read();
  }
  el("sketch").onpointerdown = (e) => draw(e, true);
  el("sketch").onpointermove = (e) => draw(e, false);
  el("sketch").onpointerup = el("sketch").onlostpointercapture = () => {
    pen = null;
  };
  el("cell").onclose = () => {
    edit = null;
    painted = null;
    pen = null;
  };
  el("close").onclick = () => el("cell").close();
  el("erase").onclick = clearPad;
  el("replaceImage").onclick = () => el("replacement").click();
  el("replacement").onchange = async (e) => {
    const current = edit;
    try {
      if (!e.target.files[0]) return;
      const picture = PocketCamera.resize(await PocketCamera.from(e.target.files[0]));
      if (edit !== current) return;
      const ctx = el("sketch").getContext("2d");
      clearPad();
      const scale = Math.min(64 / picture.width, 64 / picture.height);
      ctx.drawImage(
        PocketInput.canvas(picture),
        (64 - picture.width * scale) / 2,
        (64 - picture.height * scale) / 2,
        picture.width * scale,
        picture.height * scale,
      );
      painted = picture;
      el("replace").disabled = false;
      el("insert").disabled = state.q.cells.length + state.p.cells.length >= 960;
    } catch (err) {
      el("cell").close();
      warn(err);
    } finally {
      el("replacement").value = "";
    }
  };
  for (const key of ["before", "after", "remove", "insert", "replace"]) el(key).onclick = () => apply(key);
  el("undo").onclick = () => {
    if (histories.length) {
      state = histories.pop();
      read();
    }
  };
  el("downloadCell").onclick = () => saveImage(() => edit.src, "cell");
  el("saveStrip").onclick = () => saveImage(() => PocketInput.strip(result.ink), "selection");
  el("saveFrame").onclick = () => saveImage(() => PocketFrame.sheet(result.ink), "selection-frame");
  el("saveSource").onclick = () => saveImage(() => PocketFrame.sheet(state.p.cells), "passage-frame");
  el("saveAddress").onclick = () =>
    download(new Blob([result.win.word], { type: "application/octet-stream" }), "address.bin");
  el("saveText").onclick = async () => {
    try {
      await navigator.clipboard.writeText(result.projection.text);
      flash(t("已复制", "Copied"));
    } catch {
      warn(new Error(t("请在词元面板中复制文字。", "Please copy the text from the token panel.")));
    }
  };
  el("detail").ontoggle = () => {
    if (el("detail").open) chart();
  };
  for (const id of fields) {
    const field = el(id + "Field");
    el(id).oninput = empty;
    el(id + "Kind").onchange = () => {
      options(id, el(id + "Kind").value);
      empty();
      if (images[id]) read();
    };
    el(id + "Pick").onclick = () => el(id + "File").click();
    el(id + "File").onchange = (e) => upload(id, e.target.files[0]);
    el(id + "Clear").onclick = () => {
      removeImage(id);
      empty();
      el(id).focus();
    };
    field.ondragover = (e) => {
      e.preventDefault();
      field.classList.add("over");
    };
    field.ondragleave = () => field.classList.remove("over");
    field.ondrop = (e) => {
      field.classList.remove("over");
      if (e.dataTransfer.files.length) {
        e.preventDefault();
        upload(id, e.dataTransfer.files[0]);
      }
    };
    field.onpaste = (e) => {
      const f = e.clipboardData?.files[0];
      if (f) {
        e.preventDefault();
        upload(id, f);
      }
    };
  }
  el("language").onclick = () => {
    en = !en;
    localize();
    if (result) display();
    else empty();
  };
  el("type").onchange = () => read(true);
  el("run").onclick = () => read();
  document.onkeydown = (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !el("cell").open) read();
  };
  el("swap").onclick = () => {
    const names = namesInDraft();
    if (names) {
      const [a, b] = names;
      el("p").value = el("p").value.replace(a === "Tom" ? /\bTom\b|\bLee\b/g : /小周|小李/g, (x) =>
        x === a ? b : a,
      );
      read(true);
    }
  };
  for (const key of demos) el(key).onclick = () => demo(key);
  async function boot() {
    localize();
    el("offline").hidden = location.protocol !== "https:" || !location.pathname.endsWith("/reader.html");
    const data = JSON.parse(el("pack").textContent);
    el("pack").remove();
    const vocab = Uint8Array.from(atob(data.dictionary), (c) => c.charCodeAt(0));
    if ((await PocketEngine.sha(vocab)) !== data.dictionary_sha256) throw new Error("Changed byte table");
    codec = PocketInput.tokens(vocab);
    renderText = PocketInput.renderer();
    engine = await PocketEngine.restore(data);
    Object.assign(info, { data_sha256: data.data_sha256, format: data.format, weights: data.weights });
    ready = true;
    el("run").disabled = false;
    document.body.classList.add("ready");
    localize();
    const selected = new URLSearchParams(location.search).get("sample");
    if (!el("q").value && !el("p").value && !images.q && !images.p)
      demo(demos.includes(selected) ? selected : en ? "story" : "chinese");
    else read();
  }
  boot().catch((e) => {
    el("availability").textContent = t("未启动", "Unavailable");
    warn(e);
  });
})();
