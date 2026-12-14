// The browser passes RGBA cells only. The name of a sample is never
// passed to either the camera or the span network.
(() => {
  const $ = (id) => document.getElementById(id),
    cfg = JSON.parse($("parameters").textContent),
    F = PocketFrame,
    I = PocketInput,
    C = PocketCamera;
  const samples = {
    english: [
      "Who put the first photograph in the album?",
      "Ana took three photographs by the lake. Back at school, Tom put the first photograph in the album and Lee pinned the other two on the wall.",
    ],
    chinese: [
      "谁把第一张照片放进了相册？",
      "林老师在湖边拍了三张照片。回到学校以后，小周把第一张照片放进了相册，小李把另外两张贴在墙上。",
    ],
    sky: ["What orbits the Earth?", ["The Earth orbits the Sun.", "The Moon orbits the Earth."]],
    leaf: ["", null],
  };
  const args = new URLSearchParams(location.search),
    labels = new Map();
  let en = args.get("lang") === "en";
  const say = (zh, eng) => (en ? eng : zh),
    fmt = (n) => n.toLocaleString("en-US"),
    set = (id, v) => ($(id).textContent = v),
    textBytes = (s) => new TextEncoder().encode(s),
    B = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)),
    fields = {
      text: ["原文", "Text"],
      native: ["EquiSymbol 符号", "EquiSymbol IDs"],
      utf8: ["UTF-8 字节", "UTF-8 bytes"],
      bytes: ["Base64 字节块", "Base64 pieces"],
    },
    tick = () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  const check = (ok, msg) => {
    if (!ok) throw new Error(msg);
  };
  function save(file, name) {
    const a = document.createElement("a"),
      url = URL.createObjectURL(file);
    a.download = name;
    a.href = url;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  function bytes(data, type = "application/octet-stream") {
    return new Blob([data], { type });
  }
  function trigger(id) {
    const el = $(id);
    el.value = "";
    el.click();
  }
  function kind(id) {
    return $(id + "Kind").value;
  }
  function size(g) {
    return g.width + " × " + g.height;
  }
  function clear(id) {
    $(id).replaceChildren();
  }
  function show(id, v) {
    $(id).hidden = !v;
  }
  function toggle(id, on) {
    $(id).setAttribute("aria-pressed", String(on));
  }
  function buttons(ids, on) {
    for (const name of ids.split(" ")) $(name).disabled = !on;
  }
  function box(c, cell, rect) {
    const [x, y, w, h] = rect,
      k = Math.min(w / cell.width, h / cell.height);
    const a = Math.max(1, Math.round(cell.width * k)),
      b = Math.max(1, Math.round(cell.height * k));
    c.drawImage(I.canvas(cell), Math.floor(x + (w - a) / 2), Math.floor(y + (h - b) / 2), a, b);
  }

  let ready = false,
    busy = false,
    packed,
    codec,
    engine,
    draw,
    leaf;
  let page = null,
    query = null,
    result = null,
    current = "",
    history = [],
    editing = null,
    padUsed = false,
    zoom = 1,
    cuts = true,
    tile = 0,
    layout = null;
  const isHosted = $("base").textContent === "null",
    per = 16,
    mark = "#ac381e";
  function state(v, key = "idle") {
    set("state", v);
    $("state").dataset.state = key;
  }
  function warn(e) {
    show("error", true);
    set("error", e.message || String(e));
  }
  function settle() {
    state(isHosted ? say("本机运行", "On device") : say("已离线", "Offline"));
  }
  async function job(fn) {
    if (busy) return;
    busy = true;
    set("error", "");
    show("error", false);
    document.body.classList.add("busy");
    $("bookLoad").inert = true;
    document.querySelector("main").inert = true;
    state(say("读取中", "Reading"), "work");
    try {
      await fn();
    } catch (e) {
      warn(e);
    } finally {
      busy = false;
      document.body.classList.remove("busy");
      document.querySelector("main").inert = false;
      $("bookLoad").inert = false;
      if (ready) settle();
      else state(say("未启动", "Unavailable"), "error");
    }
  }
  function listen(id, fn) {
    $(id).onclick = () => job(fn);
  }
  function photo(rows) {
    const v = document.createElement("canvas");
    v.width = 606;
    v.height = 178;
    const c = v.getContext("2d");
    c.fillStyle = "#fff";
    c.fillRect(0, 0, v.width, v.height);
    c.fillStyle = "#171819";
    c.font = "36px Georgia, serif";
    rows.forEach((s, i) => c.fillText(s, 28, 66 + 63 * i, 550));
    return I.image(v);
  }
  function typed(id) {
    const format = kind(id),
      raw = $(id + "Text").value;
    check(raw.length > 0, say("请先输入内容", "Enter a question and page"));
    let spec = { text: raw };
    if (format !== "text") {
      let a;
      try {
        a = JSON.parse(raw);
      } catch (e) {
        throw new Error(say("请提供 JSON 数组", "Expected a JSON array"));
      }
      spec = codec.read(a, format);
    }
    return { cells: draw(spec.text, "serif", spec.offsets || null), route: "text", raw, format };
  }
  function camera(src, mode) {
    const cut =
      mode === "projection" || cfg.preview
        ? C.segment(src, mode === "projection" ? "auto" : mode)
        : PocketColumn.segment(src, mode);
    return { ...cut, src: cut.route === "frame" ? null : src, mode };
  }
  function strategy() {
    return $("strategy").value;
  }
  async function field(file, id) {
    if (file.name.toLowerCase().endsWith(".html"))
      return { cells: await PocketSheet.read(file), route: "carrier" };
    const src = await C.from(file);
    return camera(src, F.tagged(src) ? "auto" : id === "q" ? "auto" : strategy());
  }
  function viewName(f) {
    if (!f) return "";
    const names = {
      text: ["排印", "Type"],
      carrier: ["字形流", "Ink file"],
      frame: ["字形表", "Marked grid"],
      lines: ["横排", "Horizontal"],
      columns: ["竖排", "Vertical"],
      mark: ["单格", "One mark"],
    };
    return say(...(names[f.route] || ["图形", "Ink"]));
  }
  function outName(a, b) {
    return a + 1 + (b === a + 1 ? "" : "–" + b);
  }
  function statusPage() {
    if (!page) return;
    const n = page.cells.length;
    const parts = [viewName(page)];
    if (page.lines > 1)
      parts.push(
        page.lines +
          say(page.route === "columns" ? " 列" : " 行", page.route === "columns" ? " cols" : " lines"),
      );
    parts.push(fmt(n) + say(" 格", n === 1 ? " cell" : " cells"));
    if (page.tilt) parts.push(say("倾斜校正", "Slant correction"));
    if (history.length) parts.push(say("已修改", "Edited"));
    set("pStats", parts.join(" · "));
    show("strategy", !!page.src);
    show("revert", !!history.length);
    show("credit", !!page.leaf);
    set(
      "writeTitle",
      page.route === "text" ? say("编辑原文", "Edit text") : say("输入文字", "Type or paste"),
    );
  }
  function selected(i) {
    if (!result) return false;
    const d = result.decision;
    return i >= d.start && i < d.start + d.length;
  }
  function at(x, y) {
    if (!layout) return -1;
    let hit = -1,
      d = Infinity;
    layout.rects.forEach(([l, t, w, h], i) => {
      if (x >= l && y >= t && x < l + w && y < t + h) {
        const s = Math.abs(x - l - w / 2) + Math.abs(y - t - h / 2);
        if (s < d) {
          hit = i;
          d = s;
        }
      }
    });
    return hit;
  }
  function makeLayout() {
    if (page.src) {
      const { width: w, height: h } = page.src;
      return {
        w,
        h,
        rects: page.cells.map((cell) => cell.bounds || [0, 0, w, h]),
        base: I.canvas(page.src),
        photo: true,
      };
    }
    // Reflow only for display. The score and all files keep the original order.
    const n = page.cells.length,
      step = 34,
      line = 48,
      columns = n <= 68 ? 19 : n <= 550 ? 25 : 29;
    let r = 0,
      k = 0;
    const rects = [];
    for (let i = 0; i < n; i++) {
      let span = 1;
      // Keep the word and its punctuation together when it fits a line.
      if (
        i > 0 &&
        /\s/u.test(page.cells[i - 1].label || "") &&
        /^[\p{Script=Latin}\p{Number}_'’.-]$/u.test(page.cells[i].label || "")
      ) {
        while (
          span < columns &&
          i + span < n &&
          /^[\p{Script=Latin}\p{Number}_'’.,!?-]$/u.test(page.cells[i + span].label || "")
        )
          span++;
      }
      if (i + 1 < n && /^[，。！；：、？）】》]$/u.test(page.cells[i + 1].label || ""))
        span = Math.max(2, span);
      if (k + span > columns) {
        k = 0;
        r++;
      }
      rects.push([46 + k * step, 55 + r * line, step, step]);
      k++;
      if (/[\r\n]/.test(page.cells[i].label || "")) {
        r++;
        k = 0;
      }
    }
    const w = columns * step + 92,
      h = Math.max(Math.round(w * 0.68), r * line + 144);
    return { w, h, rects, photo: false };
  }
  function center(i, force = false) {
    if (!layout || !layout.rects[i]) return;
    const c = $("ink"),
      sc = $("stage"),
      [x, y, w, h] = layout.rects[i],
      a = c.getBoundingClientRect(),
      b = sc.getBoundingClientRect();
    const X = a.left + ((x + w / 2) * a.width) / layout.w,
      Y = a.top + ((y + h / 2) * a.height) / layout.h;
    if (force || X < b.left || Y < b.top || X > b.right || Y > b.bottom) {
      sc.scrollBy(X - (b.left + b.width / 2), Y - (b.top + b.height / 2));
    }
  }
  function backing() {
    if (!page) return;
    const c = $("ink"),
      sc = $("stage"),
      { w, h, photo } = layout,
      fit = Math.max(
        0.06,
        Math.min((sc.clientWidth - 32) / w, photo && h / w < 2.15 ? (sc.clientHeight - 32) / h : 10),
      );
    c.style.width = Math.max(1, Math.round(w * fit * zoom)) + "px";
    c.style.height = Math.max(1, Math.round(h * fit * zoom)) + "px";
    set("zoom", Math.round(100 * zoom) + "%");
    buttons("minus", zoom > 0.501);
    buttons("plus", zoom < 5.999);
  }
  function paint() {
    if (!page) return;
    const canvas = $("ink"),
      { w, h, rects, photo } = layout;
    // Very long scrolls are shown at a bounded overview resolution. The
    // inspector and file export always use the actual stored pixels.
    const k = Math.min(1, 16000 / h, Math.sqrt(12000000 / (w * h)));
    canvas.width = Math.max(1, Math.ceil(w * k));
    canvas.height = Math.max(1, Math.ceil(h * k));
    const c = canvas.getContext("2d");
    c.scale(k, k);
    c.fillStyle = "white";
    c.fillRect(0, 0, w, h);
    if (photo) c.drawImage(layout.base, 0, 0);
    for (let i = 0; i < page.cells.length; i++) {
      const s = page.cells[i],
        [x, y, a, b] = rects[i];
      if (!photo || s.edited) {
        if (s.edited) {
          c.fillStyle = "white";
          c.fillRect(x, y, a, b);
        }
        box(c, s, [x, y, a, b]);
      }
      if (cuts) {
        c.lineWidth = photo ? 1.9 : 1;
        c.strokeStyle = photo ? "rgba(0,105,96,.43)" : "rgba(53,78,60,.15)";
        c.strokeRect(x + 0.5, y + 0.5, a - 1, b - 1);
      }
      if (s.edited) {
        c.fillStyle = "#1a7066";
        c.fillRect(x, y, Math.max(5, a * 0.08), Math.max(5, b * 0.08));
      }
      if (selected(i)) {
        c.fillStyle = "rgba(244,148,87,.28)";
        c.fillRect(x, y, a, b);
        c.strokeStyle = mark;
        c.lineWidth = photo ? 3.7 : 2.4;
        c.strokeRect(x + 0.5, y + 0.5, a - 1, b - 1);
      }
    }
    backing();
  }
  function tiles() {
    if (!page) return;
    const n = page.cells.length;
    tile = Math.max(0, Math.min(tile, Math.floor((n - 1) / per)));
    const a = per * tile,
      b = Math.min(a + per, n);
    clear("tiles");
    for (let i = a; i < b; i++) {
      const v = document.createElement("button");
      v.title = say("第 " + (i + 1) + " 格", "Cell " + (i + 1));
      v.setAttribute("aria-label", v.title);
      v.append(I.canvas(page.cells[i]));
      v.onclick = () => inspect(i);
      v.classList.toggle("chosen", selected(i));
      v.classList.toggle("changed", !!page.cells[i].edited);
      $("tiles").append(v);
    }
    set("range", outName(a, b) + " / " + fmt(n));
    $("jump").value = "";
    $("jump").placeholder = String(a + 1);
    $("jump").max = n;
    buttons("prev", a > 0);
    buttons("next", b < n);
  }
  function clearAnswer() {
    clear("compareStrip");
    set("replayed", "");
    result = null;
    clear("strip");
    set("label", "");
    set("selected", "");
    set("projection", "");
    set("count", "");
    set("score", "");
    show("distribution", false);
    show("wireBlock", false);
    buttons("saveImage saveFrame saveInk locate", false);
    $("wire").getContext("2d").clearRect(0, 0, 80, 8);
  }
  function blank() {
    clearAnswer();
    paint();
    tiles();
    set("strip", say("输入问题来选择原页上的一段图形", "Ask a question to select a passage of ink"));
  }
  function prompt() {
    if (query) {
      set(
        "prompt",
        viewName(query) +
          " · " +
          query.cells.length +
          say(" 格", query.cells.length === 1 ? " cell" : " cells"),
      );
    } else
      set(
        "prompt",
        page?.leaf
          ? say(
              "古活字只展示切分。可点击某格，以原图提问。",
              "The old type illustrates segmentation. Pick a cell to use it as a query.",
            )
          : "",
      );
  }
  function setPage(data, id = "") {
    check(
      data.cells.length && data.cells.length <= 8192,
      say("原页须有 1 至 8,192 格", "A page must contain 1 to 8,192 cells"),
    );
    page = data;
    history = [];
    tile = 0;
    zoom = 1;
    layout = makeLayout();
    current = id;
    for (const x in samples) toggle(x, x === current);
    $("strategy").value = data.mode || (cfg.preview ? "projection" : "auto");
    show("pTextBox", false);
    show("stage", true);
    statusPage();
    prompt();
    blank();
    $("stage").scrollTo(0, 0);
  }
  function setQuery(f = null, value = "") {
    if (f) check(f.cells.length > 0 && f.cells.length <= 959, "Use one to 959 question cells");
    query = f;
    show("qPreview", !!f);
    show("qKind", !f);
    show("qText", !f);
    show("qType", !!f);
    clear("qPreview");
    if (f) rowStrips("qPreview", f.cells, 920, 40);
    else {
      $("qText").value = value;
      $("qKind").value = "text";
    }
    prompt();
    if (page) blank();
  }
  function rowStrips(id, cells, max, h) {
    const el = $(id),
      limit = Math.max(144, el.clientWidth || max);
    let part = [],
      w = 0;
    function flush() {
      if (!part.length) return;
      const field = I.strip(part),
        v = I.canvas(field);
      v.style.height = Math.max(1, Math.round(Math.min(h, (limit * field.height) / field.width))) + "px";
      el.append(v);
      part = [];
      w = 0;
    }
    for (const x of cells) {
      if (
        w + x.width > max ||
        (part.length && (h * (w + x.width)) / Math.max(...part.map((c) => c.height), x.height) > limit)
      )
        flush();
      w += x.width;
      part.push(x);
    }
    flush();
  }
  function plot(d) {
    const r = $("ribbon"),
      w = r.width,
      h = r.height,
      c = r.getContext("2d"),
      data = d.positions,
      bins = new Float32Array(w),
      n = data.length;
    c.fillStyle = "#f6f5ed";
    c.fillRect(0, 0, w, h);
    for (let i = 0; i < n; i++) bins[Math.floor((w * i) / n)] += data[i];
    const peak = Math.max(...bins),
      bw = Math.max(1, Math.floor(w / n) - 1);
    c.fillStyle = "#597366";
    for (let j = 0; j < w; j++) if (bins[j] > 0) c.fillRect(j, h, bw, -Math.max(1, (h * bins[j]) / peak));
    c.fillStyle = mark;
    c.fillRect(Math.floor((w * d.start) / n), 0, Math.max(3, bw), h);
    const g = $("wire").getContext("2d");
    for (let x = 0; x < d.packet.length; x++)
      for (let y = 0; y < 8; y++) {
        g.fillStyle = (d.packet[x] >> (7 - y)) & 1 ? (x >= 48 ? mark : "#405749") : "#fffefb";
        g.fillRect(x, y, 1, 1);
      }
  }
  function display() {
    if (!result) return;
    const { answer, decision: d, took } = result;
    const projection = I.project(answer, codec);
    clear("strip");
    rowStrips("strip", answer, 2048, 56);
    set("label", projection?.text || "");
    const range = outName(d.start, d.start + d.length);
    set(
      "selected",
      (projection ? say("原文字形", "Type") : say("仅图像", "Image only")) +
        " · " +
        say("第 " + range + " 格", "Cells " + range) +
        " · " +
        took.toFixed(1) +
        " ms",
    );
    show("distribution", true);
    show("wireBlock", true);
    show("saveTokens", !!projection);
    buttons("saveImage saveFrame saveInk locate", true);
    const qty = fmt(d.intervals);
    set("count", qty + say(" 个片段", " spans"));
    const p = (d.probability * 100).toPrecision(3) + "%";
    set(
      "score",
      say(
        d.views.length + " 个视野。所选片段占归一化分值的 " + p + "，不代表答对概率。",
        d.views.length +
          (d.views.length === 1 ? " view" : " views") +
          ". The selected span has " +
          p +
          " of the normalized mass. This is not an accuracy estimate.",
      ),
    );
    const record = {
      start: d.start,
      length: d.length,
      corrections: d.errors,
      alternate: d.alternative,
      views: d.views,
      projection,
      source_rectangles: page.src ? layout.rects.slice(d.start, d.start + d.length) : null,
      changes: page.cells.flatMap((x, i) => (x.edited ? [i] : [])),
    };
    set(
      "projection",
      say("以下为从 0 起算的索引。", "Indices below start at zero.") +
        "\n" +
        JSON.stringify(record, null, 1),
    );
    plot(d);
  }
  function submitted() {
    return !!query || !!$("qText").value;
  }
  async function run(auto = false) {
    if (auto && !submitted()) return;
    check(page, say("请载入原页", "Open a page"));
    check(submitted(), say("请输入问题", "Enter a question"));
    const question = query || typed("q");
    clearAnswer();
    set("strip", say("查找中…", "Reading…"));
    await tick();
    try {
      const t = performance.now();
      // Labels and file headers have no path into the engine.
      const raster = ({ width, height, rgba }) => ({ width, height, rgba });
      const { decision, answer: raw } = PocketScroll.select(
        engine,
        question.cells.map(raster),
        page.cells.map(raster),
      );
      const answer = PocketScroll.cells(decision.packet, page.cells);
      check(
        raw.every((pic, i) => pic.rgba === answer[i].rgba),
        "Response pixels changed",
      );
      result = { decision, answer, took: performance.now() - t };
      tile = Math.floor(decision.start / per);
      paint();
      tiles();
      display();
      center(decision.start);
    } catch (e) {
      blank();
      throw e;
    }
  }
  async function choose(id) {
    const [q, p] = samples[id];
    let value;
    if (id === "leaf") {
      const src = await C.from(bytes(leaf, "image/jpeg"));
      value = { ...camera(src, cfg.preview ? "projection" : "auto"), leaf: true };
    } else if (id === "sky") value = camera(photo(p), cfg.preview ? "projection" : "auto");
    else value = { route: "text", cells: draw(p), format: "text", raw: p };
    setQuery(null, q);
    setPage(value, id);
    await run(true);
  }
  function clearPad() {
    const c = $("pad").getContext("2d");
    c.fillStyle = "white";
    c.fillRect(0, 0, 128, 128);
    padUsed = false;
    buttons("replace", false);
  }
  function inspect(i) {
    if (busy || !page || !page.cells[i]) return;
    editing = i;
    const mark = page.cells[i],
      src = original(i);
    set("cellTitle", say("第 " + (i + 1) + " 格", "Cell " + (i + 1)));
    $("detail").replaceChildren(I.canvas(mark));
    set("cellSize", size(src) + (size(src) !== size(mark) ? " → " + size(mark) : ""));
    clearPad();
    $("inspector").showModal();
  }
  function original(i) {
    if (page.src) return F.crop(page.src, ...layout.rects[i]);
    return page.cells[i].origin || page.cells[i];
  }
  function swap(replacement = null) {
    const i = editing;
    if (replacement) {
      history.push([i, page.cells[i]]);
      const current = page.cells[i];
      page.cells[i] = {
        ...C.resize(replacement),
        bounds: current.bounds,
        origin: current.origin || current,
        edited: true,
      };
      if (history.length > 75) history.shift();
    } else if (history.length) {
      const [pos, cell] = history.pop();
      page.cells[pos] = cell;
      editing = pos;
    }
    tile = Math.floor(editing / per);
    blank();
    statusPage();
    center(editing);
  }
  function padSetup() {
    const canvas = $("pad"),
      ctx = canvas.getContext("2d");
    let last = null;
    function place(e) {
      const r = canvas.getBoundingClientRect();
      const a = [(128 * (e.clientX - r.left)) / r.width, (128 * (e.clientY - r.top)) / r.height];
      ctx.beginPath();
      ctx.lineCap = ctx.lineJoin = "round";
      ctx.lineWidth = 6;
      ctx.strokeStyle = "#171815";
      ctx.moveTo(...(last || a));
      ctx.lineTo(...a);
      ctx.stroke();
      last = a;
      padUsed = true;
      buttons("replace", true);
    }
    canvas.onpointerdown = (e) => {
      if (e.isPrimary) {
        canvas.setPointerCapture(e.pointerId);
        last = null;
        place(e);
      }
    };
    canvas.onpointermove = (e) => {
      if (e.isPrimary && canvas.hasPointerCapture(e.pointerId)) place(e);
    };
    canvas.onlostpointercapture = () => (last = null);
    $("close").onclick = () => $("inspector").close();
    $("clear").onclick = clearPad;
    listen("useCell", async () => {
      $("inspector").close();
      setQuery({ cells: [page.cells[editing]], route: "mark" });
      await run();
    });
    listen("rawCell", async () =>
      save(await F.png(original(editing)), "original-" + (editing + 1) + ".png"),
    );
    $("uploadCell").onclick = () => trigger("cellFile");
    $("cellFile").onchange = () => {
      const file = $("cellFile").files[0];
      if (file)
        job(async () => {
          $("inspector").close();
          const src = await C.from(file);
          swap(src);
          await run(true);
        });
    };
    listen("replace", async () => {
      if (padUsed) {
        $("inspector").close();
        swap(I.image(canvas));
        await run(true);
      }
    });
    listen("revert", async () => {
      swap();
      await run(true);
    });
  }
  function language() {
    document.documentElement.lang = en ? "en" : "zh-Hans";
    document.title = say("EquiSymbol · 书页阅读器", "EquiSymbol · Book reader");
    for (const el of document.querySelectorAll("[data-en]")) {
      if (!labels.has(el)) labels.set(el, el.textContent);
      el.textContent = en ? el.dataset.en : labels.get(el);
    }
    for (const id of ["p", "q"]) {
      const v = kind(id) || "text",
        field = $(id + "Kind");
      field.replaceChildren(...Object.entries(fields).map(([k, s]) => new Option(say(...s), k)));
      field.value = v;
    }
    set("lang", en ? "中文" : "English");
    $("portable").setAttribute("aria-label", say("保存离线版", "Save offline"));
    $("qText").placeholder = say("在此输入问题…", "Enter your question…");
    $("pText").placeholder = say("在此输入原文…", "Type or paste a passage…");
    $("draft").hidden = !cfg.preview;
    if (cfg.preview)
      set(
        "draft",
        say("本地排版检查。照片暂用投影切分。", "Layout preview. Photographs use projection only."),
      );
    if (ready) {
      settle();
      set(
        "modelinfo",
        say("参数", "Parameters") +
          " · 381,666" +
          (cfg.preview ? "" : " + 34,276") +
          " · " +
          say("模型文件", "Reader SHA-256") +
          " " +
          cfg.modelFile,
      );
      set(
        "method",
        say(
          "每个视野中，输入的文字、符号和照片都会变成无文字标记的字形序列。视觉模型选择片段，再把长度和起点写成 80 字节的等距地址。读取该地址后才从原页取图。",
          "In each view the reader sees unlabelled cells from print, tokens or photos. It selects a span and writes an 80-byte equidistant code for its length and start. The page yields the selected pictures only after this code is decoded.",
        ),
      );
      prompt();
      statusPage();
      tiles();
      if (result) display();
      else if (page) blank();
    }
  }
  async function fileLoad(id, file) {
    const response = await field(file, id);
    if (id === "p") setPage(response);
    else setQuery(response);
    await run(true);
  }
  function register() {
    $("lang").onclick = () => {
      if (busy) return;
      en = !en;
      language();
    };
    for (const x in samples) listen(x, () => choose(x));
    for (const id of ["p", "q"]) {
      const input = $(id + "File");
      $(id === "p" ? "bookLoad" : "qImage").onclick = () => trigger(id + "File");
      input.onchange = () => {
        const file = input.files[0];
        if (file) job(() => fileLoad(id, file));
      };
    }
    const drag = (e) => e.dataTransfer.types.includes("Files");
    document.addEventListener("dragover", (e) => {
      if (drag(e)) {
        e.preventDefault();
        document.body.classList.add("drag");
      }
    });
    document.addEventListener("dragleave", () => document.body.classList.remove("drag"));
    document.addEventListener("drop", (e) => {
      document.body.classList.remove("drag");
      if (!drag(e)) return;
      e.preventDefault();
      if ($("inspector").open) return;
      const files = e.dataTransfer.files;
      if (files.length === 1) job(() => fileLoad(e.target.closest(".ask") ? "q" : "p", files[0]));
    });
    document.addEventListener("paste", (e) => {
      const items = e.clipboardData?.files;
      if (!items?.length || $("inspector").open) return;
      e.preventDefault();
      if (items.length === 1) job(() => fileLoad(e.target.closest(".ask") ? "q" : "p", items[0]));
    });
    for (const [id, factor] of [
      ["plus", 1.45],
      ["minus", 1 / 1.45],
    ])
      $(id).onclick = () => {
        const sc = $("stage"),
          el = $("ink"),
          rect = el.getBoundingClientRect(),
          b = sc.getBoundingClientRect(),
          x = b.left + b.width / 2,
          y = b.top + b.height / 2,
          u = (x - rect.left) / rect.width,
          v = (y - rect.top) / rect.height;
        zoom = Math.min(6, Math.max(0.5, zoom * factor));
        backing();
        const cur = el.getBoundingClientRect();
        sc.scrollBy(cur.left + u * cur.width - x, cur.top + v * cur.height - y);
      };
    $("typePage").onclick = () => {
      show("pTextBox", true);
      show("stage", false);
      $("pText").value = page?.raw || "";
      $("pKind").value = page?.format || "text";
      $("pText").focus();
    };
    $("pCancel").onclick = () => {
      show("pTextBox", false);
      show("stage", true);
      backing();
    };
    listen("pSet", async () => {
      const value = typed("p");
      setPage(value);
      await run(true);
    });
    $("boxes").onclick = () => {
      cuts = !cuts;
      toggle("boxes", cuts);
      paint();
    };
    $("strategy").onchange = () =>
      job(async () => {
        const mode = strategy();
        try {
          const replacement = camera(page.src, mode);
          setPage({ ...replacement, leaf: page.leaf }, current);
          await run(true);
        } finally {
          $("strategy").value = page.mode;
        }
      });
    $("ink").onclick = (e) => {
      const b = e.currentTarget.getBoundingClientRect();
      const i = at(
        ((e.clientX - b.left) * layout.w) / b.width,
        ((e.clientY - b.top) * layout.h) / b.height,
      );
      if (i >= 0) inspect(i);
    };
    $("ink").onkeydown = (e) => {
      if (e.key === "Enter") inspect(tile * per);
    };
    $("locate").onclick = () => {
      if (result) {
        tile = Math.floor(result.decision.start / per);
        tiles();
        center(result.decision.start, true);
      }
    };
    $("qType").onclick = () => {
      setQuery();
      $("qText").focus();
    };
    $("qText").oninput = $("qKind").onchange = () => {
      if (page && result) blank();
      show("error", false);
    };
    $("qText").onkeydown = (e) => {
      if (!e.isComposing && e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        job(() => run());
      }
    };
    listen("run", () => run());
    function seek(i) {
      check(
        page && Number.isInteger(i) && i >= 0 && i < page.cells.length,
        say("请指定原页上的格号", "Enter a cell number on this page"),
      );
      tile = Math.floor(i / per);
      tiles();
      center(i, true);
      $("jump").value = i + 1;
      $("tiles").children[i % per].classList.add("looking");
    }
    const jump = () => job(() => seek($("jump").valueAsNumber - 1));
    $("seek").onclick = jump;
    $("seek").setAttribute("aria-label", "Go");
    $("jump").onkeydown = (e) => {
      if (e.key === "Enter") jump();
    };
    $("ribbon").onclick = (e) => {
      if (result) {
        const r = $("ribbon").getBoundingClientRect();
        const i = Math.floor(((e.clientX - r.left) / r.width) * page.cells.length);
        seek(Math.max(0, Math.min(i, page.cells.length - 1)));
      }
    };
    $("inspectWord").onclick = () => trigger("wordFile");
    $("wordFile").onchange = () => {
      const file = $("wordFile").files[0];
      if (file)
        job(async () => {
          clear("compareStrip");
          set("replayed", "");
          check(
            page && file.size === 80,
            say("请打开 80 字节的地址文件", "Expected an 80-byte address for this page"),
          );
          const box = new Uint8Array(await file.arrayBuffer());
          const replay = PocketScroll.cells(box, page.cells),
            d = PocketScroll.decode(box);
          const errors = d.errors.reduce((s, x) => s + x, 0);
          rowStrips("compareStrip", replay, 2048, 47);
          seek(d.start);
          set(
            "replayed",
            say("回放 · 第 ", "Replay · Cells ") +
              outName(d.start, d.start + d.length) +
              say(" 格 · 修正位数 ", " · Corrected bits ") +
              errors,
          );
        });
    };
    $("prev").onclick = () => {
      tile--;
      tiles();
    };
    $("next").onclick = () => {
      tile++;
      tiles();
    };
    listen("saveImage", async () => save(await F.png(I.strip(result.answer)), "selection.png"));
    listen("saveFrame", async () => save(await F.png(F.sheet(result.answer)), "selection-grid.png"));
    listen("saveWord", () => save(bytes(result.decision.packet), "address.bin"));
    listen("saveTokens", () =>
      save(bytes(JSON.stringify(I.project(result.answer, codec)), "application/json"), "tokens.json"),
    );
    for (const id of ["pStore", "saveInk"])
      listen(id, async () => {
        const what = id === "pStore" ? "page" : "selection",
          stream = id === "pStore" ? page.cells : result.answer;
        save(bytes(await PocketSheet.sheet(stream), "text/html;charset=utf-8"), what + ".ink.html");
      });
    $("portable").onclick = () => job(portable);
    new ResizeObserver(backing).observe($("stage"));
    padSetup();
  }
  async function verified(raw, hash) {
    check((await PocketEngine.sha(raw)) === hash, "File changed. Reload the reader.");
    return raw;
  }
  async function local(path) {
    const res = await fetch(path, {
      credentials: "omit",
      referrerPolicy: "no-referrer",
      mode: "same-origin",
      redirect: "error",
    });
    check(res.ok, "Cannot open the model file");
    return new Uint8Array(await res.arrayBuffer());
  }
  async function getWeights() {
    if (!isHosted) return $("base").textContent;
    const raw = await verified(await local("reader.html"), cfg.modelFile);
    const key = '<script type="application/json" id="pack">',
      close = "</" + "script>";
    const parts = new TextDecoder().decode(raw).split(key);
    check(parts.length === 2, "Unknown weight bundle");
    return parts[1].split(close)[0];
  }
  async function portable() {
    const original = new TextDecoder().decode(await local(location.pathname));
    const node = 'id="base">null</' + "script>";
    check(
      original.split(node).length === 2 && original.includes(JSON.stringify(cfg)),
      "Page changed. Reload before saving.",
    );
    const html = original
      .replace("connect-src 'self'", "connect-src 'none'")
      .replace(node, () => 'id="base">' + packed + "</" + "script>");
    save(bytes(html, "text/html;charset=utf-8"), "EquiSymbol-Book.html");
  }
  async function boot() {
    language();
    show("portable", isHosted);
    if (cfg.preview)
      for (const o of $("strategy").options) o.disabled = !["mark", "projection"].includes(o.value);
    packed = await getWeights();
    await verified(textBytes(packed), cfg.modelJson);
    const data = JSON.parse(packed);
    codec = I.tokens(await verified(B(data.dictionary), data.dictionary_sha256));
    draw = I.renderer();
    engine = await PocketEngine.restore(data);
    if (!cfg.preview)
      PocketColumn.load(
        await verified(B(cfg.kernel), cfg.kernelPin),
        await verified(B(cfg.state), cfg.statePin),
      );
    leaf = await verified(B(cfg.leaf), cfg.leafPin);
    $("mini").src = "data:image/jpeg;base64," + cfg.leaf;
    ready = true;
    buttons("run portable", true);
    language();
    register();
    let sample = args.get("sample");
    if (!Object.hasOwn(samples, sample)) sample = en ? "english" : "chinese";
    await choose(sample);
  }
  job(boot);
})();
