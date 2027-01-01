"use strict";
(() => {
  const $ = (id) => document.getElementById(id),
    put = (id, v) => {
      $(id).textContent = v;
    },
    visible = (id, v) => {
      $(id).hidden = !v;
    };
  let op = "translate",
    page = null,
    question = null,
    preview = "",
    status = "loading",
    reader = null,
    answer = null,
    info = null,
    opened = false,
    busy = false,
    zh = false,
    counter = 0;
  const both = (english, chinese) => (zh ? chinese : english);
  const note = (v, error = false) => {
    put("status", v);
    $("status").setAttribute("role", error ? "alert" : "status");
  };
  const showError = (e) => note(e.message || String(e), true);
  const oldNames = new Map(
    Array.from(document.querySelectorAll("[data-zh]"), (n) => [
      n,
      n.textContent,
    ]),
  );
  const taskNames = {
    translate: [
      "Translate to Chinese",
      "英译中",
      "Write Chinese from the visible English marks.",
      "从英文原文写出中文。",
      "Experimental translation. Check names, numbers and negations against the original.",
      "翻译仅供参考，请对照原文核对姓名、数字和否定词。",
    ],
    answer: [
      "Find in the passage",
      "从原文找答案",
      "See the selected words next to their original strokes.",
      "查看选中的字词和原始笔画。",
      "The model quotes a passage. It can choose the wrong span even when no answer is present.",
      "模型会选择原文中的片段。即使没有答案，也可能选中错误片段。",
    ],
    read: [
      "Read glyphs",
      "读取字流",
      "Compare the captured strokes to their proposed reading.",
      "对照原始笔画和识别字形。",
      "EQR keeps both layers. A mark without a text label can still be saved as an image.",
      "EQR 保留两层图像。没有文字编码的字形也可以保存。",
    ],
  };
  function configure() {
    for (const el of document.querySelectorAll("[data-op]"))
      el.setAttribute("aria-pressed", String(el.dataset.op === op));
    const line = taskNames[op],
      j = zh ? 1 : 0;
    put("run_name", line[j]);
    put("prompt", line[2 + j]);
    put("advice", line[4 + j]);
    visible("asking", op === "answer");
    visible("checkline", supportAvailable());
    put(
      "answerHeading",
      op === "translate"
        ? both("Written glyphs", "输出字流")
        : op === "read"
          ? both("Glyph stream", "字流")
          : both("Selected glyphs", "选中字形"),
    );
    $("text").placeholder = both(
      "Type a passage or drop a page here",
      "输入原文，或将图片拖到这里",
    );
    $("question").placeholder = both(
      "Ask for a detail from the passage",
      "提问原文中的细节",
    );
  }
  function resetReply() {
    answer = info = null;
    visible("rawReply", false);
    visible("out", false);
    visible("empty", true);
    visible("buttons", false);
    visible("warning", false);
    visible("questionInk", false);
    visible("steps", false);
    for (const id of [
      "trace",
      "plain",
      "answer",
      "cut",
      "size",
      "metrics",
      "questionInk",
      "warning",
    ])
      put(id, "");
  }
  function resetPage() {
    resetReply();
    reader = null;
    visible("view", false);
    visible("magnifier", false);
    $("inspect").setAttribute("aria-expanded", "false");
  }
  function enable(lock) {
    busy = lock;
    for (const e of document.querySelectorAll(
      "button:not(#lang),textarea,input",
    ))
      e.disabled = lock;
    $("run").disabled = !opened || busy;
  }
  function change(to) {
    op = to;
    configure();
    resetReply();
    if (opened) note(both("Ready", "就绪"));
  }
  for (const el of document.querySelectorAll("[data-op]"))
    el.onclick = () => change(el.dataset.op);
  $("lang").onclick = () => {
    zh = !zh;
    document.documentElement.lang = zh ? "zh" : "en";
    put("lang", zh ? "English" : "中文");
    for (const [el, str] of oldNames) el.textContent = zh ? el.dataset.zh : str;
    configure();
    if (!busy && opened) {
      if (info) finish(info);
      else note(both("Ready", "就绪"));
    }
  };
  function download(v, name, type = "application/octet-stream") {
    const a = document.createElement("a"),
      url = URL.createObjectURL(new Blob([v], { type }));
    a.href = url;
    a.download = name;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 20000);
  }
  function picture(cell, w, h) {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    c.getContext("2d").putImageData(
      new ImageData(new Uint8ClampedArray(cell.data), w, h),
      0,
      0,
    );
    return c;
  }
  function tile(ctx, c, x, y, w, h) {
    const alpha = Math.min(w / c.w, h / c.h),
      tw = Math.max(1, Math.round(c.w * alpha)),
      th = Math.max(1, Math.round(c.h * alpha));
    const m = picture(c, c.w, c.h);
    ctx.drawImage(
      m,
      x + Math.floor((w - tw) / 2),
      y + Math.floor((h - th) / 2),
      tw,
      th,
    );
  }
  function inkRows(holder, cells) {
    const width = Math.max(224, Math.floor(holder.clientWidth - 24) || 336),
      cols = Math.max(1, Math.floor(width / 30));
    const layout = document.createDocumentFragment();
    for (let base = 0; base < cells.length; base += cols * 10) {
      const current = cells.slice(base, base + cols * 10);
      const c = document.createElement("canvas");
      c.width = cols * 34;
      c.height = 38 * Math.ceil(current.length / cols);
      const ctx = c.getContext("2d");
      ctx.imageSmoothingEnabled = false;
      current.forEach((g, i) =>
        tile(ctx, g, (i % cols) * 34, 38 * Math.floor(i / cols) + 2, 32, 32),
      );
      layout.append(c);
    }
    holder.replaceChildren(layout);
  }
  function makePNG(cells) {
    const cols = Math.min(28, cells.length),
      w = cols * 36 + 24,
      h = 40 * Math.ceil(cells.length / cols) + 24;
    const doc = document.createElement("canvas");
    doc.width = w;
    doc.height = h;
    const ctx = doc.getContext("2d");
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, w, h);
    cells.forEach((g, i) =>
      tile(
        ctx,
        g,
        12 + (i % cols) * 36,
        12 + 40 * Math.floor(i / cols),
        32,
        32,
      ),
    );
    doc.toBlob((data) =>
      data
        ? download(data, "result.png", "image/png")
        : showError(Error("PNG export failed.")),
    );
  }
  function redraw() {
    if (reader) {
      inkRows($("original"), reader.original);
      inkRows($("proposed"), reader.reading);
    }
    if (answer) {
      inkRows($("answer"), answer.reading);
      if (!$("rawReply").hidden) inkRows($("cut"), answer.original);
    }
  }
  let resize;
  window.addEventListener("resize", () => {
    clearTimeout(resize);
    resize = setTimeout(redraw, 120);
  });
  function magnify() {
    const i = Number($("slot").value) - 1;
    if (!reader || i < 0 || i >= reader.count) return;
    put("cursor", i + 1 + " / " + reader.count);
    for (const [id, key] of [
      ["rawCell", "original"],
      ["keyCell", "reading"],
    ]) {
      const ctx = $(id).getContext("2d");
      ctx.clearRect(0, 0, 96, 96);
      ctx.imageSmoothingEnabled = false;
      tile(ctx, reader[key][i], 0, 0, 96, 96);
    }
    $("newCell").value = Array.from(reader.text)[i] || "";
  }
  $("slot").oninput = magnify;
  for (const [id, step] of [
    ["back", -1],
    ["next", 1],
  ])
    $(id).onclick = () => {
      $("slot").value = Number($("slot").value) + step;
      magnify();
    };
  $("inspect").onclick = () => {
    const open = $("magnifier").hidden;
    visible("magnifier", open);
    $("inspect").setAttribute("aria-expanded", String(open));
    if (open) magnify();
  };
  function asPacket(row) {
    return {
      kind: "eqr",
      buffer: row.eqr.buffer.slice(
        row.eqr.byteOffset,
        row.eqr.byteOffset + row.eqr.byteLength,
      ),
    };
  }
  function source(v) {
    reader = v;
    visible("view", true);
    put("readback", v.text);
    put("letters", v.count + both(" marks", " 个字形"));
    $("slot").max = v.count;
    if ($("magnifier").hidden) $("slot").value = 1;
    magnify();
    redraw();
  }
  function reply(v, raw) {
    answer = v;
    visible("empty", false);
    visible("out", true);
    visible("rawReply", raw);
    put("size", v.count + both(" marks", " 个字形"));
    put("plain", v.text);
    visible("buttons", true);
    redraw();
  }
  function finish(data) {
    info = data;
    const kind = info.cmd;
    visible("warning", false);
    let warn = "";
    if (kind === "translate") {
      if (!data.complete)
        warn = both(
          "An empty or capped section left the translation incomplete.",
          "内容不完整，有片段为空或超过长度限制。",
        );
      if (data.unknown)
        warn +=
          (warn ? " " : "") +
          both(
            "Outside the English reading alphabet",
            "无法转换成英文字母的字形",
          ) +
          " × " +
          data.unknown;
    } else if (kind === "answer" && data.accepted === false)
      warn = both(
        "Weak evidence. The quotation may not answer this question.",
        "证据不足，这段话可能没有回答问题。",
      );
    if (reader && reader.anonymous)
      warn +=
        (warn ? " " : "") +
        both("Unnamed shapes remain in the saved ink.", "已保存无编码的字形。");
    if (warn) {
      visible("warning", true);
      put("warning", warn);
    }
    put(
      "metrics",
      both("Reader ", "读取 ") +
        Math.round(data.camera_ms) +
        " ms   ·   " +
        (data.decoder
          ? both("Writing ", "写入 ") + Math.round(data.decoder) + " ms   ·   "
          : "") +
        both("Total ", "总计 ") +
        Math.round(data.elapsed_ms) +
        " ms",
    );
    const details = {
      operation: kind,
      order: ++counter,
      source: {
        marks: reader.count,
        unidentified: reader.anonymous,
        angle: reader.angle,
        pixels: reader.observed.pixels,
        reading: reader.proposed.pixels,
      },
      glyphs: answer.count,
      answer_pixels: answer.proposed.pixels,
      ...data,
    };
    put("trace", JSON.stringify(details, null, 2));
    visible("steps", true);
    note(
      kind === "edit"
        ? both(
            "Saved in this tab. Run again or save the EQR.",
            "已在本页更改。请重新运行或保存 EQR。",
          )
        : both("Done", "完成"),
    );
  }
  function showFile(input, name, photo = null) {
    if (preview) URL.revokeObjectURL(preview);
    preview = photo ? URL.createObjectURL(photo) : "";
    visible("text", !input);
    visible("file_view", !!input);
    $("text").value = "";
    page = input;
    visible("preview", !!preview);
    if (preview) $("preview").src = preview;
    else $("preview").removeAttribute("src");
    put("file_name", name);
    resetPage();
  }
  function clearQuestion() {
    question = null;
    $("question").value = "";
    $("question").readOnly = false;
    resetReply();
  }
  $("clear").onclick = () => {
    showFile(null, "");
    clearQuestion();
    $("text").focus();
    if (opened) note(both("Ready", "就绪"));
  };
  $("qclear").onclick = clearQuestion;
  $("text").oninput = resetPage;
  $("question").oninput = resetReply;
  $("attach").onclick = () => $("file").click();
  $("qattach").onclick = () => $("qfile").click();
  function decoded(id) {
    const element = $(id),
      raw = atob(element.textContent.trim());
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    return bytes;
  }
  function collect(name) {
    const chunks = document.querySelectorAll('[data-part="' + name + '"]');
    const arr = new Uint8Array(Number(chunks[0].dataset.size));
    let at = 0;
    for (const el of chunks) {
      const b = decoded(el.id);
      arr.set(b, at);
      at += b.length;
      el.remove();
    }
    if (at !== arr.length) throw Error("Incomplete local model.");
    return arr.buffer;
  }
  async function receive(f, query = false) {
    if (!f || busy) return;
    enable(true);
    try {
      if (f.size > 16777216 || !f.size)
        throw Error(
          both(
            "Use a file of 1 byte to 16 MiB.",
            "文件大小须在 1 字节到 16 MiB 之间。",
          ),
        );
      const ext = f.name?.split(".").at(-1).toLowerCase();
      let inp, photo;
      if (["eqg", "eqr"].includes(ext)) {
        inp = { kind: ext, buffer: await f.arrayBuffer() };
      } else if (ext === "txt") {
        inp = { kind: "text", text: await f.text() };
      } else if (ext === "json") {
        const ids = JSON.parse(await f.text());
        if (
          !Array.isArray(ids) ||
          !ids.length ||
          ids.length > 16384 ||
          !ids.every((x) => Number.isSafeInteger(x) && x >= 0 && x < 16777216)
        )
          throw Error("Expected a list of valid token IDs.");
        inp = { kind: "tokens", ids };
      } else {
        const bitmap = await createImageBitmap(f);
        try {
          const { width, height } = bitmap;
          if (
            width * height > 16000000 ||
            Math.min(width, height) < 2 ||
            Math.max(width, height) > 16384
          )
            throw Error("Use an image up to 16 megapixels.");
          const c = document.createElement("canvas");
          c.width = width;
          c.height = height;
          const ctx = c.getContext("2d");
          ctx.drawImage(bitmap, 0, 0);
          inp = { kind: "image", image: ctx.getImageData(0, 0, width, height) };
          photo = f;
        } finally {
          bitmap.close();
        }
      }
      if (query) {
        question = inp;
        $("question").value = f.name;
        $("question").readOnly = true;
        resetReply();
      } else if (ext === "txt") {
        showFile(null, "");
        $("text").value = inp.text;
      } else showFile(inp, f.name, photo);
      if (opened) note(both("Ready", "就绪"));
    } catch (e) {
      showError(e);
    } finally {
      enable(false);
    }
  }
  for (const id of ["file", "qfile"])
    $(id).onchange = () => {
      const f = $(id).files[0];
      $(id).value = "";
      receive(f, id === "qfile");
    };
  $("example").onclick = () => {
    const name = "exampleData";
    receive(
      new File([decoded(name)], "Printed note.png", { type: "image/png" }),
    );
  };
  for (const ev of ["dragenter", "dragover", "drop"])
    $("sheet").addEventListener(ev, (e) => {
      e.preventDefault();
      $("sheet").classList.toggle("hover", ev !== "drop");
      if (ev === "drop") receive(e.dataTransfer.files[0]);
    });
  $("sheet").addEventListener("dragleave", () =>
    $("sheet").classList.remove("hover"),
  );
  window.addEventListener("paste", (e) => {
    const f = e.clipboardData?.files?.[0];
    if (f) {
      e.preventDefault();
      receive(f, e.target.id === "question");
    }
  });
  $("save").onclick = () => download(answer.eqr, "result.eqr");
  $("saveEQG").onclick = () => download(answer.proposed.data, "result.eqg");
  $("savePNG").onclick = () => makePNG(answer.reading);
  $("saveInput").onclick = () => download(reader.eqr, "source.eqr");
  $("saveInk").onclick = () => download(reader.observed.data, "source-ink.eqg");
  $("saveReading").onclick = () =>
    download(reader.proposed.data, "source-reading.eqg");
  $("reuse").onclick = () => {
    showFile(
      asPacket(answer),
      both("Previous answer · EQR", "上一个回答 · EQR"),
    );
    clearQuestion();
    change("answer");
    $("question").focus();
  };
  $("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(answer.text);
      note(both("Copied", "已复制"));
    } catch {
      const r = document.createRange();
      r.selectNodeContents($("plain"));
      const s = getSelection();
      s.removeAllRanges();
      s.addRange(r);
      note(both("Press Ctrl+C to copy.", "按 Ctrl+C 复制。"));
    }
  };
  function task(cmd, correction) {
    if (!opened || busy) return;
    const input =
      cmd === "edit"
        ? asPacket(reader)
        : page || { kind: "text", text: $("text").value };
    const ask = question || { kind: "text", text: $("question").value };
    if (input.kind === "text" && !input.text.trim()) {
      note(both("Type or open a source first.", "请输入或打开原文。"), true);
      return;
    }
    if (cmd === "answer" && ask.kind === "text" && !ask.text.trim()) {
      note(both("Add a question.", "请输入问题。"), true);
      $("question").focus();
      return;
    }
    enable(true);
    resetReply();
    progress = [];
    note(both("Reading…", "读取中…"));
    worker.postMessage({
      cmd,
      page: input,
      ask,
      correction,
      proof: $("proof").checked,
    });
  }
  $("run").onclick = () => task(op);
  $("apply").onclick = () =>
    task("edit", {
      slot: Number($("slot").value) - 1,
      proposed: $("newCell").value,
    });
  let progress = [],
    worker;
  function handle({ data: v }) {
    if (v.kind === "ready") {
      opened = true;
      enable(false);
      note(both("Ready", "就绪"));
    }
    if (v.kind === "camera")
      note(both("Loading the writer…", "正在加载书写模型…"));
    if (v.kind === "failed") {
      enable(false);
      showError(Error(v.error));
    }
    if (v.kind === "scan")
      note(both("Reading ", "读取 ") + Math.min(v.n, v.i) + " / " + v.n);
    if (v.kind === "source") source(v.row);
    if (v.kind === "answer") reply(v.row, op === "answer");
    if (v.kind === "question") {
      visible("questionInk", true);
      put("questionInk", both("Read question · ", "问题 · ") + v.row.text);
    }
    if (v.kind === "ink") {
      progress.push(v.tile);
      visible("empty", false);
      visible("out", true);
      if (v.n < 5 || v.n % 5 === 0) inkRows($("answer"), progress.slice(-150));
      put("size", v.n + both(" marks", " 个字形"));
    }
    if (v.kind === "done") {
      if (v.info.cmd === "edit") {
        const keep = reader,
          n = $("slot").value;
        showFile(
          asPacket(keep),
          both("Edited reading · EQR", "已校正字流 · EQR"),
        );
        source(keep);
        op = "read";
        configure();
        $("slot").value = n;
        magnify();
      }
      if (!answer) reply(reader, false);
      finish(v.info);
      enable(false);
      if (innerWidth < 791)
        $("answerHeading").scrollIntoView({ block: "start" });
    }
  }
  configure();
  try {
    const blob = new Blob([$("code").textContent], { type: "text/javascript" });
    const tmp = URL.createObjectURL(blob);
    worker = new Worker(tmp);
    worker.onmessage = (e) => {
      if (["ready", "failed"].includes(e.data.kind)) URL.revokeObjectURL(tmp);
      handle(e);
    };
    worker.onerror = (e) => {
      enable(false);
      opened = false;
      $("run").disabled = true;
      showError(Error(e.message || "The browser could not open the worker."));
    };
    const reader = collect("reader"),
      weights = collect("writer");
    worker.postMessage({ cmd: "load", reader, weights }, [reader, weights]);
    $("code").remove();
  } catch (e) {
    showError(e);
  }
})();
