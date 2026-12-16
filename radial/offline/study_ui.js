(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const $$ = (q) => Array.from(document.querySelectorAll(q));
  const params = new URLSearchParams(location.search);
  let zh = params.has("lang")
    ? params.get("lang") === "zh"
    : navigator.language?.startsWith("zh");
  const tr = (en, cn) => (zh ? cn : en);
  const t = {
    hand: "以下字形即问题，可继续编辑或在上方选择其他输入方式。",
    study: "字形研习",
    about: "说明",
    query: "提问",
    typed: "文字",
    image: "图片",
    tokens: "编码",
    draft: "草稿",
    try: "试一试",
    lines: "印刷 · 保留换行",
    flat: "印刷 · 连续",
    shapemode: "完整单字",
    cuts: "原始切片",
    geo: "按间距切分",
    tryPrint: "示例图片",
    codes: "输入原生内容编号，用空格或逗号分隔。",
    draftNote: "从保存的图形和步骤继续写。",
    stream: "输入字形",
    compare: "对照两个模型的输入",
    atlasPrint: "字形册用字",
    inputCodes: "精确识别的编码",
    toCode: "转成编码",
    edit: "修改字形",
    sheet: "字形图",
    entry: "历史字形",
    atlas: "字形册阅读器",
    response: "下载",
    all: "完整词条和图片出处",
    writer: "视觉书写模型",
    context: "附上完整词条",
    alone: "只用问题",
    write: "写回答",
    cancel: "停止",
    trace: "输入位置与输出编码",
    through: "保留步骤",
    resume: "续写",
    editInk: "修改笔迹",
    reuse: "用作新问题",
    saveA: "下载回答",
    saveDraft: "保存草稿",
    foot: "输入仅在此浏览器内处理。",
    sources: "模型与资料来源",
    credit: "字形图片署名",
    license: "许可协议",
  };
  const prompts = {
    water: [
      "水",
      "Show 水 in seal script, then bronze.",
      "请先显示水的小篆，再显示金文。",
    ],
    tree: [
      "木",
      "Show 木 in oracle bone, bronze and seal scripts.",
      "我想看看木的甲骨文、金文和小篆。",
    ],
    hill: [
      "山",
      "Show 山 in oracle bone script, then seal script.",
      "请按顺序显示山的甲骨文和小篆。",
    ],
    horse: [
      "馬",
      "Show 馬 in bronze, then oracle bone script.",
      "依次展示馬的金文和甲骨文。",
    ],
    sun: ["日", "日", "日"],
  };
  const initial = Object.hasOwn(prompts, params.get("sample"))
    ? params.get("sample")
    : "water";
  const title = (stage, other = false) => {
    const [en, cn] = StudyAssets.meta.captions[stage];
    const label =
      stage === 4 ? "Small seal" : en.charAt(0).toUpperCase() + en.slice(1);
    return (other ? !zh : zh) ? (stage === 4 ? "小篆" : cn) : label;
  };
  const names = $$("[data-t]").map((el) => [el, el.textContent]);
  const set = (id, v) => {
    $(id).textContent = v;
  };
  const visible = (id, v) => {
    $(id).hidden = !v;
  };
  const element = (tag, content, cls) => {
    const el = document.createElement(tag);
    if (content !== undefined) el.textContent = content;
    if (cls) el.className = cls;
    return el;
  };
  const action = (txt, fn, cls = "smallbtn") => {
    const el = element("button", txt, cls);
    el.type = "button";
    el.onclick = fn;
    return el;
  };
  const on = (id, fn) => {
    $(id).onclick = fn;
  };
  const label = (el, v) => {
    el.title = v;
    el.setAttribute("aria-label", v);
  };
  const namesOf = (cells) => cells.map((r) => r.value ?? "◩").join("");
  const idsOf = (cells) => cells.map((r) => r.ids?.join(" ") ?? "◩").join(" ");
  const samples = () => JSON.parse($("pen-sheets").textContent);
  const demo = !!StudyAssets.meta.fixture;
  let api = null,
    tab = "text",
    example = initial,
    photo = null,
    scan = null,
    ink = null,
    hit = null,
    entry = null,
    seen = null,
    bundle = null,
    output = null,
    busy = false,
    loaded = false,
    phase = null,
    abort = false,
    custom = false,
    fileTitle = null,
    credits = null;
  const rank = (n) => String(n).padStart(2, "0");
  const runLabel = () =>
    tab === "draft"
      ? tr("Open draft", "打开草稿")
      : tr("Read question", "读取问题");
  const idleLabel = () =>
    tr(
      "Ask about a character or attach a picture.",
      "输入一个字或上传一张图片。",
    );
  function note(x) {
    set("status", x || "");
    visible("status", !!x);
  }
  function fail(e) {
    if (e?.name === "AbortError") return;
    const text = e?.message ?? String(e);
    note(text);
    if (!hit) set("wait", text);
  }
  let lastProgress = -1;
  addEventListener("studyload", (e) => {
    if (loaded) return;
    const { count, total } = e.detail;
    const done = Math.round((100 * count) / total);
    if (done === lastProgress) return;
    lastProgress = done;
    $("progress").style.width = done + "%";
    set("net", tr("Opening", "载入中") + " " + done + "%");
    if (busy && phase === "read")
      set(
        "askLabel",
        done === 100
          ? tr("Reading…", "读取中…")
          : tr("Opening readers", "载入模型") + " " + done + "%",
      );
  });
  function control() {
    const active = !busy && !!api;
    for (const el of $$(
      "[data-tab],#examples button,#question,#codes,#photo,#layout,#draftFile,#mode,#through,#crop,#tryPrint,#lang,#toCode,#edit,#saveQ,#saveAtlas,#editOut,#asQ,#saveA,#saveDraft,#resume",
    ))
      el.disabled = !active;
    $("about").disabled = $("credits").disabled = !active;
    $("ask").disabled = busy;
    $("write").disabled = !active || !ink || (tab === "draft" && !!bundle);
    $("mode").disabled = !active || !entry || tab === "draft";
    visible("mode", !!entry && tab !== "draft");
    $("resume").disabled = !active || !bundle || !output;
    $("editOut").disabled = $("saveA").disabled =
      !active || !output?.events.some((e) => e.cells.length);
    $("asQ").disabled =
      $("editOut").disabled ||
      output.events.reduce((n, e) => n + e.cells.length, 0) > 1020;
    $("toCode").disabled = !active || !seen?.ids;
    set("askLabel", phase === "read" ? tr("Reading…", "读取中…") : runLabel());
    visible("cancel", phase === "write");
    visible("write", phase !== "write");
  }
  async function run(key, fn) {
    if (busy) return;
    busy = true;
    phase = key;
    abort = false;
    note(null);
    control();
    try {
      if (!api) api = await window.EquiSymbolStudy.open();
      await fn();
    } catch (e) {
      fail(e);
    } finally {
      busy = false;
      phase = null;
      control();
    }
  }
  function save(blob, title) {
    const url = URL.createObjectURL(blob),
      a = element("a");
    a.href = url;
    a.download = "EquiSymbol-" + title + ".png";
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 15000);
  }
  function canvas(g, el = element("canvas")) {
    el.width = g.width;
    el.height = g.height;
    el.getContext("2d").putImageData(
      new ImageData(new Uint8ClampedArray(g.rgba), g.width, g.height),
      0,
      0,
    );
    return el;
  }
  function sheetView(g, caption) {
    const el = element("figure");
    el.append(canvas(g), element("figcaption", caption));
    return el;
  }
  function commons(r) {
    const u = new URL(r.page);
    if (u.protocol !== "https:" || u.hostname !== "commons.wikimedia.org")
      throw Error("Invalid illustration source");
    const a = element("a", tr("Source ↗", "出处 ↗"));
    a.href = u.href;
    a.rel = "noreferrer noopener";
    a.target = "_blank";
    return a;
  }
  function sourceNote(r) {
    const p = element(
      "p",
      r.file + " · " + r.creator + " · " + r.license + " ",
      "note",
    );
    p.append(commons(r));
    return p;
  }
  function showModal(caption, ...children) {
    set("caption", caption);
    $("detail").replaceChildren(...children);
    $("viewer").showModal();
  }
  function physical(g, k, fn, flags) {
    const btn = action(null, fn, "cell " + flags);
    label(btn, "#" + (k + 1) + " · " + g.width + " × " + g.height);
    btn.append(canvas(g));
    return btn;
  }
  function clearAnswer() {
    output = bundle = null;
    $("outstrip").replaceChildren();
    $("used").replaceChildren();
    $("events").replaceChildren();
    set("reading", "");
    set("stop", "");
    set("outcodes", "");
    visible("answer", false);
    visible("trace", true);
    visible("continue", true);
  }
  function emptyAtlas(msg = idleLabel()) {
    visible("selection", false);
    visible("waiting", true);
    set("wait", msg);
    $("forms").replaceChildren();
    $("all").replaceChildren();
    $("subject").replaceChildren();
  }
  function reset() {
    ink = hit = entry = output = seen = scan = null;
    custom = false;
    emptyAtlas();
    clearAnswer();
    visible("input", false);
    notice();
    control();
  }
  function notice() {
    if (tab === "draft" && bundle) {
      set(
        "writerNote",
        tr(
          "Draft loaded. Continue from the saved decisions below.",
          "草稿已载入，可从下方保存的步骤继续写。",
        ),
      );
      return;
    }
    const msg =
      entry && $("mode").value === "page"
        ? tr(
            "The writer sees the full entry and your question. It chooses which pictures to quote and which marks to draw.",
            "模型看到完整词条和问题，自行选择引用哪些图片、画出哪些字形。",
          )
        : tr(
            "The writer sees the question alone. Its own marks can be incomplete or wrong.",
            "模型只看到问题。它写出的字形可能不完整或有误。",
          );
    set("writerNote", msg);
  }
  function markSample(k) {
    example = k;
    for (const el of $$("#examples [data-example]"))
      el.setAttribute("aria-pressed", String(el.dataset.example === k));
  }
  function setTab(k, clear = true) {
    tab = k;
    for (const el of $$("[data-tab]"))
      el.setAttribute("aria-pressed", String(el.dataset.tab === k));
    for (const el of $$("[data-mode]")) el.hidden = el.dataset.mode !== k;
    if (clear) {
      reset();
      note(null);
    }
    control();
  }
  function choose(k) {
    setTab("text");
    markSample(k);
    $("question").value = prompts[k][zh ? 2 : 1];
  }
  function fileLabel() {
    set(
      "fileName",
      fileTitle ||
        (photo?.name ??
          tr("Choose a page or paste an image", "选择书页或粘贴图片")),
    );
    set(
      "draftName",
      $("draftFile").files[0]?.name || tr("Open a draft PNG", "打开草稿 PNG"),
    );
  }
  function translate() {
    document.documentElement.lang = tr("en", "zh-Hans");
    document.title = "EquiSymbol · " + tr("Glyph study", "字形研习");
    for (const [el, en] of names) el.textContent = zh ? t[el.dataset.t] : en;
    set("lang", tr("中文", "English"));
    set("writerSize", tr("4.11 M writer weights", "411 万书写参数"));
    set(
      "net",
      loaded ? tr("Runs locally", "本地运行") : tr("Preparing", "载入中"),
    );
    label($("about"), tr("About", "说明"));
    label($("crop"), tr("Choose a picture", "上传图片"));
    label($("question"), tr("Question", "输入问题"));
    label($("saveAtlas"), tr("Save the atlas reply", "保存字形册回答"));
    label($("codes"), tr("Content IDs", "内容编号"));
    label($("mode"), tr("Writer context", "书写上下文"));
    label($("layout"), tr("Image handling", "图片读取方式"));
    for (const el of $$("[data-close]")) label(el, tr("Close", "关闭"));
    fileLabel();
    notice();
    control();
  }
  function boxView() {
    const info = scan?.report;
    visible("measure", !!info);
    if (!info) return;
    const src = scan.original;
    const c = canvas(src, $("page"));
    const ctx = c.getContext("2d");
    if (info.hits) {
      ctx.strokeStyle = "#b34f32";
      ctx.lineWidth = Math.max(1, Math.round(src.width / 680));
      for (const h of info.hits) {
        const [l, t, r, b] = h.box;
        ctx.strokeRect(l, t, r - l, b - t);
      }
      const n = info.hits.filter((h) => h.slot === null).length;
      set(
        "boxes",
        tr(
          info.bands.length +
            " lines · " +
            info.hits.length +
            " crops · " +
            n +
            " unassigned",
          info.bands.length +
            " 行 · " +
            info.hits.length +
            " 处切片 · " +
            n +
            " 个未编码",
        ),
      );
    } else set("boxes", info.route + " · " + src.width + " × " + src.height);
  }
  function stream() {
    visible("input", !!ink);
    if (!ink) return;
    placeMeasurement();
    boxView();
    set("count", ink.length + tr(" marks", " 个字形"));
    const cells = ink.map((g, i) =>
      physical(
        g,
        i,
        () => inspect(i, false),
        [
          hit?.selection.position === i ? "selected" : "",
          seen.cells[i].ids === null ? "opaque" : "",
        ].join(" "),
      ),
    );
    $("instrip").replaceChildren(...cells);
    const pointer = hit
      ? tr(
          "The reader selected mark " + (hit.selection.position + 1) + ". ",
          "阅读器选中了第 " + (hit.selection.position + 1) + " 个字形。",
        )
      : "";
    set(
      "inputHint",
      (custom ? tr("Edited stream. ", "已修改字形流。") : "") +
        pointer +
        tr(
          "Select a mark to inspect or replace it.",
          "点选任意字形查看或替换。",
        ),
    );
    const alt = hit
      ? hit.view.map((g, i) =>
          physical(
            g,
            i,
            () => inspect(i, false),
            i === hit.selection.position ? "selected" : "",
          ),
        )
      : [];
    $("converted").replaceChildren(...alt);
    $("compare").querySelector(".hint").hidden = !hit;
    set(
      "deskMeta",
      hit
        ? tr(
            hit.routes.filter((v) => v === "converted").length +
              " marks redrawn in the atlas font, " +
              hit.scaled.filter(Boolean).length +
              " resized. The writer keeps the original stream.",
            hit.routes.filter((v) => v === "converted").length +
              " 个字形改用字形册字体，" +
              hit.scaled.filter(Boolean).length +
              " 个调整尺寸。书写模型保留原字形流。",
          )
        : "",
    );
    set("tokens", idsOf(seen.cells));
  }
  function selectedImage(item) {
    const g = item.image;
    if (!g) return;
    const row = element("div", undefined, "spread");
    row.append(
      sheetView(
        g,
        title(item.stage, true) + " · " + g.width + " × " + g.height,
      ),
    );
    const saveIt = action(tr("Save image", "保存原图"), () =>
      run("save", async () => save(await api.png(g), "form")),
    );
    const use = action(tr("Use as input", "用作输入"), () => {
      if (!busy) {
        $("viewer").close();
        useCells([g]);
      }
    });
    const controls = element("div", undefined, "links");
    controls.append(use, saveIt);
    showModal(title(item.stage), row, sourceNote(item.record), controls);
  }
  function sourceRow(p) {
    const item = { ...p, image: entry.cells[p.position] };
    const el = element("div", undefined, "entry");
    const icon = action(null, () => selectedImage(item), "");
    label(icon, title(p.stage));
    icon.append(canvas(item.image));
    const details = element("div");
    details.append(
      element("h3", title(p.stage)),
      element("p", p.record.file + " · " + p.record.license, "note"),
    );
    el.append(icon, details, commons(p.record));
    return el;
  }
  function comparisons() {
    const block = $("visualMatches");
    block.replaceChildren();
    block.hidden = true;
    if (!hit || hit.subject) return;
    const x = hit.exact;
    if (x) {
      block.append(
        element("h3", tr("Matching source image", "相同的来源图像")),
        element("p", x.head + " · " + title(x.stage)),
        sourceNote(x.record),
      );
      block.hidden = false;
      return;
    }
    if (
      !hit.alternatives.length ||
      (ink.length !== 1 && seen?.cells[hit.selection.position]?.ids)
    )
      return;
    const list = element("div", undefined, "matches");
    for (const item of hit.alternatives) {
      const cand = element("div");
      cand.append(
        element("span", item.head),
        element("small", item.score.toFixed(3)),
      );
      list.append(cand);
    }
    const explain = tr(
      "Cosine similarity measures appearance. No candidate was substituted into your question.",
      "余弦相似度只比较外观。没有将候选字代入问题。",
    );
    block.append(
      element("h3", tr("Nearby shapes", "外观相近的字形")),
      list,
      element("p", explain, "note"),
    );
    block.hidden = false;
  }
  function placeMeasurement() {
    const far = !hit?.subject && !!scan;
    const node = $("measure"),
      slot = far ? $("sampleView") : $("smallView");
    if (node.parentElement !== slot) slot.append(node);
    visible("sampleView", far);
    set("measureText", tr("Observed marks", "识别结果"));
    set("measured", far && seen ? namesOf(seen.cells) : "");
  }
  function renderAtlas() {
    if (!hit) {
      emptyAtlas(
        ink
          ? tr(
              "No atlas lookup. The original marks remain available to the writer.",
              "未查询字形册。书写模型仍能读取原字形。",
            )
          : idleLabel(),
      );
      return;
    }
    visible("selection", true);
    visible("waiting", false);
    const { subject, selection } = hit;
    $("subject").replaceChildren(canvas(ink[selection.position]));
    set(
      "head",
      subject
        ? subject.head + "  " + (subject.pron || "")
        : tr("No matching entry", "未匹配到词条"),
    );
    set(
      "gloss",
      subject
        ? subject.meaning ||
            tr("No English gloss recorded.", "未收录英文释义。")
        : tr(
            "The selected picture does not match a printed heading.",
            "所选图形未匹配到印刷字头，保留原图。",
          ),
    );
    $("forms").replaceChildren();
    $("forms").classList.toggle("single", selection.items.length === 1);
    for (const [j, item] of selection.items.entries()) {
      const slot = element("figure", undefined, "plateview"),
        tag = element("figcaption"),
        board = action(null, () => selectedImage(item), "board");
      label(board, title(item.stage));
      board.append(element("span", rank(j + 1), "badge"));
      if (item.image) board.append(canvas(item.image));
      else {
        board.disabled = true;
        board.append(
          element(
            "span",
            tr("No image in this edition", "本版缺图"),
            "missing",
          ),
        );
      }
      tag.append(
        element("strong", title(item.stage)),
        document.createTextNode(title(item.stage, true)),
      );
      slot.append(board, tag);
      $("forms").append(slot);
    }
    visible("saveAtlas", !!subject);
    visible("forms", !!subject);
    comparisons();
    set(
      "atlasNote",
      subject
        ? tr(
            "The reader chose the order. The drawings come from Wikimedia Commons. Select one for its source.",
            "阅读器决定顺序，字形图来自维基共享资源。点选图片可查看出处。",
          )
        : tr("No illustrated page was added.", "未添加图文页。"),
    );
    $("all").replaceChildren(...(entry?.plates || []).map(sourceRow));
    visible("directory", !!entry);
  }

  function busyText(msg) {
    set("stop", msg);
    visible("answer", true);
  }
  function findCell(j) {
    let n = 0;
    for (const [i, event] of output.events.entries()) {
      if (n + event.cells.length > j) return { i, offset: j - n, event };
      n += event.cells.length;
    }
    throw Error("Unknown reply position");
  }
  function inspect(i, reply) {
    if (busy || !ink) return;
    const ref = reply ? findCell(i) : null;
    const g = reply ? ref.event.cells[ref.offset] : ink[i];
    const code = (reply ? output.names : seen).cells[i];
    const row = element("div", undefined, "spread");
    if (!reply && scan?.report.positions) {
      const index = scan.report.positions[i];
      if (index != null) {
        const orig = scan.report.hits[index].original;
        row.append(sheetView(orig, tr("Original crop", "原始切片")));
      }
    }
    row.append(
      sheetView(
        g,
        (reply ? tr("Reply", "回答") : tr("Writer", "书写模型")) +
          " · " +
          g.width +
          " × " +
          g.height,
      ),
    );
    if (hit && !reply)
      row.append(sheetView(hit.view[i], tr("Atlas", "字形册")));
    const p = element(
      "p",
      code.value === null
        ? tr(
            "No unique reading. The picture is still available.",
            "无法唯一识别，仍保留图形。",
          )
        : tr("Exact reading ", "精确识别 ") +
            JSON.stringify(code.value) +
            " · " +
            code.ids.join(" "),
    );
    const change = element("div", undefined, "edit");
    const field = element("input");
    field.type = "text";
    field.placeholder = reply
      ? tr("One character", "输入一个字符")
      : tr("Text or a single mark", "可输入一个或多个字");
    field.maxLength = reply ? 2 : 1024;
    const position = element("select");
    if (!reply) {
      label(position, tr("Where to put the new marks", "字形的插入位置"));
      for (const [value, title] of [
        ["replace", tr("Replace this mark", "替换当前字形")],
        ["before", tr("Insert before", "在前面插入")],
        ["after", tr("Insert after", "在后面插入")],
      ])
        position.append(new Option(title, value));
      change.append(position);
    }
    label(field, field.placeholder);
    const replace = async (cell, force = false) => {
      $("viewer").close();
      if (!reply) {
        const next = ink.slice();
        const mode = force ? "replace" : position.value;
        next.splice(
          i + Number(mode === "after"),
          Number(mode === "replace"),
          ...(Array.isArray(cell) ? cell : [cell]),
        );
        await accept(next, true);
      } else {
        const history = structuredClone(output.events.slice(0, ref.i + 1));
        const block = history[ref.i];
        block.cells[ref.offset] = cell;
        // An edited mark is visible feedback. It no longer has a source address.
        history[ref.i] = { action: "ink", cells: block.cells };
        await present(history, "edited", null, []);
        set(
          "writerNote",
          tr(
            "The edited prefix ends here. Continue to generate the next marks.",
            "已保留修改后的前缀，点击续写生成后面的字形。",
          ),
        );
      }
    };
    const changeText = action(
      reply ? tr("Replace", "替换") : tr("Apply", "确认"),
      () => {
        if (!field.value || (reply && Array.from(field.value).length !== 1)) {
          field.setCustomValidity(
            reply
              ? tr("Use a single character.", "请只输入一个字符。")
              : tr("Enter text.", "请输入文字。"),
          );
          field.reportValidity();
          return;
        }
        run("edit", async () => {
          const cells = await api.prepare(field.value);
          return replace(reply ? cells[0] : cells);
        });
      },
    );
    field.oninput = () => field.setCustomValidity("");
    field.onkeydown = (e) => {
      if (e.key === "Enter" && !e.isComposing) {
        e.preventDefault();
        changeText.click();
      }
    };
    const choose = element(
      "label",
      reply
        ? tr("Replace with a picture", "用一张图片替换")
        : tr("Choose a picture for one mark", "选一张图片作为一个字形"),
      "upload",
    );
    const input = element("input");
    input.type = "file";
    input.accept = "image/png,image/jpeg,image/webp";
    input.onchange = () => {
      if (input.files[0])
        run("edit", async () => replace(await api.mark(input.files[0])));
    };
    choose.append(input);
    change.append(field, changeText, choose);
    const buttons = element("div", undefined, "links");
    buttons.append(
      action(
        tr("Save mark", "保存字形"),
        () => run("save", async () => save(await api.png(g), "mark")),
        "",
      ),
    );
    if (!reply && ink.length > 1)
      buttons.append(
        action(
          tr("Remove mark", "移除这个字形"),
          () => run("edit", () => replace([], true)),
          "",
        ),
      );
    if (!reply && scan?.report.positions?.[i] != null) {
      const original = scan.report.hits[scan.report.positions[i]].original;
      buttons.append(
        action(
          tr("Keep original crop", "使用原始切片"),
          () => run("edit", () => replace(original, true)),
          "",
        ),
      );
    }
    showModal(
      tr("Mark ", "字形 ") + (i + 1),
      row,
      p,
      buttons,
      element(
        "p",
        reply
          ? tr(
              "Replacing this mark will discard later decisions.",
              "替换后将舍弃这一步之后的内容。",
            )
          : tr(
              "Editing this cell makes a new visual question.",
              "修改后会生成新的图形问题。",
            ),
        "note",
      ),
      change,
    );
  }
  function renderAnswer() {
    if (!output) return;
    const { events, names, stop, ms, plates } = output;
    visible("answer", true);
    visible("continue", true);
    visible("trace", true);
    const group = events.flatMap((e) => e.cells.map((g) => ({ g, e })));
    $("outstrip").replaceChildren(
      ...group.map(({ g, e }, i) =>
        physical(
          g,
          i,
          () => inspect(i, true),
          (e.action === "lift" ? "quoted " : "") +
            (names.cells[i].ids === null ? "opaque " : "") +
            (Math.max(g.width, g.height) > 60 ? "plate" : ""),
        ),
      ),
    );
    set("reading", namesOf(names.cells));
    const states = {
      eos: tr("Ended", "自然结束"),
      limit: tr("Decision limit", "达到步数上限"),
      width: tr("Length limit", "达到宽度上限"),
      loaded: tr("Saved prefix", "已载入前缀"),
      edited: tr("Edited prefix", "修改后的前缀"),
    };
    const n = events.filter((x) => x.action === "lift").length;
    const count = names.cells.filter((r) => r.ids === null).length;
    const status = [
      states[stop],
      tr(events.length + " decisions", events.length + " 步"),
      tr(n + " quotations", n + " 处引用"),
    ];
    if (ms) status.push(Math.round(ms.total) + " ms");
    if (plates.length)
      status.push(
        tr(
          plates.length + " lifted illustrations",
          plates.length + " 幅引用图片",
        ),
      );
    if (count)
      status.push(
        tr(
          "◩ No unique code for " + count + " marks",
          "◩ 表示 " + count + " 个无唯一编码的字形",
        ),
      );
    set("stop", status.join(" · "));
    set("outcodes", idsOf(names.cells));
    const list = events.map((e) => {
      const o = e.origin;
      const range = o
        ? " · " + o.section + " [" + o.first + ", " + o.stop + ")"
        : "";
      return element("li", e.action + " · " + e.cells.length + range);
    });
    $("events").replaceChildren(...list);
    $("used").replaceChildren(
      ...bundle.question.map((g, i) =>
        physical(
          g,
          i,
          () => {
            if (busy) return;
            const figure = element("div", undefined, "spread");
            figure.append(sheetView(g, g.width + " × " + g.height));
            const record = bundle.sheet.plates.find(
              (t) => t.position === i,
            )?.record;
            showModal(
              tr("Position ", "位置 ") + i,
              figure,
              ...(record ? [sourceNote(record)] : []),
            );
          },
          bundle.sheet.plates.some((t) => t.position === i) ? "plate" : "",
        ),
      ),
    );
    const top = events.length - (events.at(-1)?.action === "halt" ? 1 : 0);
    $("through").max = top;
    $("through").value = Math.min(top, 255);
  }
  async function present(events, stop, ms, plates) {
    const names = await api.read(events);
    output = { events, names, stop, ms, plates };
    renderAnswer();
    control();
  }
  async function generate(resume = false) {
    if (!ink) return;
    const n = resume ? $("through").valueAsNumber : 0;
    if (
      resume &&
      (!Number.isSafeInteger(n) ||
        n < 0 ||
        n > Number($("through").max) ||
        n > 255)
    )
      throw Error(
        tr(
          "Keep at most 255 decisions from this prefix.",
          "最多保留前缀的 255 步。",
        ),
      );
    const history = resume ? output.events.slice(0, n) : [];
    const old = bundle;
    const assembled = resume
      ? bundle
      : await api.compose(ink, entry ? $("mode").value : "question", hit);
    if (abort) return;
    const el = $("outstrip");
    el.replaceChildren();
    visible("continue", false);
    visible("trace", false);
    set("reading", "");
    busyText(tr("Writing from the visible marks…", "正在根据字形书写…"));
    let ticks = 0;
    function show(event) {
      if (abort) return;
      for (const g of event.cells)
        el.append(
          physical(
            g,
            ticks++,
            null,
            (event.action === "lift" ? "quoted " : "") +
              (Math.max(g.width, g.height) > 60 ? "plate" : ""),
          ),
        );
      el.scrollTop = el.scrollHeight;
    }
    history.forEach(show);
    try {
      const { result, plates } = await api.write(assembled, {
        history,
        maximum: Math.min(192, 256 - n),
        onEvent: show,
      });
      if (abort) throw new DOMException("Stopped", "AbortError");
      const all = history.concat(result.events);
      const prior = (resume ? output.plates : []).filter((p) => p.event < n);
      bundle = assembled;
      await present(
        all,
        result.stop,
        result.ms,
        prior.concat(plates.map((p) => ({ ...p, event: p.event + n }))),
      );
    } catch (e) {
      bundle = old;
      if (output) renderAnswer();
      else clearAnswer();
      throw e;
    }
  }
  async function accept(input, edited = false, scanned = null) {
    const q = await api.prepare(input);
    if (q.length > 1020)
      throw Error(
        tr(
          "Use at most 1,020 glyphs for the writer.",
          "书写器最多处理 1,020 个字形。",
        ),
      );
    const codes = await api.name(q);
    clearAnswer();
    ink = q;
    seen = codes;
    custom = edited;
    scan = scanned;
    if (edited) {
      setTab("ink", false);
      markSample(null);
    }
    hit = entry = null;
    stream();
    emptyAtlas(tr("Reading the marks…", "正在读取字形…"));
    if (q.length <= 320) {
      try {
        hit = await api.lookup(ink);
        if (hit.subject) entry = await api.page(hit.selection.row);
        loaded = true;
      } catch (e) {
        fail(e);
      }
    }
    renderAtlas();
    stream();
    notice();
    document.body.dataset.ready = String(loaded);
    set(
      "net",
      loaded
        ? tr("Runs locally", "本地运行")
        : tr("Writer ready", "书写模型已载入"),
    );
    if (q.length > 320)
      set(
        "wait",
        tr(
          "Use at most 320 marks for the atlas. The writer can read this longer question directly.",
          "字形册最多接受 320 个字形。较长的问题可直接交给书写模型。",
        ),
      );
  }
  function useCells(cells) {
    return run("read", () => accept(cells, true));
  }
  function tokens(text) {
    const s = text.trim();
    if (!/^\d+(?:(?:\s*,\s*|\s+)\d+)*$/.test(s))
      throw Error(
        tr(
          "Use spaces or commas between the numbers.",
          "编号之间请用空格或逗号分隔。",
        ),
      );
    const list = s.split(/[\s,]+/).map(Number);
    if (list.length > 16384 || list.some((n) => n >= 16368))
      throw Error(
        tr(
          "Use native content IDs from 0 to 16367.",
          "编号范围为 0 至 16367。",
        ),
      );
    return list;
  }
  async function readInput() {
    if (tab === "text") {
      const s = $("question").value;
      if (!s.trim()) throw Error(tr("Enter a question.", "请输入问题。"));
      return accept(s);
    }
    if (tab === "tokens") return accept({ tokens: tokens($("codes").value) });
    if (tab === "ink") return accept(ink, true);
    if (tab === "image") {
      if (!photo) throw Error(tr("Choose a picture first.", "请先选择图片。"));
      const measured = await api.scan(photo, $("layout").value);
      return accept(measured.cells, false, measured);
    }
    const file = $("draftFile").files[0];
    if (!file) throw Error(tr("Choose a draft first.", "请先选择草稿。"));
    const draft = await api.openDraft(file);
    clearAnswer();
    hit = entry = scan = null;
    ink = draft.question;
    seen = await api.name(ink);
    bundle = {
      ...draft,
      sheet: { plates: [], cells: [], row: null },
      original: ink,
      offset: 0,
    };
    await present(draft.history, "loaded", null, []);
    renderAtlas();
    stream();
    notice();
    set(
      "wait",
      tr(
        "This draft already contains its original input. Continue below.",
        "此草稿已包含原始输入。可在下方续写。",
      ),
    );
  }
  function readNow() {
    return run("read", readInput);
  }
  function pickFile(f) {
    if (!f || busy) return;
    setTab("image");
    photo = f;
    fileTitle = null;
    fileLabel();
    return readNow();
  }
  function openInfo() {
    const facts = [
      tr(
        "The atlas uses a trained visual reader to select a heading and the order of stages. It looks up the exact print of that sign. Its English gloss and pronunciation come from Unihan. The images are modern drawings from Wikimedia Commons. Gaps denote missing illustrations.",
        "阅读器从图像中选择字头与时代顺序，再以字形精确匹配词条。英语释义和读音来自 Unihan。配图是维基共享资源中的现代摹本，空缺表示该版未收图。",
      ),
      tr(
        "The separate writer gets pixels. With an entry it sees all available drawings in catalogue order, without the gloss, pronunciation or the reader’s predicted order. It can draw a mark or quote an input interval. Green underlines indicate quotations.",
        "独立的书写模型只接收图形。选择附上词条时，它能看到按目录顺序排列的所有可用字形图。释义、读音和阅读器预测的顺序均未传入。模型可以画图或引用一段输入，绿线标出引用。",
      ),
      tr(
        "Readings use exact matches. An unassigned picture has no forced text. Inputs never leave the page. The writer is experimental and may make mistakes, repeat or reach its limit.",
        "只对精确匹配的图形显示读音编码。没有唯一编码的图形仍可阅读。输入不会离开此页面。书写模型仍在实验中，可能出错、重复或到达步数上限。",
      ),
      tr(
        "The visual writer has 4,107,678 weights. The camera has 908,352 and the line detector has 247,220. These figures exclude the atlas, picture banks and token tables.",
        "书写参数 4,107,678 个，视觉编码器参数 908,352 个，行检测器参数 247,220 个。三者均不计字形册、图集和编码表。",
      ),
    ];
    const p = element("a", tr("Methods and evidence ↗", "方法与证据 ↗"));
    p.href =
      "https://github.com/lachlanchen/EquiSymbol/tree/main/evidence/stream-v1/ilm/model/atlas";
    p.target = "_blank";
    p.rel = "noopener noreferrer";
    $("origin").replaceChildren(
      ...facts.map((x) => element("p", x)),
      p,
      element("code", api.pen.card.display + " · " + api.pen.card.sha256),
    );
    $("information").showModal();
  }
  async function attachCredits() {
    if (!api || credits) return;
    const panel = $("information");
    try {
      credits = await api.libraryInfo();
      set("notice", credits.notice);
      const toggle = $("sourceList").parentElement;
      const list = () => {
        if (toggle.open && !$("sourceList").childElementCount) {
          $("sourceList").append(...credits.credits.map(sourceNote));
        }
      };
      toggle.ontoggle = list;
      list();
    } catch (e) {
      set("notice", e.message);
    }
  }
  for (const [k, s] of Object.entries(prompts)) {
    const button = action(
      s[0],
      () => {
        if (!busy) {
          choose(k);
          readNow();
        }
      },
      "",
    );
    button.dataset.example = k;
    $("examples").append(button);
  }
  for (const el of $$("[data-tab]"))
    el.onclick = () => {
      if (!busy) setTab(el.dataset.tab);
    };
  for (const el of $$("[data-close]"))
    el.onclick = () => el.closest("dialog").close();
  for (const field of [$("question"), $("codes")]) {
    field.oninput = () => {
      reset();
      markSample(null);
    };
    field.onkeydown = (e) => {
      if (!e.isComposing && e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        readNow();
      }
    };
  }
  on("ask", readNow);
  on("crop", () => {
    setTab("image");
    $("photo").click();
  });
  $("photo").onchange = (e) => pickFile(e.target.files[0]);
  $("layout").onchange = () => {
    if (photo) {
      reset();
      readNow();
    }
  };
  $("draftFile").onchange = () => {
    fileLabel();
    if ($("draftFile").files[0]) readNow();
  };
  document.addEventListener("paste", (e) => {
    if (
      !busy &&
      !document.querySelector("dialog[open]") &&
      e.clipboardData.files[0]?.type.startsWith("image/")
    ) {
      e.preventDefault();
      pickFile(e.clipboardData.files[0]);
    }
  });
  document.addEventListener("dragover", (e) => {
    if (e.dataTransfer.types.includes("Files")) {
      e.preventDefault();
      $("drop").classList.add("drag");
    }
  });
  document.addEventListener("dragleave", () =>
    $("drop").classList.remove("drag"),
  );
  document.addEventListener("drop", (e) => {
    if (!e.dataTransfer.files.length) return;
    e.preventDefault();
    $("drop").classList.remove("drag");
    if (!busy && !document.querySelector("dialog[open]"))
      pickFile(e.dataTransfer.files[0]);
  });
  on("tryPrint", () => {
    if (busy) return;
    const data = samples()[zh ? "hill" : "noon"];
    photo = new Blob([Uint8Array.from(atob(data), (c) => c.charCodeAt(0))], {
      type: "image/png",
    });
    fileTitle = tr("English sample", "中文示例");
    fileLabel();
    $("layout").value = "lines";
    reset();
    readNow();
  });
  on("lang", () => {
    if (busy) return;
    zh = !zh;
    const u = new URL(location.href);
    u.searchParams.set("lang", zh ? "zh" : "en");
    try {
      history.replaceState(null, "", u);
    } catch {}
    translate();
    renderAtlas();
    stream();
    renderAnswer();
    if (!hit && ink) notice();
  });
  on("toCode", () => {
    if (!seen?.ids) return;
    $("codes").value = seen.ids.join(" ");
    setTab("tokens");
    readNow();
  });
  on("edit", () => inspect(hit?.selection.position ?? 0, false));
  on("editOut", () => inspect(0, true));
  on("asQ", () => useCells(output.events.flatMap((e) => e.cells)));
  on("saveQ", () =>
    run("save", async () => save(await api.save(ink), "input")),
  );
  on("saveAtlas", () =>
    run("save", async () => save(await api.save(hit.selection.reply), "atlas")),
  );
  on("saveA", () =>
    run("save", async () =>
      save(await api.save(output.events.flatMap((e) => e.cells)), "answer"),
    ),
  );
  on("saveDraft", () =>
    run("save", async () =>
      save(await api.saveDraft({ ...bundle, history: output.events }), "draft"),
    ),
  );
  on("write", () => run("write", () => generate()));
  on("resume", () => run("write", () => generate(true)));
  on("cancel", () => {
    abort = true;
    api.cancel();
  });
  $("mode").onchange = () => {
    clearAnswer();
    notice();
    control();
  };
  for (const id of ["about", "credits"])
    on(id, () => {
      if (api) {
        openInfo();
        attachCredits();
      }
    });
  visible("fixture", demo);
  choose(initial);
  translate();
  set("wait", tr("Opening the readers…", "正在载入阅读器…"));
  readNow();
})();
