// The examples contain inputs only. Every emitted decision comes from the worker.
(() => {
  "use strict";
  const pen = window.EquiSymbolWriter,
    $ = (id) => document.getElementById(id),
    all = (q) => Array.from(document.querySelectorAll(q));
  const options = new URLSearchParams(location.search);
  let zh =
    options.get("lang") === "zh" ||
    (!options.has("lang") && /^zh/i.test(navigator.language));
  const translations = {
    lab: "视觉语言",
    about: "模型说明",
    title: "字形书写",
    subtitle: "给模型一行字，查看它画出的笔迹和从原图中选取的字形。",
    input: "输入",
    reset: "清空",
    text: "文字",
    image: "图片",
    tokens: "编码",
    question: "问题或指令",
    try: "试试",
    translation: "翻译",
    reading: "阅读",
    sum: "加法",
    qimage: "问题图片",
    upload: "选择一行印刷文字或字形表",
    whole: "把整张图片作为一个字形",
    native: "原生内容编码",
    encode: "使用文字栏里的编码",
    extra: "添加原文或图片",
    sfile: "添加原文图片",
    remove: "移除原文",
    stream: "输入字形",
    limit: "步数上限",
    run: "开始书写",
    output: "字形回答",
    save: "保存图片",
    draft: "草稿",
    downloadDraft: "保存草稿",
    openDraft: "打开 PNG 草稿",
    keep: "保留到第几步",
    draftNote:
      "草稿保存了问题、原文和每步的字形。你可以改字或直接续写。请使用原始大小的 PNG 文件。",
    pending: "模型将在这里书写。",
    close: "关闭",
    resume: "从这里续写",
    optional: "可识别的字形",
    reveal: "显示文字",
    bytes: "原生字节编码",
    private: "仅在本机运行",
    caution: "研究模型可能读错、重复或编造答案。",
    instructions: "怎样使用",
    credits: "字体及授权",
    api: "浏览器接口",
    design:
      "输入的文字和原生编码先变成图片。模型分别观察细节和轮廓，再结合整页预测下一个动作。它可以画出一个字形、选取原图里的一段内容，或结束回答。编码只在需要查看文字时才会用到。",
    how: "每次书写独立进行。点击回答中的一个字形，可从该步继续写，或先用一个字符替换它。边框标记保留的历史。紫色短线表示手动修改。下载的图片可以再次作为输入。字节编码按字形逐个给出，未进行子词合并。",
    scope:
      "输入总长度连同结构标志不得超过 1,024 个位置。回答和保留的历史合计最多 256 步。自动切分适合对比度高的单栏印刷文字。竖排和粘连的字可能切错。框内的十六进制数字是缺少字形的字符。这个版本没有接入外部词典，模型发出的查找请求会显示在结果中。",
  };
  const copy = {
    instructions: "How to use it",
    design:
      "Typed text and native tokens first become pictures. The model measures detail and outline, reads the whole page and predicts each action. It can draw a mark, copy a strip from the page or stop. Reading the reply as text is a separate, optional step.",
    how: "Each run is independent. Select a mark to continue after its step or to replace it first. Outlines indicate retained history. A violet line marks an edit. Saved PNG sheets can be used as input. Output IDs use native byte pieces without subword merges.",
    scope:
      "The input fits 1,024 positions including turn markers. The reply and any retained prefix share 256 steps. Automatic cuts work best on high-contrast single-column print. Vertical and joined glyphs can be split incorrectly. A hexadecimal box represents a character outside the press. This edition displays lookup requests and has no external dictionary.",
  };
  const tr = (en, cn) => (zh ? cn : en);
  const originals = new Map(
    all("[data-i]").map((n) => [n, copy[n.dataset.i] || n.textContent]),
  );
  const examples = {
    picture: ["Translate into English.\n这是一张图片。", ""],
    passage: [
      "Where does the train stop?",
      "At six the train stops at Pine Street.",
    ],
    sum: ["17 + 8 =", ""],
  };
  let tab = "text",
    busy = false,
    draft = null,
    present = null,
    active = null,
    selection = null,
    projection = null;
  let loaded = false,
    epoch = 0,
    snapshot = 0,
    delay,
    loadMs = null;
  function tell(message) {
    $("warning").hidden = !message;
    $("warning").textContent = message || "";
  }
  function promptError(e) {
    if (e.name !== "AbortError") tell(e.message || String(e));
  }
  function label() {
    $("status").textContent = busy
      ? tr("Writing", "书写中")
      : loaded
        ? tr("On device", "本机运行")
        : tr("Loading", "载入中");
    document.body.classList.toggle("loading", busy || !loaded);
    $("run").querySelector("span").textContent = busy
      ? tr("Stop", "停止")
      : tab === "draft"
        ? tr("Continue", "续写")
        : tr("Write", "开始书写");
    $("run").classList.toggle("interrupt", busy);
    $("run").disabled = false;
    all(".input :is(button,input,textarea,select)").forEach((n) => {
      if (n.id !== "run") n.disabled = busy;
    });
    $("reveal").disabled = busy || !present?.size;
    $("save").disabled = busy || !present?.size;
    $("withSource").hidden = tab === "draft";
    draftLabel();
    if ($("question-file").files[0])
      $("qfile").textContent = $("question-file").files[0].name;
    if ($("source-file").files[0])
      $("sfile").textContent = $("source-file").files[0].name;
  }
  function draftLabel() {
    const ready = !!(present && active && !busy);
    $("save-draft").disabled = !ready;
    $("draft-actions").hidden = !ready;
    if ($("draft-file").files[0])
      $("draft-name").textContent = $("draft-file").files[0].name;
    if (!ready) return;
    const count = selection
      ? Number(selection.dataset.index) + 1
      : present.events.filter((e) => e.action !== "halt").length;
    const text = active.source
      ? tr("Question + source", "问题和原文")
      : tr("Question", "问题");
    $("draft-scope").textContent =
      text +
      (selection
        ? tr(" · through step ", " · 保留到第 ") + count + tr("", " 步")
        : tr(" · ", " · ") +
          count +
          tr(count === 1 ? " step" : " steps", " 步"));
  }
  function translate() {
    document.documentElement.lang = zh ? "zh-Hans" : "en";
    for (const [el, en] of originals)
      el.textContent = zh ? translations[el.dataset.i] || en : en;
    $("language").textContent = zh ? "English" : "中文";
    $("q").placeholder = tr("Type a question", "请输入问题");
    $("source").placeholder = tr("Type or paste a passage", "粘贴或输入原文");
    $("replace").placeholder = tr("Optional replacement", "可选，替换一个字");
    $("ids").placeholder = "42, 75, 90";
    $("version").textContent = pen.card.display;
    $("cardinfo").textContent = [
      pen.card.display,
      pen.card.writer.toLocaleString("en") +
        " " +
        tr("writer weights", "个生成参数"),
      pen.card.eye.toLocaleString("en") +
        " " +
        tr("camera weights", "个视觉参数"),
      tr("Checkpoint SHA-256", "模型 SHA-256") + "  " + pen.card.sha256,
    ].join("\n");
    label();
    describe();
    if (selection !== null) focus(selection);
  }
  function canvas(g) {
    const el = document.createElement("canvas");
    el.width = g.width;
    el.height = g.height;
    const ctx = el.getContext("2d");
    ctx.putImageData(
      new ImageData(new Uint8ClampedArray(g.rgba), g.width, g.height),
      0,
      0,
    );
    el.style.objectFit = "contain";
    return el;
  }
  function highlight(i, j) {
    all("#incoming canvas").forEach((c, k) =>
      c.classList.toggle("selected", k >= i && k < j),
    );
  }
  function drawInput(question, source) {
    const node = $("incoming");
    node.replaceChildren();
    node.append(...question.map(canvas));
    if (source) {
      const line = document.createElement("div");
      line.className = "sep";
      node.append(line, ...source.map(canvas));
    }
    $("size").textContent = String(question.length + (source?.length || 0));
  }
  async function input() {
    if (tab === "draft") {
      const file = $("draft-file").files[0];
      if (!file) return null;
      if (draft?.file !== file) {
        const saved = await pen.openDraft(file);
        if (tab !== "draft" || $("draft-file").files[0] !== file) return null;
        draft = { file, ...saved };
        $("draft-controls").hidden = false;
        $("through").max = String(saved.history.length);
        $("through").value = String(saved.history.length);
        $("available").textContent = "/ " + saved.history.length;
      }
      const n = $("through").valueAsNumber;
      if (!Number.isInteger(n) || n < 0 || n > draft.history.length)
        throw Error(
          tr(
            "Choose a complete step between 0 and ",
            "请输入从 0 到以下上限的整数 ",
          ) + draft.history.length,
        );
      return {
        question: draft.question,
        source: draft.source,
        history: draft.history
          .slice(0, n)
          .map((e) => ({ ...e, restored: true })),
      };
    }
    let q,
      s = $("source").value,
      file = $("source-file").files[0];
    if (tab === "text") q = $("q").value;
    if (tab === "ids") {
      const raw = $("ids").value.trim();
      if (!raw) return null;
      if (!/^\d+(?:[,\s]+\d+)*$/.test(raw))
        throw Error(
          tr(
            "Use numbers separated by commas or spaces.",
            "请用空格或逗号分隔数字。",
          ),
        );
      q = { tokens: raw.split(/[,\s]+/).map(Number) };
    }
    if (tab === "page") {
      const img = $("question-file").files[0];
      if (!img) return null;
      q = (await pen.cut(img, $("whole").checked ? "mark" : "auto")).cells;
    }
    if (!q) return null;
    const source = [];
    if (s) source.push(s);
    if (file) source.push((await pen.cut(file)).cells);
    return {
      question: await pen.prepare(q),
      source: source.length ? await pen.prepare(...source) : null,
    };
  }
  function resetOutput() {
    $("events").replaceChildren();
    $("focus").hidden = true;
    present = projection = selection = active = null;
    highlight(0, 0);
    describe();
    label();
  }
  function changed() {
    if (busy) return;
    const k = ++snapshot;
    resetOutput();
    $("incoming").replaceChildren();
    $("size").textContent = "";
    tell("");
    clearTimeout(delay);
    delay = setTimeout(async () => {
      if (k !== snapshot || busy) return;
      try {
        const state = await input();
        if (state && k === snapshot && !busy) {
          drawInput(state.question, state.source);
          if (state.history) {
            active = state;
            present = {
              events: state.history,
              held: state.history.length,
              size: state.history.reduce((n, e) => n + e.cells.length, 0),
            };
            for (const [i, e] of state.history.entries()) show(e, i, true);
            label();
            describe();
          }
        }
      } catch (e) {
        if (k === snapshot && !busy) promptError(e);
      }
    }, 130);
  }
  function mode(which) {
    tab = which;
    all("[data-tab]").forEach((n) => {
      n.setAttribute("aria-pressed", String(tab === n.dataset.tab));
      $(n.dataset.tab + "-pane").hidden = tab !== n.dataset.tab;
    });
    changed();
  }
  function removeSource() {
    $("source").value = $("source-file").value = "";
    $("sfile").textContent = zh
      ? translations.sfile
      : originals.get($("sfile"));
  }
  function example(k) {
    const [q, s] = examples[k];
    removeSource();
    $("withSource").open = !!s;
    $("q").value = q;
    $("source").value = s;
    mode("text");
  }
  function show(e, index, held = false) {
    const row = $("events");
    e.cells.forEach((g, j) => {
      const b = document.createElement("button");
      b.className = "glyph " + e.action + (held ? " held" : "");
      b.dataset.index = index;
      b.dataset.position = j;
      b.setAttribute(
        "aria-label",
        e.action + " · " + (index + 1) + " · " + (j + 1),
      );
      b.append(canvas(g));
      b.onclick = () => {
        if (!busy) focus(b);
      };
      row.append(b);
    });
  }
  function focus(b) {
    if (selection) selection.classList.remove("picked");
    $("focus").hidden = !b;
    selection = b;
    draftLabel();
    highlight(0, 0);
    if (!b) return;
    b.classList.add("picked");
    const k = +b.dataset.index,
      j = +b.dataset.position,
      ev = present.events[k],
      g = ev.cells[j];
    $("letter").replaceChildren(canvas(g));
    $("replace").value = "";
    const title =
      ev.action === "lift"
        ? tr("Copied", "选取")
        : ev.restored
          ? tr("Restored", "已恢复")
          : ev.action === "draw"
            ? tr("Drawn", "绘制")
            : tr("Edited", "已修改");
    $("selected").textContent =
      tr("Step ", "第 ") + (k + 1) + tr(" · ", " 步 · ") + title;
    let info = g.width + " × " + g.height + " px";
    if (ev.origin) {
      const { first, stop, section } = ev.origin;
      const shift = section === "question" ? 0 : active.question.length;
      highlight(shift + first, shift + stop);
      info +=
        " · " +
        (section === "question"
          ? tr("Question ", "问题 ")
          : tr("Source ", "原文 ")) +
        (first + 1) +
        (stop > first + 1 ? "–" + stop : "");
    }
    $("origin").textContent = info;
  }
  function describe() {
    const es = present?.events || [];
    const total = (kind) =>
      es
        .filter((e) => e.action === kind)
        .reduce((n, e) => n + e.cells.length, 0);
    $("draw").textContent = tr("Drawn ", "绘制 ") + total("draw");
    $("lift").textContent = tr("Copied ", "选取 ") + total("lift");
    $("stop").textContent =
      {
        eos: tr("Ended", "主动结束"),
        limit: tr("Step limit", "达到步数上限"),
        width: tr("Width limit", "达到宽度上限"),
      }[present?.stop] || "";
    const finds = es.filter((e) => e.action === "find").length;
    const fields = es.filter((e) => e.action === "break").length;
    const extra = [];
    if (finds) extra.push(tr("lookups ", "查找 ") + finds);
    if (fields) extra.push(tr("fields ", "分隔 ") + fields);
    if (present?.held) extra.push(tr("retained ", "保留 ") + present.held);
    $("progress").textContent = es.length
      ? [es.length + tr(" steps", " 步"), ...extra].join(" · ")
      : tr("No decisions yet", "尚未生成");
    const cost = present?.ms;
    $("duration").textContent = cost
      ? tr("Model ", "模型 ") + Math.round(cost.total) + " ms"
      : loadMs === null
        ? ""
        : tr("Load ", "载入 ") + Math.round(loadMs) + " ms";
    $("pending").hidden = !!present?.size;
    $("pending").textContent = busy
      ? tr("Reading the page…", "正在阅读…")
      : present
        ? tr("No visible marks", "没有输出字形")
        : tr("The model will write here.", "模型将在这里书写。");
    $("reveal").textContent = projection
      ? tr("Hide text", "隐藏文字")
      : tr("Show text", "显示文字");
    $("codes").hidden = !projection;
    $("words").classList.toggle("hint", !projection);
    if (projection) {
      $("words").textContent = projection.cells
        .map((c) => c.value ?? "◩")
        .join("");
      const unknown = projection.cells.filter(
        (c) => c.reason === "unknown",
      ).length;
      const ambiguous = projection.cells.filter(
        (c) => c.reason === "ambiguous",
      ).length;
      if (unknown || ambiguous)
        $("words").textContent +=
          "\n◩ " +
          tr("Unknown ", "未识别 ") +
          unknown +
          tr(" · Ambiguous ", " · 多义 ") +
          ambiguous;
      $("encoded").textContent = projection.cells
        .map((c) => c.ids?.join(" ") ?? "◩")
        .join("  |  ");
    } else {
      $("words").textContent = tr(
        "Select a picture to inspect its origin or change the continuation.",
        "点击输出字形可查看出处，或修改后续写。",
      );
      $("codes").open = false;
      $("encoded").textContent = "";
    }
  }
  async function load() {
    const stats = await pen.restore();
    loaded = true;
    loadMs = stats.ms;
    label();
    describe();
  }
  function interrupt() {
    epoch++;
    snapshot++;
    pen.cancel();
    busy = false;
    loaded = false;
    loadMs = null;
    resetOutput();
    tell(
      tr(
        "Stopped. The partial reply has been discarded.",
        "已停止，未完成的回答已清除。",
      ),
    );
    load().catch(promptError);
  }
  async function run(history = null) {
    if (busy) {
      interrupt();
      return;
    }
    const ticket = ++epoch;
    clearTimeout(delay);
    snapshot++;
    busy = true;
    tell("");
    resetOutput();
    try {
      await load();
      if (ticket !== epoch) return;
      const data = await input();
      if (ticket !== epoch) return;
      if (!data) throw Error(tr("Add a question first.", "请先输入问题。"));
      history ??= data.history || [];
      active = data;
      const { question, source } = data;
      drawInput(question, source);
      history.forEach((e, j) => show(e, j, true));
      const maximum = Math.min(+$("limit").value, 256 - history.length);
      if (maximum < 1) {
        present = {
          events: history.slice(),
          size: history.reduce((n, e) => n + e.cells.length, 0),
          held: history.length,
        };
        tell(
          tr(
            "Keep fewer than 256 steps to continue.",
            "请保留少于 256 步再续写。",
          ),
        );
        return;
      }
      present = {
        events: history.slice(),
        size: history.reduce((n, e) => n + e.cells.length, 0),
        held: history.length,
      };
      describe();
      const r = await pen.write(question, {
        source,
        history,
        maximum,
        onEvent: (e) => {
          if (ticket !== epoch) return;
          show(e, present.events.length);
          present.events.push(e);
          present.size += e.cells.length;
          describe();
          $("output").scrollTop = $("output").scrollHeight;
        },
      });
      if (ticket !== epoch) return;
      const extra = present.size - r.size;
      present = {
        ...r,
        events: history.concat(r.events),
        size: r.size + extra,
        held: history.length,
      };
    } catch (e) {
      if (ticket === epoch) {
        resetOutput();
        promptError(e);
      }
    } finally {
      if (ticket === epoch) {
        busy = false;
        label();
        describe();
      }
    }
  }
  function guard(f) {
    return (...args) =>
      Promise.resolve()
        .then(() => f(...args))
        .catch(promptError);
  }
  $("language").onclick = () => {
    zh = !zh;
    translate();
  };
  $("about").onclick = () => $("card").showModal();
  all("[data-tab]").forEach((el) => (el.onclick = () => mode(el.dataset.tab)));
  all("[data-sample]").forEach(
    (el) => (el.onclick = () => example(el.dataset.sample)),
  );
  for (const id of [
    "q",
    "source",
    "ids",
    "question-file",
    "source-file",
    "whole",
  ]) {
    $(id).oninput = changed;
  }
  $("draft-file").oninput = () => {
    draft = null;
    $("draft-controls").hidden = true;
    $("draft-name").textContent = zh
      ? translations.openDraft
      : originals.get($("draft-name"));
    changed();
  };
  $("through").oninput = changed;
  $("remove-source").onclick = () => {
    removeSource();
    changed();
  };
  $("encode").onclick = guard(async () => {
    const q = $("q").value;
    if (!q)
      throw Error(
        tr("Enter text in the Text tab first.", "请先在文字栏中输入内容。"),
      );
    const cells = await pen.prepare(q);
    const x = await pen.read({ events: [{ cells }] });
    if (!x.ids)
      throw Error(
        tr("Some glyphs have no exact reading.", "部分字形没有唯一编码。"),
      );
    $("ids").value = x.ids.join(", ");
    changed();
  });
  $("reset").onclick = () => {
    $("q").value = $("ids").value = $("question-file").value = "";
    draft = null;
    $("draft-file").value = "";
    $("draft-controls").hidden = true;
    $("draft-name").textContent = zh
      ? translations.openDraft
      : originals.get($("draft-name"));
    $("qfile").textContent = zh
      ? translations.upload
      : originals.get($("qfile"));
    $("whole").checked = false;
    $("withSource").open = false;
    removeSource();
    pen.clear().catch(promptError);
    mode("text");
    $("q").focus();
  };
  $("dismiss").onclick = () => focus(null);
  async function editedHistory() {
    if (!selection) return present.events.slice();
    const k = +selection.dataset.index,
      j = +selection.dataset.position;
    const changes = present.events.slice(0, k + 1);
    const value = $("replace").value;
    if (value) {
      if (Array.from(value).length !== 1)
        throw Error(tr("Replace one glyph at a time.", "每次请替换一个字。"));
      const tentative = present;
      const [glyph] = await pen.prepare(value);
      if (tentative !== present || busy) return null;
      const cells = changes[k].cells.slice();
      cells[j] = glyph;
      changes[k] = { action: "ink", cells };
    }
    return changes;
  }
  $("continue").onclick = guard(async () => {
    const changes = await editedHistory();
    if (changes) await run(changes);
  });
  $("save-draft").onclick = guard(async () => {
    const data = active;
    if (!data || !present || busy) return;
    const history = await editedHistory();
    if (!history || data !== active || busy) return;
    const output = await pen.saveDraft({
      question: data.question,
      source: data.source,
      history,
    });
    const url = URL.createObjectURL(output);
    const a = document.createElement("a");
    a.href = url;
    a.download = "EquiSymbol-draft.png";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  });
  $("run").onclick = () => run();
  $("save").onclick = guard(async () => {
    const url = URL.createObjectURL(
      await pen.save(present.events.flatMap((e) => e.cells)),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = "EquiSymbol.png";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  });
  $("reveal").onclick = guard(async () => {
    const before = present;
    const p = projection ? null : await pen.read(before);
    if (before === present) {
      projection = p;
      describe();
    }
  });
  document.addEventListener("keydown", (e) => {
    if (
      !busy &&
      (e.metaKey || e.ctrlKey) &&
      e.key === "Enter" &&
      !$("card").open
    ) {
      e.preventDefault();
      run();
    }
  });
  translate();
  const key = options.get("sample");
  example(Object.hasOwn(examples, key) ? key : "picture");
  if (options.get("run") === "1") run();
  else load().catch(promptError);
})();
