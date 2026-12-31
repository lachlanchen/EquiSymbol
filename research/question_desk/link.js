"use strict";
(() => {
  const $ = (id) => document.getElementById(id),
    all = (s) => document.querySelectorAll(s);
  const data = JSON.parse($("packets").textContent);
  const params = new URLSearchParams(location.search);
  let lang = (params.get("lang") || navigator.language).startsWith("zh")
    ? "zh"
    : "en";
  let story = ["lunar", "forms"].includes(params.get("case"))
    ? params.get("case")
    : "solar";
  let mode = params.get("mode") === "type" ? "type" : "print";
  const words = {
    en: {
      lab: "The visual reader",
      recorded: "Saved runs · No live inference",
      title: "An answer becomes a question",
      description:
        "The reader returns a strip of marks. Follow those marks into a new question on another page. Inspect the pixels or download the strips to reuse them.",
      drawings: "Two forms of 樊",
      howForms:
        "The reader returned these drawings without a character label for either. A person reversed the pair and placed it inside a new question.",
      solar: "Solar eclipse",
      lunar: "Lunar eclipse",
      forms: "Drawings",
      print: "Image input",
      typed: "Typed input",
      inspect: "Compare one glyph",
      live: "Run the reader locally",
      details: "Sources and scope",
      manual: "Local reader guide",
      how: "On the workstation, run ilm-link to open the reader. Type a passage or add a picture, ask a question, then choose Insert into question. Put words on either side, set the new question and replace the page.",
      command:
        "For a terminal replay, download all three input PNGs to one folder. In that folder run the following command.",
      save: "Save an EQG file to reopen the same marks in the reader. A PNG is a view of the strip. An EQG also preserves the individual cells.",
      marks: "Open a saved EQG",
      records: "Recordings and checks",
      moon: "JPL · Moon",
      planet: "JPL · Earth",
      close: "Close",
      full: "Original size",
      fit: "Fit view",
      zoom: "Enlarge",
      about:
        "Four short examples in English and Chinese, each read twice. The image inputs are locally typeset passages and questions. The typed versions use the same words. The pages were written for this demonstration and kept out of training. These scores describe the examples only. A separate two-drawing check tests visual transfer.",
      group: "Example",
      channel: "Input method",
      prev: "Previous glyph",
      next: "Next glyph",
      lang: "中文",
      front: "First page",
      prompt: "Question",
      first: "First answer",
      back: "Second page",
      question: "Question with the strip",
      last: "Final answer",
      left: "Find the body",
      right: "Read its radius",
      provenance: "A saved pair",
      release: "Compose a question",
      preview:
        "The order here is seal script followed by bronze script. Both cells are stored as drawings.",
      notRead:
        "The new strip asks for a comparison of the forms. This tests preservation of the marks. It has no scored second reply.",
      no: "The reader declined.",
      skip: "No first strip to insert. The second page was skipped.",
      yes: "Correct",
      bad: "Miss",
      target: "Reference",
      note: "No score for this example. The two drawings survive the insertion. Preserving them says nothing about whether the reader understands their history.",
      wait: "Comparing…",
      error: "Could not verify the displayed pixels",
      same: "matching cells",
      equal:
        "Every marked rectangle in the new question has the same pixels as its counterpart in the first answer. A wrong answer travels just as faithfully as a right one.",
      total: "Both answers correct",
      of: "of 8 readings",
      per: "four questions, each typed and pictured",
      from: "Reply",
      to: "Question",
      check: "Saved run SHA-256",
      view: "Select any image to enlarge it.",
      noreply: "No reply",
      download: "Download",
      blank: "Unlabelled mark",
    },
    zh: {
      lab: "视觉阅读",
      recorded: "已保存的真实运行记录 · 本页离线回放",
      title: "把答案放进下一个问题",
      description:
        "模型用一串字形作答。换一页资料，直接把这串字形接进新问题。可以逐字核对像素，也可以下载原始字形流。",
      drawings: "「樊」的两种写法",
      howForms:
        "模型返回两种字形，两个图形都没有字符标签。读者手动颠倒了顺序，再把它们放进新问题。",
      solar: "日食",
      lunar: "月食",
      forms: "古文字",
      print: "图片输入",
      typed: "打字输入",
      inspect: "逐字核对",
      live: "在本机上运行模型",
      details: "来源与范围",
      manual: "本机阅读器指南",
      how: "在工作站上运行 ilm-link。输入一段文字或打开图片，提问后选“插入新问题”。在字形前后加字，点“设为问题”，换上下一页资料。",
      command:
        "在终端复现时，将三张输入图片下载到同一目录，在该目录运行以下命令。",
      save: "下载 EQG 文件就能在阅读器中重新打开原来的字形。PNG 显示整串字形，EQG 还保留每个字的边界。",
      marks: "打开保存的 EQG 文件",
      records: "原始记录和验证",
      planet: "JPL · 地球",
      moon: "JPL · 月球",
      close: "关闭",
      full: "原始尺寸",
      fit: "适合窗口",
      zoom: "放大",
      about:
        "这里有四个中英文示例，每题读两次。图片是本地排版的短文和问题，文字输入用词相同。这些材料专为演示编写，未用于训练。分数只说明示例中的表现。两幅古文字图另测字形传递。",
      group: "示例",
      channel: "输入方式",
      prev: "上一个字形",
      next: "下一个字形",
      lang: "English",
      front: "第一页",
      prompt: "问题",
      first: "第一次回答",
      back: "第二页",
      question: "接入字形后的问题",
      last: "最终回答",
      left: "找出天体",
      right: "读取半径",
      provenance: "保存的两个字形",
      release: "组成新问题",
      preview: "这里的顺序是先篆文，后金文。两个字形都以图像保存。",
      notRead:
        "新问题要求比较两种写法。这里验证图形能否原样传递，未评测模型能否回答这个问题。",
      no: "阅读器没有作答。",
      skip: "没有可以插入的字形，第二页未读。",
      yes: "答对",
      bad: "未答对",
      target: "参考",
      note: "此例不计分。两幅图形在插入后完整保留，无法据此推断模型是否理解它们的历史。",
      wait: "正在核对…",
      error: "无法验证显示的像素",
      same: "个字形像素一致",
      equal:
        "新问题中标出的字形与第一个回答逐个像素相同。答错时，错误也会原样传递。",
      total: "两问都答对",
      of: "次，共 8 次",
      per: "四道题，每题分别用文字和图片输入",
      from: "回答",
      to: "问题",
      check: "原始记录 SHA-256",
      view: "点击图片放大。",
      noreply: "没有回答",
      download: "下载",
      blank: "未标注的图形",
    },
  };
  const t = (k) => words[lang][k];
  const node = (tag, cls, text) => {
    const a = document.createElement(tag);
    if (cls) a.className = cls;
    if (text !== undefined) a.textContent = text;
    return a;
  };
  const set = (id, text) => {
    $(id).textContent = text;
  };
  const png = (p) => "data:image/png;base64," + p.png;
  const svg = "http://www.w3.org/2000/svg";
  let serial = 0,
    select = null,
    index = 0;
  function openPhoto(p, label) {
    $("big").src = png(p);
    $("big").alt = label;
    $("big").className = "";
    set("resize", t("full"));
    set("big-title", label);
    $("zoom").showModal();
  }
  function picture(p, label, extra) {
    const b = node("button", "picture " + extra);
    b.setAttribute("aria-label", t("zoom") + " · " + label);
    b.title = t("zoom");
    const im = node("img");
    im.src = png(p);
    im.alt = p.words || p.reading || label;
    im.width = p.w;
    im.height = p.h;
    b.append(im);
    b.onclick = () => openPhoto(p, label);
    return b;
  }
  function save(p, ext, name) {
    const link = node("a", "", t("download") + " " + ext.toUpperCase() + " ↓");
    link.href =
      ext === "png"
        ? png(p)
        : "data:application/octet-stream;base64," + p.packet;
    link.download = name + "." + ext;
    return link;
  }
  function overlays(btn, p, offset, n) {
    const layer = document.createElementNS(svg, "svg");
    layer.setAttribute("viewBox", "0 0 " + p.w + " " + p.h);
    layer.setAttribute("aria-hidden", "true");
    const marks = p.boxes.slice(offset, n + offset).map(([x, y, r, b]) => {
      const a = document.createElementNS(svg, "rect");
      for (const [k, v] of Object.entries({
        x,
        y,
        width: r - x,
        height: b - y,
      }))
        a.setAttribute(k, v);
      layer.append(a);
      return a;
    });
    btn.append(layer);
    return marks;
  }
  function sample(im, box) {
    const [x, y, r, b] = box,
      c = node("canvas");
    c.width = r - x;
    c.height = b - y;
    const ctx = c.getContext("2d");
    ctx.drawImage(im, x, y, c.width, c.height, 0, 0, c.width, c.height);
    return c;
  }
  function same(a, b) {
    if (a.width !== b.width || a.height !== b.height) return false;
    const bytes = (c) =>
      c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
    const other = bytes(b);
    return bytes(a).every((v, i) => other[i] === v);
  }
  async function inspect(r, buttons, tag) {
    const [a, b] = [buttons.first, buttons.question];
    const [left, right] = [a.querySelector("img"), b.querySelector("img")];
    const n = r.first.boxes.length;
    const p = overlays(a, r.first, 0, n),
      q = overlays(b, r.question, r.start, n);
    await Promise.all([left.decode(), right.decode()]);
    if (tag !== serial) return;
    const pairs = p.map((v, i) => [
      sample(left, r.first.boxes[i]),
      sample(right, r.question.boxes[r.start + i]),
    ]);
    if (!n || q.length !== n || !pairs.every((g) => same(...g)))
      throw Error("Cell mismatch");
    const choices = p.map((_, i) => {
      const b = node("button", null, i + 1);
      b.onclick = () => select(i);
      $("selection").append(b);
      return b;
    });
    select = (j) => {
      index = (j + n) % n;
      choices.forEach((el, i) => {
        const on = i === index;
        el.setAttribute("aria-pressed", on);
        p[i].dataset.active = q[i].dataset.active = on ? "yes" : "no";
      });
      for (const [i, id] of ["a", "b"].entries()) {
        const src = pairs[index][i],
          dest = $(id);
        dest.width = src.width;
        dest.height = src.height;
        dest.getContext("2d").drawImage(src, 0, 0);
      }
      set("acap", t("from") + " · " + (index + 1));
      set("bcap", t("to") + " · " + (r.start + index + 1));
    };
    select(0);
    set("identical", n + " / " + n + " " + t("same"));
    set("explain", t(story === "forms" ? "note" : "equal"));
    $("loupe").dataset.checked = String(n);
  }

  function cmd(r, key) {
    const quote = (s) => "'" + s.replaceAll("'", "'\\''") + "'";
    const parts = ["ilm-link ask"];
    for (const [k, label] of [
      ["page", "front"],
      ["question", "prompt"],
      ["then", "back"],
    ]) {
      const p = r[label];
      parts.push(
        "--" +
          k +
          (p.png
            ? "-file " + key + "-" + label + ".png"
            : " " + quote(p.words)),
      );
    }
    parts.push(
      "--before " + quote(r.before),
      "--after " + quote(r.after),
      "--out " + key,
    );
    return parts.join(" \\\n  ");
  }
  function show() {
    const forms = story === "forms",
      tag = ++serial;
    const k = forms ? "forms" : [lang, mode, story].join("-");
    const r = data.cases[k];
    document.documentElement.lang = lang;
    all("[data-t]").forEach((el) => (el.textContent = t(el.dataset.t)));
    for (const [id, key] of [
      ["story", "group"],
      ["mode", "channel"],
      ["prev", "prev"],
      ["next", "next"],
      ["close", "close"],
    ]) {
      $(id).setAttribute("aria-label", t(key));
    }
    set("lang", t("lang"));
    set("title", t(forms ? "drawings" : "title"));
    document.title = $("title").textContent + " · EquiSymbol";
    set("description", t(forms ? "howForms" : "description"));
    $("mode").hidden = forms;
    document.querySelector(".transit").toggleAttribute("hidden", forms);
    all("[data-story]").forEach((b) =>
      b.setAttribute("aria-pressed", b.dataset.story === story),
    );
    all("[data-mode]").forEach((b) =>
      b.setAttribute("aria-pressed", b.dataset.mode === mode),
    );
    const joint = Object.values(data.cases).filter(
      (z) => z.scores?.both,
    ).length;
    set(
      "total",
      forms
        ? t("view")
        : [t("total") + " " + joint + " " + t("of"), t("per"), t("view")].join(
            " · ",
          ),
    );
    set("explain", "");
    set("about", t("about"));
    set("id", t("check") + " · " + data.pin);
    const pre = $("command").parentNode;
    pre.hidden = forms;
    set("command", forms ? "" : cmd(r, k));
    if (!pre.previousElementSibling.id) {
      const help = node("p");
      help.id = "cmdhelp";
      pre.before(help);
    }
    set("cmdhelp", !forms && mode === "print" ? t("command") : "");
    const col = $("stages");
    col.replaceChildren();
    function stage(n, title) {
      const v = node("section", "stage"),
        h = node("div", "stage-top");
      h.append(node("span", "number", "0" + n), node("h2", null, t(title)));
      v.append(h);
      col.append(v);
      return v;
    }
    const btn = {};
    function display(parent, field) {
      const p = r[field],
        name = k + "-" + field;
      parent.append(node("h3", null, t(field)));
      if (!p.png) {
        parent.append(node("p", "words", p.words));
        return;
      }
      const fig = picture(p, t(field), p.packet ? "packet" : "photo");
      const box = node("div", "controls");
      btn[field] = fig;
      if (p.packet) box.append(save(p, "eqg", name));
      box.append(save(p, "png", name));
      if (p.words) {
        const d = node("details");
        d.append(
          node("summary", "", lang === "zh" ? "原文" : "Text"),
          node("p", "words", p.words),
        );
        box.append(d);
      }
      parent.append(fig, box);
    }
    function result(side, field) {
      const block = node("div", "result");
      if (r[field]) display(block, field);
      else
        block.append(
          node("h3", null, t(field)),
          node("p", "subtitle", t("no")),
        );
      if (!forms) {
        const f = field === "first",
          yes = r.scores[f ? "first" : "second"],
          check = node("div", "outcome");
        const target = f
          ? r.entity
          : r.radius + (lang === "zh" ? " 千米" : " km");
        check.append(
          node(
            "span",
            "verdict" + (yes ? "" : " error"),
            (yes ? "✓ " : "× ") + t(yes ? "yes" : "bad"),
          ),
          node("span", null, t("target") + " · " + target),
        );
        block.append(check);
      }
      side.append(block);
    }
    const one = stage(1, forms ? "provenance" : "left");
    if (forms) one.append(node("p", "outcome", t("preview")));
    else {
      display(one, "front");
      display(one, "prompt");
    }
    result(one, "first");
    const two = stage(2, forms ? "release" : "right");
    if (!forms) display(two, "back");
    if (r.first) display(two, "question");
    if (forms) two.append(node("p", "outcome", t("notRead")));
    else if (r.first) result(two, "last");
    else two.append(node("p", "outcome", t("skip")));
    select = null;
    $("loupe").hidden = !r.first;
    $("loupe").dataset.checked = "";
    $("selection").replaceChildren();
    $("identical").className = "";
    set("identical", t("wait"));
    if (r.first)
      inspect(r, btn, tag).catch((e) => {
        if (serial !== tag) return;
        set("identical", t("error"));
        $("identical").className = "failed";
        console.error(e);
      });
    $("stages").dataset.key = k;
  }
  $("prev").onclick = () => select?.(index - 1);
  $("next").onclick = () => select?.(index + 1);
  $("resize").onclick = () =>
    set("resize", t($("big").classList.toggle("full") ? "fit" : "full"));
  $("close").onclick = () => $("zoom").close();
  all("[data-story]").forEach(
    (b) =>
      (b.onclick = () => {
        story = b.dataset.story;
        show();
      }),
  );
  all("[data-mode]").forEach(
    (b) =>
      (b.onclick = () => {
        mode = b.dataset.mode;
        show();
      }),
  );
  $("lang").onclick = () => {
    lang = lang === "en" ? "zh" : "en";
    show();
  };
  show();
})();
