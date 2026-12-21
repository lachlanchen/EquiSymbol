"use strict";
(() => {
  const words = (node, en, cn) => {
    node.dataset.en = en;
    node.dataset.z = cn;
    node.textContent = say(en, cn);
    return node;
  };
  function picture(parent, data, alt, cls) {
    const im = add("img", parent, cls);
    im.src = enc(data);
    im.alt = alt;
    return im;
  }
  function action(group, id, en, cn, fn) {
    const x = words(button(group, en, fn), en, cn);
    x.id = id;
    return x;
  }
  words(document.querySelector(".product"), "Reading desk", "阅读台");
  words(
    document.querySelector("#intro p"),
    "Ask in words or pictures. The answer is a strip of glyphs you can save, edit and read again.",
    "文字和图片都可以提问。答案是一串字形，可以保存、编辑，再交给模型阅读。",
  );
  words(
    document.querySelector(".inspections p"),
    "These tools read the page separately. Quote a mark returns one small drawing embedded in a line of text.",
    "这些工具单独阅读当前页面。「摘录图形」用于返回句子里的一枚小图形。",
  );
  const extras = document.querySelector(".inspect-controls");
  words(extras.querySelector("span"), "Page tools", "原稿工具");
  const quote = action(extras, "quote", "Quote a mark", "摘录图形", () =>
    examine("quote"),
  );
  const history = action(
    by("send").parentElement,
    "drawings",
    "Find forms",
    "查字形演变",
    () => examine("drawings"),
  );
  by("send").before(history);
  const watch = new MutationObserver(sync);
  for (const id of ["send", "seen", "fileBox"])
    watch.observe(by(id), {
      attributes: true,
      attributeFilter: ["hidden", "disabled"],
    });
  function sync() {
    quote.disabled = by("send").disabled || !page;
    history.hidden = !!page;
    history.disabled = by("send").disabled || !!page;
    for (const el of document.querySelectorAll(".samples button"))
      el.disabled = busy || !online;
  }
  sync();
  const samples = add("div", by("intro"), "samples");
  const samplesHint = words(
    add("small", by("intro"), "samples-note"),
    "Try an input above. You choose when to run the model.",
    "可以先打开一个示例输入，再选择如何阅读。",
  );
  const credit = add("span", by("desk"), "sample-credit");
  credit.hidden = true;
  async function example(url, name, request, mode) {
    if (url) {
      const response = await fetch(url);
      if (!response.ok)
        throw Error(
          say("Install the example image first.", "请先安装示例原图。"),
        );
      const file = new File([await response.blob()], name + ".png", {
        type: "image/png",
      });
      await put("page", await fileItem(file), name);
    }
    by("query").value = request;
    by("visual").checked = mode !== "document";
    by("document").checked = mode === "document";
    refresh();
    if (mode === "document") by("view").value = "full2560";
    const hint =
      mode === "forms"
        ? say(
            "Choose Find forms to consult the illustrated edition.",
            "选择「查字形演变」查看书中的字形。",
          )
        : mode === "quote"
          ? say(
              "Choose Quote a mark to return a drawing from this passage. Public domain signs from Wikimedia Commons.",
              "选择「摘录图形」返回一枚原稿图形。字形来自维基共享资源的公有领域。",
            )
          : mode === "document"
            ? say(
                "Choose Ask to read this page of tables at high resolution.",
                "选择「提问」以高清模式阅读表格。",
              )
            : say(
                "Choose Ask or Show area. Photograph by Rachel Michetti, CC0.",
                "选择「提问」或「标出区域」。照片由 Rachel Michetti 以 CC0 发布。",
              );
    by("query").focus();
    credit.hidden = false;
    credit.textContent = hint;
    by("desk").scrollIntoView({ block: "nearest" });
  }
  const data = [
    [
      "forms",
      "Historical forms",
      "历代字形",
      null,
      "Show the historical forms of 水 from earliest to latest.",
      "请从早到晚展示水字的历代字形。",
    ],
    [
      "document",
      "Two tables",
      "两张表格",
      "/tables.png",
      "How many Chinese drawing requests did Convolution get right?",
      "在中文绘图请求上，Convolution 答对了多少个？",
    ],
    [
      "quote",
      "Parcel marks",
      "包裹图章",
      "/marks",
      "Which mark did the warehouse use on arrival?",
      "到货时仓库盖了哪个图章？",
    ],
    [
      "cup",
      "A photograph",
      "一张照片",
      "/cup.png",
      "What utensil is next to the cup?",
      "咖啡杯放在什么颜色的碟子上？",
    ],
  ];
  for (const [id, en, cn, url, q, c] of data)
    action(samples, "sample-" + id, en, cn, () =>
      example(
        id === "quote" ? url + say("-en.png", "-zh.png") : url,
        say(en, cn),
        say(q, c),
        id,
      ),
    );
  samples.setAttribute("aria-describedby", (samplesHint.id = "sample-hint"));
  for (const id of [
    "clear",
    "change",
    "remove",
    "send",
    "query",
    "upload",
    "open",
    "quote",
    "locate",
    "compare",
    "drawings",
  ])
    by(id).addEventListener(id === "query" ? "input" : "click", () => {
      credit.hidden = true;
    });
  by("query").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) credit.hidden = true;
  });

  // Extend the existing answer renderer and preserve all its download controls.
  const ordinary = showAnswer;
  showAnswer = function (turn, strip, status, info, event, result) {
    ordinary(turn, strip, status, info, event, result);
    const a = result.answer,
      m = a.memory;
    if (!m || !m.page) return;
    const box = turn.querySelector("details");
    const label = a.opened
      ? say("New page", "首次阅读")
      : a.reused === m.page
        ? say("Same page, independent question", "同一原稿，独立提问")
        : say("Follow-up", "延续上文");
    const line = add(
      "p",
      box,
      "cache-record",
      label +
        " · " +
        m.page +
        say(" page positions", " 个原稿位置") +
        " · " +
        (m.bytes / 1048576).toFixed(1) +
        " MiB " +
        say("in cached keys and values", "键值缓存"),
    );
    line.dataset.bytes = m.bytes;
    line.dataset.positions = m.page;
    if (m.viewed)
      line.append(
        say(
          ". Both readings share the page.",
          "。两种阅读方式共用一份原稿缓存。",
        ),
      );
    const witness = add("small", turn, "kind", label);
    status.after(witness);
    if (result.follow) {
      const opt = button(
        turn.querySelector(":scope > .actions"),
        say("Ask independently", "独立提问"),
        async () => {
          by("follow").checked = false;
          by("query").focus();
        },
      );
      opt.className = "independent";
    }
  };

  function link(cell, c) {
    if (!c.page?.startsWith("https://commons.wikimedia.org/wiki/File:")) return;
    const l = add(
      "a",
      cell,
      "credit",
      say("Original", "原图") + " · " + c.license,
    );
    l.href = c.page;
    l.rel = "noopener noreferrer";
    l.target = "_blank";
  }
  function tools(parent, data, id, name) {
    const actions = add("div", parent, "actions");
    const stream = data["answer.eqg"];
    const image = data["answer.png"];
    button(actions, say("Save glyphs", "保存字形流"), () =>
      save(id, stream, "eqg"),
    ).className = "save-letters";
    if (image)
      button(actions, say("Save PNG", "保存图像"), () =>
        save(id, image, "png"),
      );
    button(actions, say("Read as source", "作为新原稿"), () =>
      put("page", { kind: "plate", value: stream }, name),
    ).className = "place-letters";
    button(actions, say("Reuse as question", "作为新问题"), () =>
      put("question", { kind: "glyphs", value: stream }, name),
    ).className = "use-letters";
  }
  function marks(turn, data) {
    const r = data.record;
    const out = r.output;
    const note = add("div", turn, "picked");
    if (out.stop === "complete") {
      const frame = add("div", note, "stamp");
      picture(
        frame,
        data.images["answer.png"],
        say("Selected drawing", "返回的图形"),
        "mark-image",
      );
      const body = add("div", note);
      add("strong", body, "", say("A cut from the source", "原稿中的图形"));
      add(
        "p",
        body,
        "",
        say(
          "Check the selection against the page. A mark can be copied even if the name is unknown.",
          "请与原稿核对。即使字形没有编码，也可以原样摘录。",
        ),
      );
      note.dataset.sha = out.eqg;
      tools(turn, data.images, "mark", say("Quoted drawing", "摘录图形"));
    } else {
      add(
        "p",
        note,
        "",
        say(
          "No drawing was detected. Try a clearer line of type or use Ask to read the whole page.",
          "没有找到图形。请换用清晰的文字行，或选择「提问」进行整页阅读。",
        ),
      );
    }
    const more = add("details", turn);
    add(
      "summary",
      more,
      "",
      say("Inspect the temporary letters", "查看临时字母"),
    );
    add(
      "p",
      more,
      "meta",
      r.sites.length +
        say(
          " detected marks. Letters in red are temporary addresses. The answer comes from the unchanged page.",
          " 枚候选图形。红色字母是临时地址，答案取自未经标注的原稿。",
        ),
    );
    for (const pic of data.previews)
      picture(more, pic, say("Letter assignment", "临时标注"));
    if (out.box)
      add(
        "p",
        more,
        "meta",
        say("Selected box ", "选中区域 ") +
          out.box.join(", ") +
          (out.ties?.length > 1 ? say(" · Tie", " · 并列") : ""),
      );
    const logs = add("div", more, "actions");
    button(logs, say("Save scores", "保存评分"), () =>
      save("reading", r, "json"),
    );
    if (data.images["command.eqg"])
      button(logs, say("Save letter", "保存字母"), () =>
        save("letter", data.images["command.eqg"], "eqg"),
      );
  }
  function forms(turn, data) {
    const r = data.record,
      f = data.pictures;
    const match = r.status === "opened" && r.rows.length;
    if (match) {
      const title = add("div", turn, "subject");
      add("strong", title, "", r.title.name);
      add(
        "span",
        title,
        "",
        r.direction.reverse
          ? say("Later to earlier", "从晚到早")
          : say("Earlier to later", "从早到晚"),
      );
      const grid = add("ol", turn, "book-pictures");
      for (const row of r.rows) {
        const cell = add("li", grid);
        picture(cell, f[row.original], row.label);
        add("strong", cell, "", row.label);
        for (const c of row.credits) link(cell, c);
      }
      add(
        "p",
        turn,
        "note",
        say(
          "The model selected and ordered drawings from Wikimedia Commons. Check the character and order against the original.",
          "模型选择并排列了维基共享资源中的图形。请核对字头和顺序。",
        ),
      );
      tools(turn, f, "forms", say("Historical drawings", "历代字形"));
    } else {
      add(
        "p",
        turn,
        "clipped",
        r.title.name
          ? say("No sequence available for ", "该字头没有可展示的序列 ") +
              r.title.name
          : say(
              "I couldn’t read the heading. Try a clearer image or type one character.",
              "未能识别字头。请换一张清晰图片，或直接输入汉字。",
            ),
      );
    }
    const details = add("details", turn);
    add(
      "summary",
      details,
      "",
      say("Inspect the heading and entry", "核对字头与出处"),
    );
    add(
      "p",
      details,
      "meta",
      r.model.called_general
        ? say(
            "The optical reader consulted the language model.",
            "视觉阅读器调用了语言模型。",
          )
        : say(
            "The optical reader handled this request alone.",
            "本次由视觉阅读器独立完成。",
          ),
    );
    if (f["fixation.png"])
      picture(
        details,
        f["fixation.png"],
        say("Selected heading", "模型选择的字头"),
      );
    if (f["question.png"])
      picture(details, f["question.png"], say("Actual question", "输入的问题"));
    if (f["entry.png"])
      picture(details, f["entry.png"], say("Illustrated entry", "书中的字形"));
    const links = add("div", details, "actions");
    button(links, say("Save sources", "保存出处"), () =>
      save("sources", r, "json"),
    );
    if (f["entry.png"]) {
      button(links, say("Read the entry", "阅读条目"), () =>
        put(
          "page",
          { kind: "image", value: f["entry.png"] },
          say("Illustrated entry", "原书条目"),
        ),
      );
      button(links, say("Save entry", "保存图解"), () =>
        save("entry", f["entry.png"], "png"),
      );
    }
  }
  async function examine(op) {
    const q = by("query").value.trim();
    if (!q && !question) return;
    const row = add("article", by("feed"), "turn " + op);
    const ask = add("div", row, "user", q);
    if (question) {
      const im = document.createElement("img");
      im.src = by("askPic").src;
      im.alt = say("Pictured question", "问题图片");
      ask.prepend(im);
    }
    by("intro").hidden = true;
    document.querySelector(".settings details").open = false;
    const label = add("div", row, "overline");
    add("i", label);
    add(
      "span",
      label,
      "",
      op === "drawings"
        ? say("Historical forms", "查字形演变")
        : say("Quote a mark · Experimental", "摘录图形 · 实验"),
    );
    const status = add("p", row, "writing", say("Reading…", "阅读中…"));
    try {
      const args = question ? (q ? { caption: q } : {}) : { input: text(q) };
      if (op === "quote")
        args.sight = by("visual").checked && !by("document").checked;
      const reply = await call(op, args);
      const data = reply.illustration || reply.quote;
      status.remove();
      if (op === "drawings") forms(row, data);
      else marks(row, data);
      add("small", row, "kind", data.seconds.toFixed(2) + " s");
      by("query").value = "";
      by("follow").checked = false;
      question = false;
      row.scrollIntoView({ block: "nearest" });
    } catch (e) {
      status.textContent = say("Reading interrupted", "阅读中断");
      throw e;
    }
  }
})();
