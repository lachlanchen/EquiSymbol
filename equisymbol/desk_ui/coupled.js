"use strict";
(() => {
  function label(node, en, cn) {
    node.dataset.en = en;
    node.dataset.z = cn;
    node.textContent = say(en, cn);
    return node;
  }
  function action(parent, id, en, cn, callback) {
    const b = label(button(parent, en, callback), en, cn);
    if (id) b.id = id;
    return b;
  }
  const inspect = action(
    by("send").parentElement,
    "evidence",
    "Read print",
    "看图找字",
    () => read(false),
  );
  by("send").before(inspect);
  const prices = action(
    document.querySelector(".inspect-controls"),
    "amounts",
    "Receipt",
    "小票金额",
    () => read(true),
  );
  const sample = action(
    document.querySelector(".samples"),
    "sample-station",
    "Station guide",
    "地铁出口",
    async () => {
      const response = await fetch("/station.jpg");
      if (!response.ok)
        throw Error(
          say("Install the station photograph first.", "请先安装车站照片。"),
        );
      const name = say("Central station", "中环站");
      const image = new File([await response.blob()], "central.jpg", {
        type: "image/jpeg",
      });
      await put("page", await fileItem(image), name);
      by("query").value = say(
        "Which exit letter is shown for Statue Square?",
        "前往皇后像廣場的出口是哪個英文字母？",
      );
      by("visual").checked = true;
      by("document").checked = false;
      refresh();
      const note = document.querySelector(".sample-credit");
      note.hidden = false;
      label(
        note,
        "Choose Read print to see the reply and a word from the directory. Photo by FAIWOODAS Shaumi, CC BY-SA 4.0.",
        "选择「看图找字」查看答案和原字图。照片由 FAIWOODAS Shaumi 提供，CC BY-SA 4.0。",
      );
      by("query").focus();
      by("desk").scrollIntoView({ block: "nearest" });
    },
  );
  label(
    document.querySelector(".inspections p"),
    "Use a tool for a separate reading of this source. Receipt reads five printed amounts without a question.",
    "这些工具会单独阅读本页。选择「小票金额」可直接读取五项金额。",
  );
  inspect.title = say(
    "Read the question as an image and look for one printed word.",
    "以图片形式阅读问题，寻找一个原文词语。",
  );
  function sync() {
    inspect.hidden = !page;
    inspect.disabled = by("send").disabled || !page;
    prices.disabled = !page || !online || busy;
    sample.disabled = !online || busy;
  }
  const obs = new MutationObserver(sync);
  for (const node of ["send", "seen", "fileBox"])
    obs.observe(by(node), {
      attributes: true,
      attributeFilter: ["disabled", "hidden"],
    });
  sync();
  function im(host, base, alt, cls) {
    const v = add("img", host, cls);
    v.src = enc(base);
    v.alt = alt;
    return v;
  }
  function tools(parent, item, name, crop = false) {
    const group = add("div", parent, "actions glyph-tools");
    action(group, null, "Save glyphs", "保存字形", () =>
      save(name, item.stream, "eqg"),
    ).className = "save-ink";
    action(group, null, "Save PNG", "保存图片", () =>
      save(name, item.png, "png"),
    ).className = "save-png";
    action(
      group,
      null,
      crop ? "Open crop" : "Use as question",
      crop ? "打开原字图" : "用作问题",
      () =>
        put(
          crop ? "page" : "question",
          { kind: crop ? "cut" : "glyphs", value: item.stream },
          crop
            ? say("Source crop", "原字图")
            : say("Answer glyphs", "回答字形"),
        ),
    ).className = "read-it";
    return group;
  }
  function show(row, item) {
    const { answer, word, region } = item;
    const top = add("div", row, "joint-reading");
    const left = add("section", top, "joint-output");
    const right = add("section", top, "joint-output");
    label(add("span", left, "small-label"), "Written answer", "书写结果");
    label(add("span", right, "small-label"), "Possible word", "原稿候选");
    const spoken = add("div", left, "joint-mark"),
      cut = add("div", right, "joint-mark");
    im(spoken, answer.png, say("Written glyphs", "输出字形"), "answer-preview");
    im(
      cut,
      word.png,
      say("Original word at the selected location", "原稿局部"),
      "word-preview",
    );
    right.dataset.digest = word.digest;
    tools(left, answer, "answer");
    tools(right, word, "word", true);
    if (!answer.complete)
      label(add("p", left, "warn"), "Answer incomplete", "回答不完整");
    const support = add("details", row, "photo-details");
    const summary = add("summary", support);
    label(summary, "Inspect both locations", "查看两处定位");
    const wrap = add("div", support, "support-frame");
    im(
      wrap,
      region.preview,
      say("Page and predicted area", "原稿及预测区域"),
      "support-image",
    );
    const bounds = add("span", wrap, "word-bounds");
    const [x, y, r, b] = word.box,
      [w, h] = region.size;
    const u = (a) => 100 * a + "%";
    Object.assign(bounds.style, {
      left: u(x / w),
      top: u(y / h),
      width: u((r - x) / w),
      height: u((b - y) / h),
    });
    label(
      add("p", support, "note"),
      region.area
        ? "The orange box marks a possible word. The brighter area is a separate prediction."
        : "The orange box marks a possible word. No wider region was found.",
      region.area
        ? "橙框标出候选字词，较亮区域是另一种定位结果。"
        : "橙框标出候选字词，未找到更大的证据区。",
    );
    const g = add("div", support, "actions");
    action(g, "", "Save mask", "保存区域掩膜", () =>
      save("mask", region.mask, "png"),
    ).className = "save-mask";
    action(g, "", "Save coordinates", "保存坐标", () =>
      save(
        "location",
        {
          source: item.source,
          size: region.size,
          word: word.box,
          region: region.box,
        },
        "json",
      ),
    );
    label(
      add("p", row, "note"),
      "Check the crop against the page. It may disagree with the reply.",
      "请核对原稿，候选字词可能与回答不一致。",
    );
    if (answer.text) {
      const details = add("details", row, "plain-response");
      label(add("summary", details), "Show text", "查看文本");
      add("p", details, "", answer.text);
    }
  }
  function form(row, report) {
    const fields = {
      subtotal: ["Subtotal", "小计"],
      tax: ["Tax", "税额"],
      total: ["Total", "总金额"],
      cash: ["Cash", "现金"],
      change: ["Change", "找零"],
    };
    const body = add("section", row, "price-output");
    for (const field of report.fields) {
      const line = add("div", body, "price-row");
      line.dataset.field = field.name;
      label(add("strong", line), ...fields[field.name]);
      const output = add("div", line, "price-result");
      if (field.status === "complete") {
        im(output, field.answer.png, say("Reply ink", "输出字形"), "price");
      } else {
        label(
          add("span", output, "no-price"),
          ...(field.status === "absent"
            ? ["Marked absent", "判为未列出"]
            : ["Incomplete", "未读完"]),
        );
      }
      const source = add("div", line, "price-source");
      if (field.witness)
        im(source, field.witness.png, say("Source region", "原图局部"), "crop");
      const expand = add("details", line);
      label(add("summary", expand), "View", "查看");
      if (field.answer) tools(expand, field.answer, field.name);
      if (field.witness)
        tools(expand, field.witness, field.name + "-source", true);
    }
    label(
      add("p", row, "note"),
      "The middle columns show the predicted amount and its source. Check every number. An empty decision can miss a printed amount.",
      "中间两列分别为读数和原图。请逐项核对，空项可能是漏读。",
    );
  }
  async function read(amounts) {
    const op = amounts ? "amounts" : "evidence";
    if (!page) return;
    const q = by("query").value.trim();
    if (!amounts && !q && !question) return;
    const row = add("article", by("feed"), "turn joint");
    const user = add(
      "div",
      row,
      "user",
      amounts ? say("Read the receipt", "读取小票") : q,
    );
    if (!amounts && question) {
      const pic = add("img", user);
      pic.src = by("askPic").src;
      pic.alt = say("Question", "问题");
      user.prepend(pic);
    }
    by("intro").hidden = true;
    document.querySelector(".settings details").open = false;
    const labelBox = add("div", row, "overline");
    add("i", labelBox);
    label(
      add("span", labelBox),
      ...(amounts
        ? ["Receipt · Five fields", "小票 · 五项读数"]
        : ["Print · One visual reading", "图文 · 一次视觉阅读"]),
    );
    const progress = add("p", row, "writing", say("Reading…", "阅读中…"));
    try {
      const args = amounts
        ? {}
        : question
          ? q
            ? { caption: q }
            : {}
          : { input: text(q) };
      const data = (await call(op, args))[op];
      progress.remove();
      if (amounts) form(row, data);
      else {
        show(row, data);
        by("query").value = "";
        question = false;
      }
      add("small", row, "kind", data.seconds.toFixed(2) + " s");
      by("follow").checked = false;
      row.scrollIntoView({ block: "nearest" });
    } catch (e) {
      progress.textContent = say("Reading interrupted", "阅读中断");
      throw e;
    }
  }
})();
