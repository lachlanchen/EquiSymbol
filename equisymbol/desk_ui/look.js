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
  const findWord = action(
    document.querySelector(".inspect-controls"),
    "find-word",
    "Find word",
    "找同形字",
    () => read(false, true),
  );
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
        "Choose Read print to see the answer and two crops. Photo by FAIWOODAS Shaumi, CC BY-SA 4.0.",
        "选择「看图找字」查看答案和两次定位。照片由 FAIWOODAS Shaumi 提供，CC BY-SA 4.0。",
      );
      by("query").focus();
      by("desk").scrollIntoView({ block: "nearest" });
    },
  );
  label(
    document.querySelector(".inspections p"),
    "To locate a word, enter it in the question box and choose Find word. Receipt reads five amounts.",
    "在提问栏输入字词，再选择「找同形字」。选择「小票金额」可直接读取五项金额。",
  );
  inspect.title = say(
    "Read the question as an image and look for one printed word.",
    "以图片形式阅读问题，寻找一个原文词语。",
  );
  function sync() {
    inspect.hidden = !page;
    inspect.disabled = by("send").disabled || !page;
    findWord.disabled = by("send").disabled || !page;
    prices.disabled = !page || !online || busy;
    sample.disabled = !online || busy;
  }
  const count = by("pageCount");
  new MutationObserver(() => {
    if (count.textContent === "1 regions") count.textContent = "1 region";
    if (count.textContent === "1 glyphs") count.textContent = "1 glyph";
  }).observe(count, { childList: true });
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
  function card(top, name, item, en, cn, alt, crop = true) {
    const col = add("section", top, "joint-output " + name);
    label(add("span", col, "small-label"), en, cn);
    const out = add("div", col, "joint-mark");
    im(out, item.png, alt, crop ? "word-preview" : "answer-preview");
    if (item.digest) col.dataset.digest = item.digest;
    tools(col, item, name, crop);
    return col;
  }
  function mark(wrap, box, size, cls) {
    const bounds = add("span", wrap, "word-bounds " + cls);
    const [x, y, r, b] = box,
      [w, h] = size;
    const u = (a) => 100 * a + "%";
    Object.assign(bounds.style, {
      left: u(x / w),
      top: u(y / h),
      width: u((r - x) / w),
      height: u((b - y) / h),
    });
  }
  function show(row, item, find = false) {
    const { answer, word, region, returned, optics } = item;
    const top = add(
      "div",
      row,
      find ? "joint-reading found" : "joint-reading compare",
    );
    if (!find) {
      const left = card(
        top,
        "answer",
        answer,
        "Written answer",
        "书写结果",
        say("Written glyphs", "输出字形"),
        false,
      );
      if (!answer.complete)
        label(add("p", left, "warn"), "Answer incomplete", "回答不完整");
      card(
        top,
        "word",
        word,
        "First look",
        "初次定位",
        say("First word chosen in the photo", "原图中初选的字词"),
      );
    }
    card(
      top,
      "returned",
      returned,
      find ? "Visual match" : "Second look",
      find ? "视觉匹配" : "回看原图",
      say("Original image at the nearest match", "视觉匹配所得的原图"),
    );
    const size = find ? item.size : region.size;
    const help = add("p", row, "note");
    if (find)
      label(
        help,
        "Always returns a match, even when the word is missing. Check the original.",
        "即使没有这个字词也会返回候选，请查看原图确认。",
      );
    else if (optics.used_query)
      label(
        help,
        "The second look compares the written glyphs with the photo. Either crop can be wrong.",
        "模型用回答的字形回看原图，两次所选的字词都有可能出错。",
      );
    else
      label(
        help,
        "No visible answer to match. The second crop uses location cues alone.",
        "没有可比对的输出字形。第二次只根据位置信息选取。",
      );
    const support = add("details", row, "photo-details");
    const summary = add("summary", support);
    label(
      summary,
      find ? "Locate on page" : "Compare on the original",
      find ? "查看原图位置" : "在原图中对照",
    );
    const wrap = add("div", support, "support-frame");
    im(
      wrap,
      find ? item.preview : region.preview,
      say("Original page and proposed location", "原稿和候选位置"),
      "support-image",
    );
    if (!find) mark(wrap, word.box, size, "first");
    mark(wrap, returned.box, size, "second");
    const key = add("div", support, "map-key");
    if (!find) label(add("span", key, "old-key"), "First look", "初次定位");
    label(
      add("span", key, "new-key"),
      find ? "Visual match" : "Second look",
      find ? "视觉匹配" : "回看原图",
    );
    if (!find && region.area)
      label(
        add("span", key, "wide-key"),
        "Bright area · wider estimate",
        "亮区 · 大范围预测",
      );
    const g = add("div", support, "actions");
    if (!find)
      action(g, "", "Save mask", "保存区域掩膜", () =>
        save("mask", region.mask, "png"),
      ).className = "save-mask";
    action(g, "", "Save coordinates", "保存坐标", () =>
      save(
        "location",
        {
          source: item.source,
          size,
          word: word?.box,
          returned: returned.box,
          region: region?.box,
          search: optics.search,
          used_query: optics.used_query,
        },
        "json",
      ),
    ).className = "save-location";
    if (answer?.text) {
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
  async function read(amounts, find = false) {
    const op = amounts ? "amounts" : find ? "find" : "evidence";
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
        : find
          ? ["Find word · Visual match", "查找 · 字形匹配"]
          : ["Print · Two looks", "看图 · 两次定位"]),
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
        show(row, data, find);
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
