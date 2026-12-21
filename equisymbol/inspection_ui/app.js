// Additional controls for the same Sightline source and editable question.
// Each operation sends only the current material, with no conversation prefix.
(() => {
  const bar = add("div", by("desk"), "inspections");
  by("askbox").after(bar);
  const controls = add("div", bar, "inspect-controls");
  function local(el, en, cn) {
    el.dataset.en = en;
    el.dataset.z = cn;
    el.textContent = say(en, cn);
    return el;
  }
  local(add("span", controls), "Photo tools", "图片工具");
  for (const [name, en, cn] of [
    ["locate", "Show area", "标出区域"],
    ["compare", "Compare answers", "对照回答"],
  ]) {
    const el = local(
      button(controls, en, () => examine(name)),
      en,
      cn,
    );
    el.id = name;
  }
  local(
    add("p", bar),
    "Use the current source and question in a separate short reading.",
    "单独阅读当前原稿和问题，给出简答。",
  );
  function available() {
    bar.hidden = !page;
    const locked =
      busy || !online || !page || (!question && !by("query").value.trim());
    by("locate").disabled = by("compare").disabled = locked;
  }
  const monitor = new MutationObserver(available);
  for (const id of ["seen", "send", "fileBox"])
    monitor.observe(by(id), {
      attributes: true,
      attributeFilter: ["hidden", "disabled"],
    });
  available();
  function pic(parent, src, alt, cls) {
    const im = add("img", parent, cls);
    im.src = enc(src);
    im.alt = alt;
    return im;
  }
  function saveReply(parent, a) {
    const tag = "answer-" + a.hash.slice(0, 10);
    button(parent, say("Save glyphs", "保存字形流"), () =>
      save(tag, a.stream, "eqg"),
    );
    button(parent, say("Save PNG", "保存图片"), () => save(tag, a.png, "png"));
    if (a.text || a.steps > 1)
      button(parent, say("Read as source", "作为新原稿"), () =>
        put(
          "page",
          { kind: "glyphs", value: a.stream },
          say("Earlier answer", "上个答案"),
        ),
      );
  }
  function display(parent, a) {
    const strip = add("div", parent, "answer paper-answer");
    const img = pic(strip, a.png, a.text || say("Glyph answer", "答案字形"));
    img.dataset.hash = a.hash;
    img.dataset.raw = a.raw;
    if (!a.complete) {
      add(
        "span",
        strip,
        "partial",
        a.stop === "cap"
          ? say("At the limit", "已到上限")
          : say("Undecoded", "未能解码"),
      );
    }
    if (a.text) add("span", strip, "ink-readback", a.text);
  }
  function locate(turn, record) {
    display(turn, record.answer);
    const has = record.area > 0;
    const share = (100 * record.area) / (record.size[0] * record.size[1]);
    const title = add("div", turn, "where-head");
    add(
      "strong",
      title,
      "",
      !has
        ? say("No area proposed", "没有选中区域")
        : say("Suggested area", "预测区域"),
    );
    add(
      "span",
      title,
      "",
      share.toFixed(1) + "%" + say(" of the image", " 的原图"),
    );
    // Keep this turn's source in the thread even if it changes later.
    const preview = pic(
      turn,
      record.preview,
      say("Predicted region on the photograph", "原图上的预测范围"),
      "evidence-preview",
    );
    preview.dataset.mask = record.digest;
    add(
      "p",
      turn,
      "caution",
      say(
        "Ink predicted the area before writing. Check both against the original.",
        "Ink 在写答案前选出了区域。请对照原图核对两项结果。",
      ),
    );
    const actions = add("div", turn, "actions");
    if (has) {
      const whole = record.tiles.length === 1;
      const destination = whole ? actions : add("details", turn, "slices");
      if (!whole)
        add(
          "summary",
          destination,
          "",
          say("Read individual strips", "查看各条切片") +
            " · " +
            record.tiles.length,
        );
      for (const [i, tile] of record.tiles.entries()) {
        const row = whole ? destination : add("div", destination, "actions");
        if (!whole) add("span", row, "", tile.bounds.join(" · "));
        const label = whole
          ? say("Read this area", "将选区作为原稿")
          : say("Read strip ", "看切片 ") + (i + 1);
        const reuse = button(row, label, async () => {
          await put(
            "page",
            { kind: "cut", value: tile.packet },
            say("Selected area", "选中区域"),
          );
          by("query").value = "";
          if (question) {
            await call("clear", { field: "question" });
            question = false;
          }
          by("query").focus();
        });
        reuse.className = "area-as-source";
        reuse.dataset.hash = tile.id;
        button(row, say("Area glyphs", "区域字形"), () =>
          save("area-" + tile.id.slice(0, 12), tile.packet, "eqg"),
        );
      }
    }
    button(actions, say("Save mask", "保存掩码"), () =>
      save("mask-" + record.digest.slice(0, 12), record.mask, "png"),
    );
    saveReply(actions, record.answer);
    if (record.unstable)
      add(
        "p",
        turn,
        "meta",
        say("Sites near the threshold", "临界位置数") + " · " + record.unstable,
      );
  }
  function compare(turn, record) {
    const winner = record.rows.find((r) => r.id === record.selected);
    const second = record.rows.some((r) => r.view === "typed");
    const label =
      record.status === "crossed"
        ? say("Same reply in both views", "两个通道的多数答案相同")
        : record.status === "review"
          ? say("Review the readings", "请核对各次回答")
          : say("One view only", "仅图像通道");
    const cap = add("strong", turn, "comparison", label);
    cap.dataset.status = record.status;
    if (winner) {
      display(turn, winner.answer);
      saveReply(add("div", turn, "actions"), winner.answer);
    }
    add(
      "p",
      turn,
      "caution",
      second
        ? say(
            "Each view needs two identical, finished replies. The same model can repeat a mistake.",
            "每种呈现方式至少需要两条相同且完整的答案。同一模型可能重复犯错。",
          )
        : say(
            "An exact spelling was unavailable. Only the pictured question was used.",
            "无法获得精确拼写。只读取了问题图片。",
          ),
    );
    const grid = add("div", turn, "votes" + (second ? " two" : ""));
    add("span", grid, "method", say("Weights", "权重"));
    add("span", grid, "method", say("Image", "图像"));
    if (second) add("span", grid, "method", say("Text", "文字"));
    for (const name of new Set(record.rows.map((row) => row.name))) {
      add("strong", grid, "", name.charAt(0).toUpperCase() + name.slice(1));
      for (const row of record.rows.filter((r) => r.name === name)) {
        const a = row.answer;
        const b = add("button", grid, row.witness ? "match" : "");
        b.dataset.id = row.id;
        const desc = (a.text || say("Undecoded", "未能解码")) + " · " + a.stop;
        b.title = desc + " · " + say("Download glyphs", "下载字形");
        b.setAttribute("aria-label", b.title);
        const im = pic(b, a.png, desc);
        im.dataset.hash = a.hash;
        if (!a.complete || !a.text?.trim())
          add(
            "small",
            b,
            "partial",
            !a.text?.trim() ? say("No reading", "无读数") : a.stop,
          );
        b.onclick = () =>
          save(row.id + "-" + a.hash.slice(0, 10), a.stream, "eqg");
      }
    }
    add(
      "p",
      turn,
      "meta",
      say(
        "Green cells agree with the selected answer. Select any cell to save its glyphs.",
        "绿色表示与所选答案一致。点击任一单元格可保存字形。",
      ),
    );
  }
  async function examine(action) {
    if (!page || (!question && !by("query").value.trim())) return;
    const q = question ? by("query").value.trim() : by("query").value;
    const turn = add("article", by("feed"), "turn inquiry");
    turn.dataset.operation = action;
    const user = add("div", turn, "user", q);
    if (question) {
      const im = add("img", user);
      user.prepend(im);
      im.src = by("askPic").src;
      im.alt = say("Question", "问题");
    }
    by("intro").hidden = true;
    const head = add("div", turn, "overline");
    add("i", head);
    add(
      "span",
      head,
      "",
      action === "locate"
        ? say("Ink · Area", "Ink · 选区")
        : say("Sightline · Comparison", "Sightline · 对照"),
    );
    const status = add(
      "div",
      turn,
      "writing",
      say("Reading the page…", "正在阅读…"),
    );
    turn.scrollIntoView({ block: "nearest" });
    const source = page.preview;
    try {
      let questionPreview;
      const r = await call(
        action,
        {
          input: question ? undefined : text(q),
          caption: question && q ? q : undefined,
        },
        (e) => {
          if (e.event === "reading") questionPreview = e.question.preview;
          if (e.event === "stroke")
            status.textContent = say("Writing… ", "书写中… ") + (e.index + 1);
        },
      );
      status.remove();
      if (action === "locate") locate(turn, r.record);
      else compare(turn, r.record);
      const trace = add("details", turn);
      add(
        "summary",
        trace,
        "",
        say("Originals", "当时的原稿与问题") +
          " · " +
          r.record.budget +
          say(" sites max", " 个位置上限") +
          " · " +
          r.seconds.toFixed(2) +
          " s",
      );
      pic(trace, source, say("Original source", "原始图片"));
      if (questionPreview)
        pic(trace, questionPreview, say("Question as supplied", "输入的问题"));
      add(
        "p",
        trace,
        "meta",
        say(
          "Short replies requested when exact text is available. Photo tools use the current question alone.",
          "可以精确解码时会附加简答要求。图片工具只使用当前问题。",
        ),
      );
      turn.scrollIntoView({ block: "nearest" });
    } catch (e) {
      status.textContent = say("Inspection interrupted", "本次阅读中断");
      throw e;
    }
  }
})();
