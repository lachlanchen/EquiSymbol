"use strict";
(() => {
  const policy = document.currentScript.dataset.policy === "yes";
  const methods = {
    first: ["Quick look", "初读"],
    detail: ["Full detail", "细读全图"],
    adaptive: ["Read again if useful", "自选复读"],
    printed: ["Four options", "四选一"],
    conventional: ["Rotate rows", "轮换选项"],
    crossed: ["Rotate rows and letters separately", "交叉轮换选项和字母"],
  };
  function words(el, en, cn) {
    el.dataset.en = en;
    el.dataset.z = cn;
    el.textContent = say(en, cn);
    return el;
  }
  function action(host, id, en, cn, fn) {
    const el = words(button(host, en, fn), en, cn);
    el.className = id;
    return el;
  }
  function picture(host, v, alt, css) {
    const p = add("img", host, css);
    p.src = enc(v);
    p.alt = alt;
    return p;
  }
  const form = add("section", by("desk"), "diagram-panel");
  by("askbox").after(form);
  const group = add("div", form, "diagram-row");
  const label = words(add("label", group), "Chart or photo", "图表与照片");
  label.htmlFor = "survey-view";
  const method = add("select", group);
  method.id = "survey-view";
  for (const [key, t] of Object.entries(methods)) {
    if (key === "adaptive" && !policy) continue;
    words(add("option", method), ...t).value = key;
  }
  const go = action(group, "survey-now", "Read figure", "读图", askFigure);
  go.id = "survey-now";
  const choices = add("div", form, "diagram-choices");
  const fields = [..."ABCD"].map((c, i) => {
    const label = add("label", choices);
    add("span", label, "", c);
    const el = add("input", label);
    el.type = "text";
    el.maxLength = 180;
    el.autocomplete = "off";
    el.id = "survey-" + i;
    el.addEventListener("input", sync);
    return el;
  });
  const note = add("p", form, "diagram-note");
  const multi = () =>
    ["printed", "conventional", "crossed"].includes(method.value);
  function sync() {
    form.hidden = !page;
    go.disabled =
      by("send").disabled ||
      !page ||
      (multi() && fields.some((el) => !el.value.trim()));
    fields.forEach((el) => (el.disabled = busy));
    method.disabled = busy;
    choices.hidden = !multi();
    note.hidden = ["first", "detail"].includes(method.value);
    if (!note.hidden) {
      if (multi())
        words(
          note,
          "Supply four options. The reader must choose one.",
          "请输入四个选项，模型必须选择其中一项。",
        );
      else
        words(
          note,
          "Research mode. A second look can introduce an error.",
          "研究模式。复读也可能改错。",
        );
    }
  }
  method.addEventListener("change", sync);
  const watch = new MutationObserver(sync);
  for (const id of ["seen", "send", "fileBox"])
    watch.observe(by(id), {
      attributes: true,
      attributeFilter: ["hidden", "disabled"],
    });
  sync();
  function strip(parent, key, item, title, detail = false) {
    const col = add("section", parent, "survey-strip " + key);
    col.dataset.digest = item.digest;
    words(add("span", col, "small-label"), ...title);
    const area = add("div", col, "survey-ink");
    picture(area, item.png, say(...title), "printed-strip");
    const tools = add("div", col, "actions");
    action(tools, "get-eqg", "Save glyphs", "保存字形", () =>
      save(key, item.stream, "eqg"),
    );
    action(tools, "get-png", "PNG", "图片", () => save(key, item.png, "png"));
    action(tools, "reuse", "Read as page", "作为新原稿", () =>
      put(
        "page",
        { kind: detail ? "cut" : "glyphs", value: item.stream },
        say(...title),
      ),
    );
  }
  function show(row, data) {
    const more = add("div", row, "survey-cards");
    const choice = data.index !== undefined;
    if (choice) {
      const letter = "ABCD"[data.index];
      strip(more, "issued", data, [
        "Returned option " + letter,
        "返回选项 " + letter,
      ]);
      strip(more, "command", data.command, ["Original letter", "原始字母"]);
    } else {
      const d = data.decision;
      strip(more, "issued", data, [
        "Answer · " + methods[d.final][0],
        "回答 · " + methods[d.final][1],
      ]);
      for (const r of data.others)
        strip(more, "discarded", r, [
          "Set aside · " + methods[r.view][0],
          "未采用 · " + methods[r.view][1],
        ]);
      if (data.detail)
        strip(
          more,
          "detail",
          data.detail,
          ["Enlarged region", "局部细节"],
          true,
        );
      if (!data.complete)
        words(
          add("p", row, "note"),
          "The writer did not finish. This strip may be incomplete.",
          "书写没有正常结束，答案可能不完整。",
        );
    }
    const exp = add("details", row, "survey-explain");
    words(
      add("summary", exp),
      "See the pictured request",
      "查看模型看到的提问",
    );
    picture(
      exp,
      data.sheet || data.question,
      say("First presentation", "首次提问"),
      "request",
    );
    if (choice && data.view !== "printed")
      words(
        add("p", exp, "note"),
        "First layout of four. The return letter refers to the order you entered.",
        "显示四次排列中的第一次。返回的字母按你输入的顺序编号。",
      );
    if (data.decision && data.view === "adaptive") {
      const d = data.decision;
      words(
        add("p", exp, "note"),
        d.action === "first"
          ? "No second view."
          : d.accept
            ? "The second answer replaced the first."
            : "The first answer was retained.",
        d.action === "first"
          ? "只读了一次。"
          : d.accept
            ? "采用了第二次回答。"
            : "保留了第一次回答。",
      );
    }
    add("small", row, "kind", data.seconds.toFixed(2) + " s");
  }
  async function askFigure() {
    if (!page) return;
    const q = by("query").value.trim();
    if (!q && !question) return;
    const mode = method.value;
    const opts = multi() ? fields.map((el) => el.value.trim()) : null;
    const row = add("article", by("feed"), "turn survey");
    const user = add("div", row, "user", q);
    if (question) {
      const pic = add("img", user);
      pic.src = by("askPic").src;
      pic.alt = say("Question", "问题");
      user.prepend(pic);
    }
    if (opts) {
      const list = add("ol", user, "survey-menu");
      list.type = "A";
      opts.forEach((item) => add("li", list, "", item));
    }
    by("intro").hidden = true;
    document.querySelector(".settings details").open = false;
    const label = add("div", row, "overline");
    add("i", label);
    words(add("span", label), ...methods[mode]);
    const status = add(
      "p",
      row,
      "writing",
      say("Reading the figure…", "正在读图…"),
    );
    try {
      const args = question ? (q ? { caption: q } : {}) : { input: text(q) };
      if (opts) args.options = opts;
      const data = (await call("survey", { view: mode, ...args })).survey;
      status.remove();
      show(row, data);
      by("follow").checked = false;

      row.scrollIntoView({ block: "nearest" });
    } catch (err) {
      status.textContent = say("Unable to finish reading.", "读图未完成。");
      throw err;
    }
  }
})();
