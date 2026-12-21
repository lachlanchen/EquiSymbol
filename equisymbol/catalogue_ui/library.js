"use strict";
// Extends the ordinary reading desk with a second, explicitly selected task.
(() => {
  const request = document.createElement("button");
  request.id = "drawings";
  request.type = "button";
  request.className = "quiet";
  request.dataset.en = "Find forms";
  request.dataset.z = "查字形演变";
  request.textContent = say(request.dataset.en, request.dataset.z);
  by("send").before(request);
  function sync() {
    request.title = say(
      "Ask for historical drawings of one Chinese character in either direction. Uses the local book and only this question.",
      "输入一个汉字的演变问题，可指定顺序。只读取本次问题和本地书目。"
    );
    request.disabled = by("send").disabled || !!page;
    request.hidden = !!page;
  }
  const watch = new MutationObserver(sync);
  watch.observe(by("send"), { attributes: true, attributeFilter: ["disabled"] });
  watch.observe(by("remove"), { attributes: true, attributeFilter: ["hidden"] });
  watch.observe(document.documentElement, { attributes: true, attributeFilter: ["lang"] });
  sync();

  function imageIn(container, name, image) {
    const img = add("img", container);
    img.alt = name;
    img.src = enc(image);
    return img;
  }
  function result(turn, gallery) {
    const r = gallery.record, files = gallery.pictures;
    const heading = add("h3", turn, "book-heading", r.title.name || "–");
    add("span", heading, "", r.direction.reverse
      ? say("Later to earlier", "从晚到早")
      : say("Earlier to later", "从早到晚"));
    if (r.status !== "opened") {
      add("p", turn, "clipped", r.status === "no_title"
        ? say("No complete heading was found.", "未读出完整的书目字头。")
        : say("The selected entry could not be displayed.", "未能显示选中的条目。"));
    } else if (!r.rows.length) {
      add("p", turn, "clipped", say("The reader selected no drawings.", "模型未选中任何字形。"));
    } else {
      const grid = add("ol", turn, "book-grid");
      for (const [i, row] of r.rows.entries()) {
        const item = add("li", grid);
        imageIn(item, row.label, files[row.original]);
        add("div", item, "", String(i + 1).padStart(2, "0") + "  " + row.label);
      }
      add("p", turn, "book-note", say(
        "The reader chose and ordered these rows. The drawings and captions come from the local edition. Check them against the entry.",
        "模型选择并排列了这些行。图形和图注来自本地版本，请对照条目核实。"
      ));
    }
    const actions = add("div", turn, "actions");
    if (files["answer.eqg"]) {
      button(actions, say("Save glyphs", "保存字形流"), () => save("drawings", files["answer.eqg"], "eqg"));
      button(actions, say("Save strip", "保存图像"), () => save("drawings", files["answer.png"], "png"));
      if (r.rows.length) button(actions, say("Use as a question", "作为新问题"), () =>
        put("question", { kind: "glyphs", value: files["answer.eqg"] }, say("Book drawings", "原书字形")));
    }
    const more = add("details", turn, "book-sources");
    add("summary", more, "", say("Inspect entry and decision", "核对原文与决策过程"));
    const note = r.title.certified
      ? say("The winning spelling is certified within the book. It may be the wrong character.", "在该书目范围内，这个字的完整输出概率确定最高，但仍可能读错。")
      : say("The search limit was reached without a unique winner.", "检索次数用完，未能确定唯一的最高概率字。");
    add("p", more, "meta", note + " " + Math.round(gallery.seconds * 1000) + " ms");
    imageIn(more, say("Visual question", "读入的问题"), files["question.png"]);
    if (files["entry.png"]) imageIn(more, say("Opened entry", "模型打开的条目"), files["entry.png"]);
    const extra = add("div", more, "actions");
    button(extra, say("Save decision and sources", "保存决策和出处"), () => save("reading", r, "json"));
    if (files["entry.png"]) button(extra, say("Save entry", "保存条目"), () => save("entry", files["entry.png"], "png"));
    if (files["title.eqg"]) button(extra, say("Save heading", "保存字头"), () => save("heading", files["title.eqg"], "eqg"));
  }

  async function find() {
    if (page) throw Error(say("Close the page first.", "请先关闭单独的原稿。"));
    const q = by("query").value.trim();
    if (!q && !question) return;
    const turn = add("article", by("feed"), "turn book-turn");
    const user = add("div", turn, "user", q);
    if (question) {
      const im = document.createElement("img");
      im.src = by("askPic").src;
      im.alt = say("Question", "图片问题");
      user.prepend(im);
    }
    const line = add("div", turn, "overline");
    add("i", line);
    add("span", line, "", say("Sightline · Illustrated edition", "Sightline · 图解版"));
    const status = add("p", turn, "writing", say("Reading the question…", "正在读题…"));
    by("intro").hidden = true;
    document.querySelector(".settings details").open = false;
    status.scrollIntoView({block:"nearest"});
    try {
      const args = question ? (q ? { caption: q } : {}) : { input: text(q) };
      const answer = await call("drawings", args);
      status.remove();
      result(turn, answer.illustration);
      by("query").value = "";
      by("follow").checked = false;
      question = false;
      turn.scrollIntoView({ block: "nearest" });
    } catch(e) {
      status.textContent = say("Reading interrupted", "阅读中断");
      throw e;
    }
  }
  request.onclick = () => transaction(find);
})();
