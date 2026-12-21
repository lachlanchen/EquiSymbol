"use strict";
// Historical forms. Only the reader can determine the subject, order and terminal action.
(() => {
  const settings = document.documentElement.dataset;
  const local = settings.route === "local";
  const label = document.querySelector("#intro h1");
  const intro = document.querySelector("#intro p");
  const category = document.querySelector("#intro .overline span");
  for (const node of [label, intro, category]) node.removeAttribute("data-z");
  const request = document.createElement("button");
  request.id = "drawings";
  request.type = "button";
  request.className = "quiet";
  request.dataset.en = "Find forms";
  request.dataset.z = "查字形演变";
  request.textContent = say(request.dataset.en, request.dataset.z);
  by("send").before(request);
  function sync() {
    const book = {
      commons: say("Wikimedia Commons", "维基共享资源"),
      fit: say("Research edition", "研究版"),
      expanded: say("Extended edition", "扩展版")
    }[settings.edition];
    category.textContent = book + "  /  " + (local ? say("Optical reader", "视觉阅读") : say("Visual language reader", "视觉语言阅读器"));
    label.textContent = say("How did a character change?", "一个字，几种写法？");
    intro.textContent = say(
      "Ask about one Chinese character. Choose Find forms to see the drawings in the order you request. You can type, send a picture of the question or open a glyph stream.",
      "输入一个汉字的演变问题，点击「查字形演变」，即可按要求的顺序查看字形。也可以打开问题图片或字形流。"
    );
    if (!local) intro.textContent += say(" Use Ask for general questions.", " 普通问题请用「提问」。");
    request.textContent = say(request.dataset.en, request.dataset.z);
    if (local) {
      by("query").placeholder = question
        ? say("A single picture can contain the whole question.", "可用一张图片输入完整问题。")
        : say("Try asking for the forms of 水, oldest first", "例如，水字从早到晚有哪些写法？");
    }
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
    if (r.direction.reverse !== null && r.status === "opened") add("span", heading, "", r.direction.reverse
      ? say("Later to earlier", "从晚到早")
      : say("Earlier to later", "从早到晚"));
    if (r.status !== "opened") {
      add("p", turn, "clipped", !r.title.name
        ? say("I could not identify the character. Try a clearer picture or type the question.", "未读出字头，请换一张清晰的图片或直接输入问题。")
        : r.status === "missing"
        ? say("This edition has no illustrated entry under that heading.", "本版未收录该字头的图解条目。")
        : say("The selected entry could not be displayed.", "未能显示选中的条目。"));
    } else if (!r.rows.length) {
      add("p", turn, "clipped", say("The reader selected no drawings.", "模型未选中任何字形。"));
    } else {
      const grid = add("ol", turn, "book-grid");
      for (const [i, row] of r.rows.entries()) {
        const item = add("li", grid);
        imageIn(item, row.label, files[row.original]);
        add("div", item, "", String(i + 1).padStart(2, "0") + "  " + row.label);
        for (const credit of row.credits) {
          if (!credit.page?.startsWith("https://commons.wikimedia.org/wiki/File:")) continue;
          const a = add("a", item, "credit", say("Original", "原图") + " · " + credit.license);
          a.href = credit.page;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
        }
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
    const general = r.model.called_general;
    const note = !r.title.name
      ? say("No heading passed the visual check.", "没有通过视觉验证的字头。")
      : r.title.source === "fixation"
      ? say("The heading comes from a shape match at the predicted position.", "字头来自模型定位后匹配到的字形。")
      : say("The reader proposed a name from a separate character set and checked it against the image.", "模型从独立字表中提出字头，并与图像核对。");
    const mode = general ? say("General model used", "已调用通用模型") : say("Optical path", "视觉路径");
    add("p", more, "route-caption", mode + " · " + say("Check the reading and historical order.", "请核对字头和历史顺序。"));
    if (files["fixation.png"]) {
      const patch = add("div", more, "patch");
      imageIn(patch, say("Located mark", "定位的字形"), files["fixation.png"]);
      add("small", patch, "", say("Crop from the question", "问题中的局部图像"));
    }
    add("p", more, "meta", note + " " + Math.round(gallery.seconds * 1000) + " ms");
    imageIn(more, say("Visual question", "读入的问题"), files["question.png"]);
    if (files["entry.png"]) imageIn(more, say("Opened entry", "模型打开的条目"), files["entry.png"]);
    const extra = add("div", more, "actions");
    if (files["fixation.png"]) button(extra, say("Save crop", "保存裁切图"), () => save("crop", files["fixation.png"], "png"));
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
  if (local) {
    by("query").addEventListener("keydown", ev => {
      if (!ev.isComposing && ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        ev.stopImmediatePropagation();
        if (!request.disabled) request.click();
      }
    }, true);
    window.addEventListener("dragover", e => e.preventDefault());
    window.addEventListener("drop", e => {
      e.preventDefault();
      e.stopImmediatePropagation();
      const f = e.dataTransfer.files[0];
      if (f) transaction(async () => put("question", await fileItem(f), f.name));
    }, true);
  }
})();
