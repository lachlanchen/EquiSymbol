"use strict";
(() => {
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

  const panel = document.querySelector(".diagram-panel");
  const row = add("div", panel, "evidence-tools");
  words(add("span", row), "Find the writing in the photo", "在照片中找出文字");
  const go = action(
    row,
    "evidence-now",
    "Answer + show area",
    "回答并标出位置",
    read,
  );
  go.id = "evidence-now";
  function sync() {
    row.hidden =
      !page ||
      ["printed", "crossed", "conventional"].includes(by("survey-view").value);
    go.disabled = busy || !page || by("send").disabled;
  }
  by("survey-view").addEventListener("change", sync);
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

  function result(host, item) {
    const cards = add("div", host, "survey-cards");
    strip(cards, "writing", item.writing, ["Answer", "回答"]);
    strip(cards, "source", item.source, ["Original marks", "原图裁片"], true);
    const status = add("div", host, "evidence-status");
    if (!item.complete)
      words(
        add("strong", status),
        "Generation stopped early. ",
        "回答未生成完毕。",
      );
    words(
      add("span", status),
      item.notice,
      "这是模型选中的区域。即使回答看起来合理，位置也可能有误。",
    );
    const area = add("figure", host, "evidence-locator");
    picture(
      area,
      item.marked,
      say("Selected area on the source", "在原图上标出所选位置"),
      "evidence-overview",
    );
    const caption = add("figcaption", area);
    words(add("span", caption), "Photo coordinates", "原图坐标");
    add("code", caption, "", item.box.join(" · "));
    const more = add("details", host, "survey-explain");
    words(
      add("summary", more),
      "Printed question and reading details",
      "印刷问题与阅读细节",
    );
    picture(
      more,
      item.question,
      say("Printed question", "印刷问题"),
      "request",
    );
    words(add("span", more), "Text reading", "文字转写");
    add("p", more, "evidence-text", item.text || "—");
    add(
      "small",
      more,
      "kind",
      item.stop + " · " + item.seconds.toFixed(2) + " s",
    );
    action(more, "save-marked", "Save marked photo", "保存标注图", () =>
      save("marked", item.marked, "png"),
    );
  }
  async function read() {
    if (!page) return;
    const q = by("query").value.trim();
    if (!q && !question) return;
    const turn = add("article", by("feed"), "turn evidence-reading");
    const user = add("div", turn, "user", q);
    if (question) {
      const pic = add("img", user);
      pic.src = by("askPic").src;
      pic.alt = say("Question", "问题");
      user.prepend(pic);
    }
    by("intro").hidden = true;
    document.querySelector(".settings details").open = false;
    const label = add("div", turn, "overline");
    add("i", label);
    words(add("span", label), "Read and locate", "看图找字");
    const note = add(
      "p",
      turn,
      "writing",
      say("Reading the photo…", "正在读图…"),
    );
    try {
      const args = question ? (q ? { caption: q } : {}) : { input: text(q) };
      const data = (await call("evidence", args)).evidence;
      note.remove();
      result(turn, data);
      by("follow").checked = false;
      turn.scrollIntoView({ block: "nearest" });
    } catch (err) {
      note.textContent = say("Unable to finish reading.", "读图未完成。");
      throw err;
    }
  }
})();
