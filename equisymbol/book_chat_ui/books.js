"use strict";
// A separate action uses the same input and conversation as Send.
{
  const button = document.createElement("button");
  button.id = "books";
  button.textContent = tr("Ask my books", "查书作答");
  button.title = tr(
    "Start a new question with a page from the local library",
    "让模型从本地资料中查找书页，开始新一轮阅读",
  );
  $("send").before(button);
  function evidence(t, entry) {
    const section = make("aside", t.turn, "citation");
    t.response.before(section);
    if (entry.status !== "opened") {
      make(
        "h2",
        section,
        "",
        tr("Could not open a reference", "没有打开参考页"),
      );
      make(
        "p",
        section,
        "stats",
        entry.proposed || tr("No complete heading", "未读出完整词头"),
      );
      return;
    }
    make("h2", section, "", tr("Reference · ", "参考页 · ") + entry.title);
    const group = make("div", section, "proof");
    const source = details(
      section,
      tr("Inspect the page and credits", "查看原页和出处"),
    );
    const sheet = make("img", source, "entry");
    sheet.alt = tr("Actual page used as input", "模型实际读到的书页");
    const list = make("ol", source);
    let drawings = 0;
    const columns = [];
    for (const [i, refs] of entry.credits.entries()) {
      const label = entry.labels[i];
      const caption = refs
        .map((x) =>
          [x.title, x.source, x.location, x.stage, x.id]
            .filter(Boolean)
            .join(" · "),
        )
        .join(" / ");
      make("li", list, "", label + " · " + caption);
      if (!refs.some((x) => x.stage)) continue;
      const item = make("figure", group);
      const canvas = make("canvas", item);
      columns.push([canvas, entry.boxes[i]]);
      canvas.title = caption;
      make("figcaption", item, "", label);
      drawings++;
    }
    sheet.onload = () => {
      for (const [canvas, [x, y, r, b]] of columns) {
        canvas.width = r - x;
        canvas.height = b - y;
        canvas
          .getContext("2d")
          .drawImage(sheet, x, y, r - x, b - y, 0, 0, r - x, b - y);
      }
    };
    sheet.src = "data:image/png;base64," + entry.image;
    const caption = make(
      "p",
      section,
      "stats",
      drawings
        ? tr(
            "Original images in page order. The model writes below.",
            "原图按书页次序排列。下方为模型生成的回答。",
          )
        : tr(
            "This is the entry the model opened. Check the heading.",
            "这是模型查到的词条，请核对词头。",
          ),
    );
    source.before(caption);
    const download = make(
      "button",
      section,
      "outline",
      tr("Save original rows · EQG", "保存原页条目 · EQG"),
    );
    download.onclick = () => archive("rows", entry.rows);
    source.after(download);
  }
  button.onclick = async () => {
    if (busy || !state.tab) return;
    if (source) {
      fail(
        tr(
          "Use Send with this page, or remove it to look in the library.",
          "请点发送来阅读所附的书页，或移除书页后再查书。",
        ),
      );
      return;
    }
    const value = question || { kind: "text", value: promptBox.value };
    if (!question && !value.value.trim()) {
      promptBox.focus();
      return;
    }
    loading(true);
    $("intro").hidden = $("examples").hidden = true;
    const t = newTurn(
      question ? $("questionTag").firstElementChild.textContent : value.value,
    );
    t.status.textContent = tr("Looking for the subject…", "正在识别词头…");
    t.turn.scrollIntoView({ block: "start" });
    try {
      const result = await call(
        globalThis.bookForms?.request() ?? "consult",
        {
          question: value,
          sight: $("sight").checked,
          limit: Number($("limit").value),
        },
        (e) => {
          if (e.event === "evidence") evidence(t, e.source);
          else listen(t, e);
        },
      );
      if (result.miss) {
        t.response.remove();
        $("follow").checked = false;
        return;
      }
      if (result.drawing) globalThis.bookForms.show(t, result.drawing);
      else finish(t, result);
      state = result;
      $("follow").checked = result.follow;
      question = source = note = null;
      promptBox.value = "";
    } catch (e) {
      t.status.textContent = tr("Could not finish this turn", "本轮没有完成");
      t.status.className = "fault";
      fail(e);
    } finally {
      loading(false);
      promptBox.focus({ preventScroll: true });
      t.turn.scrollIntoView({ block: "start" });
    }
  };
}
