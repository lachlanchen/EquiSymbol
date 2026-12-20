"use strict";

// The order of these figures is the order of the visible reply, not the page.
function installDrawingView(explicit) {
  let option = null;
  if (explicit) {
    const label = document.createElement("label");
    option = make("input", label);
    option.type = "checkbox";
    option.id = "forms";
    make(
      "span",
      label,
      "",
      tr("Ask for drawings from my books", "查书时请返回字形"),
    );
    $("optionsMore").before(label);
    option.onchange = () => {
      $("books").textContent = option.checked
        ? tr("Show forms", "查字形")
        : tr("Ask my books", "查书作答");
    };
  }
  globalThis.bookForms = Object.freeze({
    request: () => (option?.checked ? "draw" : "consult"),
    show(t, a) {
      const box = t.response;
      for (const other of document.querySelectorAll(".actions")) other.remove();
      box.replaceChildren();
      box.classList.add("citation", "drawing");
      const count = a.forms.length;
      if (a.stop === "stop") {
        make(
          "h2",
          box,
          "",
          a.title +
            " · " +
            (count
              ? a.direction
                ? tr("Later to earlier", "从晚到早")
                : tr("Earlier to later", "从早到晚")
              : tr("No drawings selected", "没有选出字形")),
        );
      } else {
        const line =
          a.status === "heading_size"
            ? tr(
                "Try a shorter question or a closer view",
                "请改用短句或近景图像",
              )
            : tr("Could not open this entry", "没有查到词条");
        make("h2", box, "", line + (a.proposed ? " · " + a.proposed : ""));
      }
      if (count) {
        const strip = make("div", box, "proof");
        for (const [i, form] of a.forms.entries()) {
          const item = make("figure", strip);
          image(item, form.image, form.label, "original");
          make("figcaption", item, "", i + 1 + " · " + form.label);
        }
        make(
          "p",
          box,
          "stats",
          tr(
            "The reader selected and ordered these originals. The captions come from the book. Check the heading and sequence against the page.",
            "模型选择原图并排列次序。图注来自书中。请对照原页核实标题和顺序。",
          ),
        );
      }
      if (a.page) {
        const more = details(
          box,
          tr("Original page and sources", "原页和出处"),
        );
        image(more, a.page, tr("Original page", "原页"), "entry");
        const lines = make("ol", more);
        for (const f of a.forms) {
          const refs = f.credit
            .map((x) =>
              [x.title, x.source, x.location, x.stage, x.id]
                .filter(Boolean)
                .join(" · "),
            )
            .join(" / ");
          make(
            "li",
            lines,
            "",
            tr("Row ", "第 ") +
              f.row +
              tr(" · ", " 行 · ") +
              f.label +
              (refs ? " · " + refs : ""),
          );
        }
      }
      const input = details(
        box,
        tr("Photograph read by the model", "模型读到的图像"),
      );
      image(input, a.preview, tr("Question", "问题"), "strip");
      addAction(input, tr("Save request", "保存问题"), () =>
        archive("question", a.request),
      );
      make(
        "div",
        box,
        "stats",
        (a.explicit
          ? tr("Drawings requested", "指定字形")
          : tr("Automatic choice", "自动选择")) +
          " · " +
          count +
          tr(" glyphs", " 个字形") +
          " · " +
          a.seconds.toFixed(2) +
          " s",
      );
      if (a.answer) {
        const group = make("div", box, "actions");
        addAction(group, tr("Save answer · EQG", "保存回答 · EQG"), () =>
          archive("answer", a.answer),
        );
        if (count) {
          addAction(group, tr("Use as page", "用作书页"), () =>
            attach("page", a.answer, tr("Original drawings", "回答原图")),
          );
          addAction(group, tr("Use as question", "用作问题"), () =>
            attach("question", a.answer, tr("Original drawings", "回答原图")),
          );
        }
      }
    },
  });
}
