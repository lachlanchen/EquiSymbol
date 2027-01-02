// Add an explicit request for a visual answer to the shared reading desk.
(() => {
  Object.assign(words, {
    artlatin: ["Find a drawing · Latin print", "寻找图形 · 拉丁字母"],
    arthan: ["Find a drawing · Chinese print", "寻找图形 · 中文"],
    markTip: [
      "Experimental. Supply a whole paragraph with drawings in the line. Ask which one fits the description. Answer length is one mark. Check the highlighted crop.",
      "实验功能。给出一整段夹有图形的文字，询问其中的一个图形。答案限一个图形，请核对高亮处。",
    ],
    artRead: [
      "Experimental. The reader finds inline drawings. Open the resulting glyphs to ask for one of them.",
      "实验功能。模型自动定位行中的图形。可打开字形流继续提问。",
    ],
    detected: [
      "possible drawings in reading order",
      "个候选图形，按阅读顺序排列",
    ],
    unlisted: ["unnamed marks in this stream", "个字形没有编码"],
    select: ["Selected occurrence", "选中的图形位置"],
    absent: [
      "No drawing found. Check the picture and type of print.",
      "未检测到图形。请核对图片及识读方式。",
    ],
    forced: [
      "Only one candidate was available. The question could not change the choice.",
      "只有一个候选，问题不会改变选择。",
    ],
    warning: [
      "A mark may be missing or a printed letter may look like a drawing.",
      "模型可能漏掉图形或把文字当成图形。",
    ],
  });
  const layouts = ["artlatin", "arthan"];
  options.layouts.push(...layouts);
  const note = tag("p", "", "mini");
  const group = tag("div", "", "markList");
  group.hidden = true;
  note.hidden = true;
  $("tip").after(note);
  $("result").after(group);
  function describe() {
    const active = layouts.includes($("layout").value);
    note.hidden = !active;
    $("tip").hidden = active;
    $("toggle").hidden = active || task !== "answer" || !options.temporary;
    if (active) {
      note.textContent = t(task === "answer" ? "markTip" : "artRead");
      if (task === "answer")
        status(
          "run",
          lock
            ? t("busy")
            : t(
                "art" + ($("layout").value === "arthan" ? "han" : "latin"),
              ).split(" · ")[0],
        );
    }
  }
  function candidates() {
    group.hidden = true;
    group.replaceChildren();
    if (!report || report.trace.method !== "drawing") return;
    const d = report.trace,
      entries = d.candidates;
    group.hidden = false;
    if (!entries.length) {
      group.append(tag("p", t("absent"), "warn"));
      return;
    }
    group.append(
      tag("h3", entries.length + " " + t(d.detector ? "detected" : "unlisted")),
    );
    const strip = tag("div", "", "controls");
    group.append(strip);
    const selected = d.writing?.index;
    if (selected != null)
      group.append(
        tag("p", t("select") + "  " + (entries.indexOf(selected) + 1), "label"),
      );
    group.append(
      tag(
        "p",
        t(entries.length === 1 && selected != null ? "forced" : "warning"),
        "mini",
      ),
    );
    const original = report.source.original;
    const boxes = report.source.ink_boxes;
    if (!original || !boxes?.length) return;
    const im = new Image();
    im.onload = () => {
      for (const [j, where] of entries.entries()) {
        const [x, y, r, b] = boxes[where],
          w = r - x,
          h = b - y;
        const previewScale = Math.min(3, 72 / Math.max(w, h));
        const fig = tag("figure"),
          cv = tag("canvas");
        cv.width = w;
        cv.height = h;
        cv.style.width = Math.max(1, Math.round(previewScale * w)) + "px";
        cv.style.height = Math.max(1, Math.round(previewScale * h)) + "px";
        cv.getContext("2d").drawImage(im, x, y, w, h, 0, 0, w, h);
        cv.setAttribute("aria-label", String(j + 1));
        fig.style.cssText =
          "margin:0;padding:6px;text-align:center;border:2px solid " +
          (selected === where ? "#b56600" : "#d5dadd") +
          ";border-radius:8px";
        fig.append(cv, tag("figcaption", String(j + 1), "mini"));
        strip.append(fig);
      }
    };
    im.src = preview(original);
  }
  // All input modes share the established composer, click and download paths.
  new MutationObserver(describe).observe($("layout"), { childList: true });
  new MutationObserver(candidates).observe($("result"), { childList: true });
  sync();
  describe();
})();
