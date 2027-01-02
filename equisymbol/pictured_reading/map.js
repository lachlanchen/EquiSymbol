// Source locations come from successful pixel checks on the submitted page.
// The browser only switches between locations already found by the writer.
Object.assign(en, {
  layoutChoice: "Picture layout",
  scanRows: "Read across rows",
  scanColumns: "Detect two columns",
  alphabetChoice: "Page alphabet",
  plainWriting: "Original",
  extraWriting: "Include more Chinese forms",
  markedArea: "Place on the page",
  readingPlan: "Reading order",
  picturedArea:
    "Photographed page with the corresponding original glyphs marked",
  notFound:
    "The source strip is available. We couldn’t verify a place on this picture.",
  regionOne: "Read across rows.",
  regionMany: "The numbers show the detected reading order.",
  additionalForms: "Additional shapes read on the page and in the question",
  openSource: "Open picture",
  saveMap: "Save marked image",
  occurrenceNo: "Matching location",
  mapDescription:
    "Gold shows the matching cells. Check the surrounding words, especially on pages with similar fields.",
});
Object.assign(zh, {
  layoutChoice: "图片版式",
  scanRows: "逐行阅读",
  scanColumns: "自动识别双栏",
  alphabetChoice: "引文字形",
  plainWriting: "基础字形",
  extraWriting: "加入更多汉字字形",
  markedArea: "原图位置",
  readingPlan: "阅读顺序",
  picturedArea: "原图与引文字形位置",
  notFound: "可查看字形流。无法确认字形在原图中的位置。",
  regionOne: "按行阅读。",
  regionMany: "数字显示各区域的阅读顺序。",
  additionalForms: "原文和问题中增加的字形数",
  openSource: "打开图片",
  saveMap: "保存标注图片",
  occurrenceNo: "匹配位置",
  mapDescription:
    "黄色为原图中匹配的字形。请核对上下文，留意同一页上内容相近的栏目。",
});
function pageSetting(el, key, id, options) {
  const label = tag("label", null, "reader-row"),
    head = tag("span"),
    choice = tag("select");
  head.dataset.i = key;
  choice.id = id;
  for (const [value, title] of Object.entries(options)) {
    const opt = tag("option");
    opt.value = value;
    opt.dataset.i = title;
    choice.append(opt);
  }
  label.append(head, choice);
  el.append(label);
  choice.onchange = () => {
    reset();
    choose();
  };
  return choice;
}
const layoutChoice = pageSetting($("inputs"), "layoutChoice", "layout", {
  rows: "scanRows",
  columns: "scanColumns",
});
const scriptChoice = pageSetting($("ask"), "alphabetChoice", "script", {
  standard: "plainWriting",
  expanded: "extraWriting",
});
scriptChoice.value = defaultScript;
function scriptMode() {
  scriptChoice.parentElement.hidden =
    !allowScript || readerChoice.value !== "page";
}
readerChoice.addEventListener("change", scriptMode);
scriptMode();
let markIndex = () => {};
function showMap(trace, payload) {
  const tab = tag("section", null, "location");
  tab.id = "location";
  const m = trace.picture;
  const intervals =
    trace.writing?.intervals || (trace.bounds ? [trace.bounds] : []);
  const parts = m.regions,
    [W, H] = m.size;
  const heading = tag("h3", t(intervals.length ? "markedArea" : "readingPlan"));
  const count = tag("div", null, "note");
  count.setAttribute("aria-live", "polite");
  count.id = "place";
  const view = tag("canvas");
  view.id = "places";
  view.setAttribute("aria-label", t("picturedArea"));
  view.setAttribute("role", "img");
  const photo = new Image(),
    caption = tag(
      "p",
      t(parts.length ? "regionMany" : "regionOne") +
        (intervals.length ? " " + t("mapDescription") : ""),
      "note",
    );
  const bar = tag("div", null, "row");
  const download = tag("button", t("saveMap"), "link");
  download.hidden = true;
  bar.append(heading, download);
  tab.append(bar, count, view, caption);
  let current = 0;
  function paint() {
    if (!photo.naturalWidth) return;
    view.width = photo.naturalWidth;
    view.height = photo.naturalHeight;
    const ctx = view.getContext("2d");
    ctx.drawImage(photo, 0, 0);
    const x = view.width / W,
      y = view.height / H;
    const width = Math.max(1, view.width / 525);
    const stamp = Math.max(11, Math.min(view.height / 7, view.width / 34));
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "bold " + stamp * 0.7 + "px system-ui";
    for (const [i, r] of parts.entries()) {
      const [a, b, c, d] = r.box;
      ctx.lineWidth = width;
      ctx.strokeStyle = "#0a7056";
      ctx.strokeRect(
        a * x + width,
        b * y + width,
        (c - a) * x - 2 * width,
        (d - b) * y - 2 * width,
      );
      ctx.fillStyle = "#085a44";
      ctx.fillRect(a * x, b * y, stamp, stamp);
      ctx.fillStyle = "#fff";
      ctx.fillText(String(i + 1), a * x + stamp / 2, b * y + stamp / 2);
    }
    const range = intervals[current];
    let n = 0;
    if (range) {
      const [i, j] = range;
      ctx.strokeStyle = "rgba(180,90,12,.9)";
      ctx.fillStyle = "rgba(255,191,27,.43)";
      ctx.lineWidth = width * 0.65;
      for (const box of m.cuts.slice(i, j)) {
        if (!box) continue;
        const [a, b, c, d] = box;
        ctx.fillRect(a * x, b * y, (c - a) * x, (d - b) * y);
        ctx.strokeRect(a * x, b * y, (c - a) * x, (d - b) * y);
        n++;
      }
      count.textContent =
        t("occurrenceNo") +
        " " +
        (current + 1) +
        " / " +
        intervals.length +
        "  ·  [" +
        i +
        ", " +
        j +
        ")";
    }
    view.dataset.marks = String(n);
    view.dataset.occurrence = String(current);
    view.dataset.regions = String(parts.length);
    download.hidden = false;
  }
  photo.onload = paint;
  photo.onerror = () => {
    tab.replaceChildren(tag("p", t("notFound"), "note"));
  };
  photo.src = "data:image/png;base64," + payload;
  markIndex = (i) => {
    current = i;
    paint();
  };
  download.onclick = () =>
    save(
      "location-" + m.source.slice(0, 10) + "-" + (current + 1) + ".png",
      view.toDataURL("image/png").split(",")[1],
    );
  return tab;
}
function draw(result) {
  markIndex = () => {};
  const tr = result.trace;
  const panel =
    tr.picture && result.photograph ? showMap(tr, result.photograph) : null;
  drawStrip(result);
  if (panel) {
    const place = document.querySelector(".source-ink");
    if (place) place.prepend(panel);
    else $("detail").prepend(panel);
  }
  if (tr.picture_unlocated)
    $("warnings").append(tag("p", t("notFound"), "note"));
  if (tr.extended)
    $("detail").append(
      tag(
        "p",
        t("additionalForms") +
          " " +
          tr.additional.page +
          " / " +
          tr.additional.question,
        "note",
      ),
    );
}
