// All highlights use cell offsets from a replayed page. We never search the
// text in the browser or use the displayed answer as the next request.
Object.assign(en, {
  title: "Ask a page. See the ink.",
  lead: "Type in English or Chinese, open a saved glyph stream or drop a picture of horizontal print.",
  explain:
    "Ask what the passage says, inspect a quotation, or translate English into Chinese. You can open the written marks as a new passage.",
  pickReader: "Reader",
  pageReader: "Write a quotation · 4B",
  smallReader: "Select a span · small",
  findTip:
    "Ask a short question. The writer can quote or decline. Check the original ink before trusting a reply.",
  onPage: "Source of this quotation",
  exactCut: "Original marks in the first match",
  openCut: "Use original marks",
  saveCut: "Save citation",
  unable: "No quotation",
  noAnswer:
    "The writer stopped without answering. The passage may still contain an answer.",
  endCap:
    "Writing reached the 128-mark limit. This quotation may be incomplete.",
  checkQuote:
    "Check that the quote answers the question and the reading agrees with the original.",
  invisible:
    "Unavailable marks in the passage and question. The writer can’t quote across these positions.",
  matchNumber: "Matching positions",
  why: "Inspect the writing steps",
  conditional:
    "Each row shows the chosen run, its probability among legal runs, and the first choice before the page restriction. These local probabilities do not measure answer accuracy.",
  columns: ["Written", "Given page", "Unrestricted", "Matches"],
  readingWindow: "Proposed reading",
  occurrence: "Match",
  previousHit: "Previous match",
  nextHit: "Next match",
  inkLabel: "Written answer",
  readAnother: "Ask about this passage again",
  answerMarks: "Writer output",
  smallResult:
    "The small reader selects a passage even if the evidence is weak.",
  blankQuote: "The writer selected only spaces. Check the passage.",
});
Object.assign(zh, {
  title: "问一页，核对原字。",
  lead: "输入中英文、打开保存的字形流，或拖入横排印刷页图片。",
  explain:
    "根据原文提问、核对引文，或把英文译成中文。写出的字形可以直接作为下一次输入。",
  pickReader: "阅读模型",
  pageReader: "写出引文 · 4B",
  smallReader: "选取片段 · 小模型",
  findTip: "用简短的问题提问。模型可以引用原文，也可以不回答。请核对原图。",
  onPage: "引文出处",
  exactCut: "首次匹配的原始字形",
  openCut: "用原字形作输入",
  saveCut: "保存引文",
  unable: "未引用",
  noAnswer: "模型停笔，没有回答。原文仍有可能包含答案。",
  endCap: "已达到 128 个字形的输出上限。引文可能不完整。",
  checkQuote: "请核对原图，确认引文回答了问题，并且字形识读正确。",
  invisible: "原文和问题中无法识别的字形数。引文不能跨越这些位置。",
  matchNumber: "匹配位置数",
  why: "查看书写过程",
  conditional:
    "每行给出写出的字形组、在可选项中的概率，以及未限制在原文内时的首选。概率不能代表答案的正确率。",
  columns: ["写出", "条件概率", "未限制首选", "位置数"],
  readingWindow: "识读结果",
  occurrence: "位置",
  previousHit: "上一个位置",
  nextHit: "下一个位置",
  inkLabel: "模型书写",
  readAnother: "继续问同一页",
  answerMarks: "写出的字形",
  smallResult: "即使证据较弱，小模型也会选取片段。",
  blankQuote: "模型只写出空格。请核对原文。",
});
const readerChoice = tag("select"),
  readerRow = tag("label", null, "reader-row");
readerChoice.id = "reader";
for (const [value, title] of [
  ["page", "pageReader"],
  ["small", "smallReader"],
]) {
  const opt = tag("option");
  opt.value = value;
  opt.dataset.i = title;
  readerChoice.append(opt);
}
const readerHead = tag("span");
readerHead.dataset.i = "pickReader";
readerRow.append(readerHead, readerChoice);
$("ask").append(readerRow);
readerChoice.onchange = () => {
  reset();
  choose();
};
function choose() {
  chooseBase();
  if (mode() === "answer" && readerChoice.value === "page")
    $("tip").textContent = t("findTip");
}
function stepView(section, record) {
  const line = tag("details");
  line.id = "decisions";
  line.append(
    tag("summary", t("why") + " · " + record.steps.length),
    tag("p", t("conditional"), "note"),
  );
  const grid = tag("table"),
    title = tag("tr"),
    body = tag("tbody");
  for (const column of t("columns")) title.append(tag("th", column));
  grid.createTHead().append(title);
  const display = (word, id) =>
    id === 0 ? t("ending") : word.replaceAll(" ", "␣");
  for (const step of record.steps) {
    const row = tag("tr");
    if (step.action !== step.free) row.className = "different";
    const values = [
      display(step.written, step.action),
      (step.probability * 100).toFixed(1) + "%",
      display(step.unconstrained, step.free),
      step.matches || "–",
    ];
    for (const value of values) row.append(tag("td", value));
    body.append(row);
  }
  grid.append(body);
  line.append(grid);
  section.append(line);
}
function showEvidence(result) {
  const { source, answer, trace, citation } = result;
  const w = trace.writing;
  const root = tag("section", null, "source-ink");
  root.id = "quotation";
  $("detail").prepend(root);
  if (!answer) {
    $("status").textContent = t("unable");
    $("outputText").textContent = t("noAnswer");
  } else {
    if (w.decision === "limit" || !answer.text.trim()) {
      $("status").textContent = t("attention");
      $("warnings").append(
        tag("p", t(w.decision === "limit" ? "endCap" : "blankQuote"), "warn"),
      );
    }
    root.append(tag("h3", t("onPage")));
    const context = tag("p", null, "quote-context"),
      nav = tag("div", null, "row match-bar"),
      pos = tag("span");
    const full = Array.from(source.text);
    context.id = "window";
    const choices = w.intervals;
    let current = 0;
    const focus = () => {
      const [i, j] = choices[current];
      pos.textContent =
        t("occurrence") +
        " " +
        (current + 1) +
        " / " +
        choices.length +
        "　·　[" +
        i +
        ", " +
        j +
        ")";
      const left = Math.max(i - 60, 0),
        right = Math.min(full.length, j + 60);
      if (
        full.length === source.cells &&
        full.slice(i, j).join("") === answer.text
      ) {
        context.replaceChildren(
          (left ? "…" : "") + full.slice(left, i).join(""),
          tag("mark", full.slice(i, j).join("")),
          full.slice(j, right).join("") + (right < full.length ? "…" : ""),
        );
      } else context.hidden = true;
    };
    nav.append(pos);
    if (choices.length > 1) {
      for (const [key, dir] of [
        ["previousHit", -1],
        ["nextHit", 1],
      ])
        button(nav, t(key), () => {
          current = (current + dir + choices.length) % choices.length;
          focus();
        });
    }
    focus();
    root.append(nav, context, tag("h3", t("exactCut")));
    if (citation.original) {
      const film = tag("div", null, "film"),
        photo = tag("img");
      film.tabIndex = 0;
      photo.alt = t("origin");
      photo.src = "data:image/png;base64," + citation.original;
      film.append(photo);
      root.append(film);
    }
    const bar = tag("div", null, "row citation-actions");
    button(bar, t("openCut"), () => {
      p.use(citation);
      q.clear();
      reset();
      changeMode("answer");
      q.words.focus();
    });
    button(bar, t("saveCut"), () =>
      save("citation-" + citation.sha.slice(0, 10) + ".eqr", citation.packet),
    );
    root.append(bar, tag("p", t("checkQuote"), "note"));
    sheet($("trace"), "exactCut", "citation", citation);
  }
  if (trace.barriers.page + trace.barriers.question > 0)
    $("warnings").append(
      tag(
        "p",
        t("invisible") +
          " " +
          trace.barriers.page +
          " / " +
          trace.barriers.question,
        "warn",
      ),
    );
  const again = tag("button", t("readAnother"), "soft");
  again.id = "another";
  again.onclick = () => {
    p.use(source);
    q.clear();
    reset();
    changeMode("answer");
    q.words.focus();
  };
  root.append(again);
  stepView($("detail"), w);
}
function draw(result) {
  drawDraft(result);
  if (result.trace.method === "page") {
    document.querySelector("footer code").textContent =
      result.trace.parameters.slice(0, 12);
    showEvidence(result);
  } else if (result.trace.method === "small") {
    document.querySelector("footer code").textContent =
      result.trace.camera_update.slice(0, 12);
    $("detail").prepend(tag("p", t("smallResult"), "note"));
  } else {
    const h = result.trace.parameters || result.trace.camera_update;
    document.querySelector("footer code").textContent = h ? h.slice(0, 12) : "";
  }
}
