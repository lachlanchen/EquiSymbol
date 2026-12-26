// Re-read the same ink on a different grid. Each action ends the old history.
const spacing = node("div", "spacing");
const align = node("button", "");
align.type = "button";
align.id = "respace";
const explain = node("p", "aside");
spacing.append(align, explain);
spacing.hidden = true;
$("measurement").after(spacing);

function showSpacing(page) {
  spacing.hidden = !page?.info.positioned;
  if (spacing.hidden) return;
  const spaced = Boolean(page.spacing);
  align.setAttribute("aria-pressed", String(spaced));
  align.dataset.en = spaced ? "Restore original page" : "Adjust white space";
  align.dataset.zh = spaced ? "还原原始页面" : "调整字行间距";
  align.textContent = lang(align.dataset.en, align.dataset.zh);
  explain.dataset.en = spaced
    ? "Spacing changed. All original pixels verified."
    : "Try this for a dense grid. Starts a new reading.";
  explain.dataset.zh = spaced
    ? "已调整间距，原图像素可完整还原。"
    : "适用于密集方格排版。调整后将重新阅读。";
  explain.textContent = lang(explain.dataset.en, explain.dataset.zh);
}

align.onclick = () => run(async () => {
  const view = Boolean(ui.source?.spacing);
  say(lang("Checking page pixels…", "正在校验原图…"));
  const d = await call({op: "spacing", flow: !view});
  showPage(d.view);
});

// Apply this preference to one new question, never to a continuation or a page.
const bookBox = node("label", "");
const autoCheck = node("input", "");
autoCheck.type = "checkbox";
autoCheck.id = "autobook";
const autoName = node("span", "");
autoName.dataset.en = "Try an illustrated lookup when relevant";
autoName.dataset.zh = "按问题尝试查阅图文词典";
bookBox.hidden = true;
bookBox.append(autoCheck,autoName);
$("sightbox").after(bookBox);
$("follow").addEventListener("change", controls);

function bookInit() {
  autoCheck.checked = Boolean(ui.model?.autobook);
}

function bookPreference(ask,page) {
  bookBox.hidden = !ui.model?.autobook || !ask || page ||
    ui.arm !== "original" || !$("sight").checked;
  autoName.textContent = lang(autoName.dataset.en,autoName.dataset.zh);
  autoCheck.disabled = ui.busy || (ui.follow && ui.historyArm === ui.arm && $("follow").checked);
}

function openAutomatically() {
  return !bookBox.hidden && autoCheck.checked && ui.mode === "ask" &&
    ui.arm === "original" && !ui.source && $("sight").checked &&
    ($("followbox").hidden || !$("follow").checked);
}

function showChoice(out,data,urls) {
  const d = data.trace?.reference_action;
  const layout = data.trace?.layout_decision;
  if (layout) {
    for (const [k,plan] of Object.entries(layout)) {
      const badge = node("p","meta");
      const what = k === "page" ? lang("Page","材料") : lang("Question","问题");
      const name = ({flow:lang("Respaced","调整字距和行距"),added:lang("Added line space","增加行距")})[plan.view] || lang("Original","原图");
      badge.textContent = what+" · "+name+" · "+plan.original.join(" × ")+" → "+
          plan.size.join(" × ")+" · "+plan.seconds.toFixed(2)+" s";
      out.append(badge);
    }
  }
  if (!d) return;
  const badge = node("div", "tools action-score");
  const label = d.action === "book"
    ? lang("Illustrated reference","图文词典")
    : lang("Direct answer","直接回答");
  const display = (pair) => pair.map(x=>x.toFixed(2)).join(" / ");
  badge.append(node("span","meta",label+" · "+
    lang("Book first","查阅在前")+" "+display(d.book_first)+" · "+
    lang("Book last","查阅在后")+" "+display(d.book_last)+" · "+
    lang("Margin","差值")+" "+d.margin.toFixed(2)+" · "+d.seconds.toFixed(2)+" s"));
  badge.title = lang("Scores for A and B in both orders. A positive margin opens the reference.",
    "分别显示两种顺序下 A、B 的分数。差值大于零时选择查阅。");
  saved(badge,urls,"action.eqg",lang("Decision ↓","选择字形 ↓"),d.stream,"application/octet-stream");
  out.append(badge);
}

const qReset = node("button", "");
qReset.type = "button";
qReset.id = "restore-question";
qReset.hidden = true;
qReset.dataset.en = "Restore original question";
qReset.dataset.zh = "还原原题排版";
$("removeq").before(qReset);
function questionSpacing(question) {
  qReset.hidden = !question?.spacing;
  qReset.textContent = lang(qReset.dataset.en, qReset.dataset.zh);
}
qReset.onclick = () => run(async () => {
  const d = await call({op: "original_question"});
  ui.question = d.view;
  questionSpacing(d.view);
  $("qimage").src = imageURL(d.view.preview);
  $("follow").checked = false;
  controls();
});
