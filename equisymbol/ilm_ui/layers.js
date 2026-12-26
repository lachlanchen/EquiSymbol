// This changes the actual page visible to the next turn.
const inkViews = node("details", "ink-views");
inkViews.hidden = true;
const inkHeading = node("summary", "");
const inkStats = node("p", "aside");
const inkActions = node("div", "ink-actions");
const inkWarning = node("p", "aside");
inkWarning.dataset.en = "Switching views starts a new reading. The reader sees and saves only this view.";
inkWarning.dataset.zh = "切换视图会开始新的阅读。模型只读取和保存当前视图。";
inkViews.append(inkHeading, inkStats, inkActions, inkWarning);
$("drop").after(inkViews);
for (const [k,en,zh] of [
  ["complete","All ink","全部"],
  ["words","Inside boxes","框内"],
  ["remainder","Outside boxes","框外"],
  ["strip","Reflow boxes","重排框内字形"],
]) {
  const button = node("button", "small");
  button.type = "button";
  button.dataset.en = en;
  button.dataset.zh = zh;
  button.dataset.layer = k;
  button.id = "layer-"+k;
  button.onclick = () => run(async () => {
    if (button.getAttribute("aria-pressed") === "true") return;
    const result = await call({op: "layer", view:k});
    showPage(result.view);
  });
  inkActions.append(button);
}
function layersOfPage(v) {
  const marks = v?.marks;
  inkViews.hidden = !marks;
  const save=$("save_source");
  save.dataset.en = marks ? "Save marks" : "Save input";
  save.dataset.zh = marks ? "保存字形流" : "保存输入流";
  save.textContent = lang(save.dataset.en,save.dataset.zh);
  if (!marks) return;
  if (marks.view !== "complete") spacing.hidden = true;
  const names = [...inkActions.children];
  let chosen = "";
  for (const button of names) {
    const active = button.dataset.layer === marks.view;
    button.setAttribute("aria-pressed",String(active));
    if (active) chosen=button;
    button.textContent=lang(button.dataset.en,button.dataset.zh);
  }
  inkHeading.dataset.en = "Glyph stream · " + chosen.dataset.en;
  inkHeading.dataset.zh = "字形流 · " + chosen.dataset.zh;
  inkHeading.textContent = lang(inkHeading.dataset.en, inkHeading.dataset.zh);
  inkStats.dataset.en = "Full page · " + marks.proposals + " boxes · " + marks.fragments +
    " other fragments · " + marks.packets + " EQG";
  inkStats.dataset.zh = "整页 · " + marks.proposals + " 个区域 · " + marks.fragments +
    " 个其余笔画片段 · " + marks.packets + " 份 EQG";
  inkStats.textContent=lang(inkStats.dataset.en,inkStats.dataset.zh);
  inkWarning.textContent=lang(inkWarning.dataset.en,inkWarning.dataset.zh);
}
