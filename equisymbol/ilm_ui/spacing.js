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
