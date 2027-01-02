// Keep the reader visible on the same form. No automatic retry with another model.
Object.assign(words, {
  fastAnswer: ["Quick quote · CPU", "快速摘录 · CPU"],
  fastHint: [
    "Quick quote always picks a passage. Check its position and support. The 4B writer can leave an answer blank.",
    "快速摘录总会选取一段原文，请核对位置和依据。4B 模型可以拒答。",
  ],
  cpuUsed: ["Quick quotation · CPU", "快速摘录 · CPU"],
  cpuWarn: [
    "Weak evidence. The quick reader picks a span even if the page has no answer.",
    "依据较弱。即使原文没有答案，快速摘录也会返回片段。",
  ],
  writerUsed: ["Local 4B writer", "本机 4B 模型"],
  openWriter: [
    "Loading the 4B writer on this workstation. The first answer can take about a minute.",
    "正在本机加载 4B 模型，首次回答可能需要约一分钟。",
  ],
  writeHint: [
    "The 4B writer loads on first use. Press Ctrl+C in the terminal to close it.",
    "首次使用会加载 4B 模型。请在终端按 Ctrl+C 退出。",
  ],
});
function updateChoice() {
  const ordinary =
    task === "answer" &&
    ["rows", "columns"].includes($("layout").value) &&
    !$("temporary").checked;
  const writing = task !== "read";
  $("quick").hidden = !ordinary;
  $("quick").textContent = t("fastAnswer");
  $("courseNote").hidden = !writing;
  $("courseNote").textContent = ordinary ? t("fastHint") : t("writeHint");
  if (!lock && writing) {
    $("run").textContent += " · 4B";
  }
}
function markChoice(trace, out) {
  if (trace.path === "quick") {
    out.append(tag("div", t("cpuUsed"), "originTag"));
    if (trace.accepted !== true) out.append(tag("div", t("cpuWarn"), "warn"));
  } else if (trace.path === "writer") {
    out.append(tag("div", t("writerUsed"), "originTag"));
  }
}
(() => {
  const run = $("run");
  const actions = tag("div", "", "offer");
  const note = tag("p", "", "mini");
  note.id = "courseNote";
  const small = button("", () => run.onclick(true), "go");
  small.id = "quick";
  run.before(actions);
  actions.append(run, small);
  actions.after(note);
  $("result").setAttribute("aria-live", "polite");
  sync();
})();
