// The script and the reply medium are selected by the model.
(() => {
  const use = SET_DEFAULT;
  Object.assign(words, {
    paragraph: use
      ? ["Paragraph · Automatic", "段落 · 自动选择"]
      : ["Paragraph · Experimental", "段落 · 实验功能"],
    paragraphTip: [
      "One horizontal paragraph. A picture can contain letters and small drawings. Check the proposed reading and the highlighted crop.",
      "输入横排的一段话，图中可以有文字和小图形。请核对模型的识读结果和高亮的原图。",
    ],
    paragraphQuestion: [
      "Ask about the page. The model chooses between a quotation and one original drawing.",
      "直接提问，模型从原文和原图中选择引文或单个图形。",
    ],
    directReply: ["Selected one drawing", "答案来自原图"],
    ordinaryReply: ["Quotation writer", "引文模型"],
    decisionTip: [
      "Check the original. Action weights do not measure correctness.",
      "请核对原文。选择概率不代表正确率。",
    ],
    trialHint: [
      "Experimental. Use the individual readers if the camera or answer choice fails.",
      "实验功能。如果自动选择有误，请试用单独的识读模式。",
    ],
  });
  options.layouts.unshift("paragraph");
  const hint = tag("p", "", "mini");
  const choice = tag("div", "", "mini");
  hint.id = "mixed-hint";
  choice.id = "mixed-decision";
  $("tip").after(hint);
  $("result").after(choice);
  function tips() {
    const on = $("layout").value === "paragraph";
    hint.hidden = !on;
    if (!on) return;
    $("toggle").hidden = true;
    $("tip").hidden = true;
    hint.textContent = [
      use ? "" : t("trialHint"),
      t("paragraphTip"),
      task === "answer" ? t("paragraphQuestion") : "",
    ]
      .filter(Boolean)
      .join(" ");
  }
  function show() {
    choice.hidden = true;
    choice.replaceChildren();
    if (!report || report.trace.method !== "mixed" || !report.trace.scores)
      return;
    const trace = report.trace;
    const label = t(
      trace.branch === "select" ? "directReply" : "ordinaryReply",
    );
    choice.append(tag("strong", label), tag("p", t("decisionTip"), "mini"));
    const list = tag("div", "", "controls");
    const plan = trace.scores;
    for (let i = 0; i < plan.distribution.length; i++) {
      const name = i === 0 ? t("ordinaryReply") : "#" + i;
      const active = i === 0 ? plan.index == null : i - 1 === plan.index;
      const item = tag(
        "span",
        name + "  " + (plan.distribution[i] * 100).toFixed(1) + "%",
        "mini",
      );
      item.style.cssText =
        "padding:4px 9px;border-radius:6px;overflow-wrap:anywhere;background:" +
        (active ? "#e1eee7" : "#f4f5f4") +
        ";color:#203830";
      list.append(item);
    }
    choice.append(list);
    choice.hidden = false;
  }
  new MutationObserver(tips).observe($("layout"), { childList: true });
  new MutationObserver(show).observe($("result"), { childList: true });
  sync();
  function apply() {
    if (use && (task === "answer" || task === "read")) {
      $("layout").value = "paragraph";
      sync();
    }
    tips();
  }
  const clear = $("clear").onclick;
  $("clear").onclick = () => {
    clear();
    apply();
  };
  apply();
  show();
})();
