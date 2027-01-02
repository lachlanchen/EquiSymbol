// Paired crop and proposed reading use a single address in the original source.
(() => {
  Object.assign(words, {
    paragraph: ["Paragraph · Select a span", "段落 · 选取原文"],
    intervalTip: [
      "Use one horizontal paragraph with a known answer. The reader selects words or drawings and keeps the original marks. It can select an irrelevant passage when the answer is absent.",
      "用于确有答案的横排段落。可提取文字、图形和原始笔画。若文中没有答案，模型也会选出片段。",
    ],
    intervalTop: ["Selected from the page", "选取的原文"],
    intervalWarn: [
      "The weights compare possible locations. Check the highlighted source even when one location dominates.",
      "权重用来比较位置。即使某处权重很高，也请核实原文高亮处。",
    ],
  });
  options.layouts.push("paragraph");
  const note = tag("p", "", "mini");
  note.id = "region-tip";
  $("tip").after(note);
  const summary = tag("section", "", "writingDetail");
  summary.id = "region-summary";
  summary.hidden = true;
  $("result").after(summary);
  function instruction() {
    note.hidden = $("layout").value !== "paragraph";
    if (note.hidden) return;
    $("toggle").hidden = true;
    $("temporary").checked = false;
    $("tip").hidden = true;
    note.textContent = t("intervalTip");
  }
  function explain() {
    summary.hidden = true;
    summary.replaceChildren();
    const hit = report?.trace?.interval;
    if (!hit || report.trace.method !== "interval" ||
       !$("result").querySelector(".originTag")) return;
    const start = hit.start + 1, end = hit.stop;
    const which = start === end ? String(start) : start + "–" + end;
    const pct = p => (100 * p).toFixed(1) + "%";
    const title = lang ? "第 " + which + " 个字形" :
      (start === end ? "Glyph " : "Glyphs ") + which;
    const detail = lang ?
      "候选共 " + hit.count + " 段。最高权重 " + pct(hit.probability) + "，第二位 " + pct(hit.runner_up) + "。" :
      hit.count + " possible spans. First " + pct(hit.probability) + ", second " + pct(hit.runner_up) + ".";
    summary.append(tag("strong", t("intervalTop") + " · " + title),
      tag("p", detail, "mini"), tag("div",t("intervalWarn"),"warn"));
    summary.hidden = false;
  }
  new MutationObserver(instruction).observe($("layout"), {childList:true});
  new MutationObserver(explain).observe($("result"), {childList:true});
  sync();
  instruction();
})();
