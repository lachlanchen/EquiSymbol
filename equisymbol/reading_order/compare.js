// Two compositions of the existing operations. An intermediate field always carries EQR.
// The launch manifest exposes only orders confirmed in the paired picture trial.
(() => {
  const allowed = __ORDERS_ALLOWED__;
  if (!allowed.length) return;
  const area = document.querySelector("fieldset");
  const direct = { run, draw, choose };
  const bridgeMode = () => allowed.includes(mode());
  let held = null;
  Object.assign(en, {
    pageMode: "Translate page, then ask",
    quoteMode: "Find quote, then translate",
    pageTip:
      "An English page and a Chinese question. Further questions reuse this translation. Inspect names and figures against the original.",
    quoteTip:
      "A Chinese question about an English page. Check the English quote before using the translation.",
    askChinese: "Answer in Chinese",
    writingBefore: "Translation used to answer",
    quoteBefore: "English passage selected",
    inspectOriginal: "English source",
    consult: "Read the original",
    marked: "Sections used for this answer",
    reuseTranslation: "Using the same translated page",
    boundary:
      "This shows the full sections that produced the selected marks. A section is not a word alignment.",
    checkOriginal:
      "An experimental reading. Check both stages before using the answer.",
    notComplete:
      "An intermediate section is empty or did not finish. Treat all output as incomplete.",
    missingIntermediate: "No intermediate glyphs were available.",
    startReading: "Selecting a passage…",
    pageCost: "First pass",
    answerCost: "Second pass",
    nextPage: "Write page",
    goQuestion: "Ask a question",
    further: "Ask again",
  });
  Object.assign(zh, {
    pageMode: "先译全文，再提问",
    quoteMode: "先找原句，再翻译",
    pageTip:
      "输入英文原文和中文问题。再次提问可沿用同一译文。请对照原文核实名称和数字。",
    quoteTip: "用中文提问，模型会先从英文原文中找出片段。请对照选段核实译文。",
    askChinese: "用中文作答",
    writingBefore: "作答所用的译文",
    quoteBefore: "选出的英文片段",
    inspectOriginal: "英文原文",
    consult: "核对原文",
    marked: "生成所选字形的章节",
    reuseTranslation: "沿用上次的译文",
    boundary: "高亮的是生成这些字形时读到的英文上下文，不能视为逐字对应。",
    checkOriginal: "此功能仍在试验中，请核实选段和译文。",
    notComplete: "中间有一节没有写完或输出为空，请勿依赖本次答案。",
    missingIntermediate: "中间步骤没有产生可用的字形。",
    startReading: "正在选择原文…",
    pageCost: "第一步",
    answerCost: "第二步",
    nextPage: "写出译文",
    goQuestion: "选择片段",
    further: "继续提问",
  });
  for (const key of allowed) {
    const label = tag("label"),
      input = tag("input"),
      caption = tag("span");
    input.type = "radio";
    input.name = "mode";
    input.value = key;
    caption.dataset.i = key + "Mode";
    label.append(input, caption);
    area.append(label);
    input.onchange = () => {
      reset();
      choose();
    };
  }
  const forget = () => {
    held = null;
  };
  for (const e of ["input", "change", "drop", "paste"])
    $("inputs").addEventListener(e, forget);
  for (const id of ["clear", "pRemove", "group", "visit", "reuse"])
    $(id).addEventListener("click", forget);
  choose = () => {
    if (!bridgeMode()) return direct.choose();
    $("ask").hidden = false;
    $("tip").textContent = t(mode() + "Tip");
    $("submit").textContent = t("askChinese");
  };
  function line(root, title, value, ranges) {
    const text = Array.from(value);
    const para = tag("p");
    para.lang = title === "inspectOriginal" ? "en" : "zh";
    let right = 0;
    for (const [a, b] of ranges) {
      if (a < right || a >= b || b > text.length) throw Error(t("broken"));
      para.append(
        document.createTextNode(text.slice(right, a).join("")),
        tag("mark", text.slice(a, b).join("")),
      );
      right = b;
    }
    para.append(document.createTextNode(text.slice(right).join("")));
    root.append(tag("h3", t(title)), para);
  }
  function contexts(first, second) {
    const { source_cells, parts } = first.trace.translation;
    const [a, b] = second.trace.bounds;
    const order = [];
    for (const part of parts) {
      const [lo, hi] = part.target_marks;
      if (Math.max(a, lo) >= Math.min(b, hi)) continue;
      const [i, j] = part.source_marks;
      order.push([source_cells[i], source_cells[j - 1] + 1]);
    }
    if (order.length === 0) throw Error(t("broken"));
    return order;
  }
  function display(result) {
    if (!result.order) return direct.draw(result);
    const { start, finish, trace, order, question } = result;
    const first = order === "page";
    drawBase(result);
    const lead = tag("section");
    lead.id = "linked";
    const msg = tag(
      "p",
      t(trace.complete ? "checkOriginal" : "notComplete"),
      trace.complete ? "note" : "warn",
    );
    if (!trace.complete || trace.unsupported) {
      $("status").textContent = t("attention");
      if (trace.unsupported)
        $("warnings").append(tag("p", t("unsupported"), "warn"));
    }
    if (trace.unknown)
      $("warnings").append(
        tag("p", t("unknown") + " · " + trace.unknown, "warn"),
      );
    $("warnings").prepend(msg);
    if (first)
      line(lead, "writingBefore", start.answer.text, [trace.selection]);
    else {
      lead.append(tag("h3", t("quoteBefore")), tag("p", start.answer.text));
    }
    const buttons = tag("div", null, "row");
    const keep = tag("button", t("save"), "line");
    keep.id = "saveMiddle";
    keep.onclick = () => save("intermediate.eqr", start.answer.packet);
    const next = tag("button", t("further"), "soft");
    next.id = "moreQuestions";
    next.onclick = () => {
      q.clear();
      reset();
      q.words.focus();
    };
    buttons.append(keep, next);
    lead.append(buttons);
    line(lead, "inspectOriginal", start.source.text, trace.range);
    if (first) lead.append(tag("p", t("boundary"), "note"));
    if (trace.reused) lead.append(tag("p", t("reuseTranslation"), "note"));
    meta(lead, [
      ["pageCost", trace.first_s.toFixed(2) + " s"],
      ["answerCost", finish.trace.seconds.toFixed(2) + " s"],
    ]);
    $("detail").prepend(lead);
    sheet(
      $("trace"),
      first ? "writingBefore" : "quoteBefore",
      "intermediate",
      start.answer,
      false,
      false,
    );
    if (first) $("live").hidden = true;
    if (!question) throw Error(t("broken"));
  }
  draw = display;
  async function request(op, page, query) {
    const response = await fetch("/read", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-EquiSymbol": document.querySelector("meta[name=local]").content,
      },
      body: JSON.stringify({ mode: op, p: page, q: query }),
    });
    if (!response.ok)
      throw Error(t(response.status === 409 ? "busy" : "restart"));
    const input = response.body
      .pipeThrough(new TextDecoderStream())
      .getReader();
    let buf = "",
      result = null,
      n = 0;
    for (;;) {
      const { value, done } = await input.read();
      if (done) break;
      buf += value;
      let at;
      while ((at = buf.indexOf("\n")) >= 0) {
        const row = JSON.parse(buf.substring(0, at));
        buf = buf.slice(at + 1);
        if (result) throw Error(t("broken"));
        if (row.event === "error") throw Error(row.message);
        if (row.event === "result") {
          result = row;
          continue;
        }
        if (row.event !== "glyph" || row.position !== n++ || op !== "translate")
          throw Error(t("broken"));
        $("status").textContent = t("writing") + " " + n;
        const tile = tag("img");
        tile.alt = "";
        tile.src = "data:image/png;base64," + row.png;
        $("trail").append(tile);
        $("trail").scrollTop = $("trail").scrollHeight;
        $("live").hidden = false;
      }
    }
    if (
      buf ||
      !result ||
      result.trace.operation !== op ||
      n !== (result.trace.translation?.glyphs ?? 0)
    )
      throw Error(t("broken"));
    if (!result.answer) throw Error(t("missingIntermediate"));
    return result;
  }
  run = async (event, edit = null) => {
    if (!bridgeMode() || edit) return direct.run(event, edit);
    if (busy) return;
    reset();
    seal(true);
    $("idle").hidden = true;
    if (matchMedia("(max-width:860px)").matches)
      $("result").scrollIntoView({ block: "start" });
    try {
      const order = mode(),
        first = order === "page";
      const input = p.build(),
        question = q.build();
      if (question.kind === "text" && !question.value.trim())
        throw Error(t("question") + "?");
      const reused =
        first && held?.kind === input.kind && held?.value === input.value;
      $("status").textContent = t(
        reused ? "reuseTranslation" : first ? "nextPage" : "startReading",
      );
      const start = reused
        ? held.stage
        : await request(
            first ? "translate" : "answer",
            input,
            first ? null : question,
          );
      if (first) held = { kind: input.kind, value: input.value, stage: start };
      $("status").textContent = t(first ? "goQuestion" : "writing");
      const finish = await request(
        first ? "answer" : "translate",
        { kind: "file", value: start.answer.packet },
        first ? question : null,
      );
      if (start.answer.packet !== finish.source.packet)
        throw Error(t("broken"));
      const selection = first ? finish : start,
        writer = first ? start : finish;
      const trace = {
        operation: order,
        seconds: (reused ? 0 : start.trace.seconds) + finish.trace.seconds,
        reused: !!reused,
        first_s: reused ? 0 : start.trace.seconds,
        complete: writer.trace.translation.complete,
        unknown: writer.trace.translation.unknown_english,
        unsupported: selection.trace.supported === false,
        input: start.source.sha,
        intermediate: start.answer.sha,
        output: finish.answer.sha,
        question: selection.question.sha,
        selection: selection.trace.bounds,
        range: first ? contexts(start, finish) : [selection.trace.bounds],
        first: start.trace,
        second: finish.trace,
      };
      last = {
        order,
        start,
        finish,
        trace,
        source: start.source,
        question: selection.question,
        answer: finish.answer,
      };
      draw(last);
    } catch (e) {
      last = null;
      failure(e);
    } finally {
      seal(false);
    }
  };
  $("submit").onclick = run;
  language();
})();
