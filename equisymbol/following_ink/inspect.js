// Extend the shared bilingual desk without changing the tested reader or writer.
Object.assign(en, {
  ink: "Select a written mark",
  sub: "Read & Write · Studio",
  tTip: "The writer reads English glyphs, then writes a Chinese draft one mark at a time. Check it against your source.",
  generated: "Model",
  copiedShare: "Input",
  shown: "Selected mark",
  explained: "Where its score came from",
  inputTitle: "Strongest matching input cells",
  zeroMatch: "No input cell contributed to this mark.",
  disclaimer:
    "Shares explain this choice. They cannot tell you if the translation is correct.",
  markEdit: "Replace one glyph",
  again: "Write from here",
  hint: "Insert one different glyph and let the model continue from it.",
  priorRun: "Before your change",
  altered: "You replaced one glyph. The model wrote the rest.",
  untouched: "Return to first draft",
  invalidMark: "Choose one different glyph.",
  edited: "Your glyph",
  retain: "Save first draft",
  unsupported: "Weak evidence for this answer. Check the selected passage.",
  proposal: "Proposed reading",
  gallery: "Input cells counted from 1",
  noedit: "Select a mark in a new draft to try a replacement.",
  inputNote: "Unknown input marks remain in the original stream.",
});
Object.assign(zh, {
  ink: "点选写出的字形",
  sub: "读与写 · 工作台",
  tTip: "模型先读英文的字形，再逐字写出中文初稿。请对照原文核实。",
  generated: "模型",
  copiedShare: "原文",
  shown: "选中字形",
  explained: "该字形的分数来自哪里",
  inputTitle: "贡献最大的原文字形",
  zeroMatch: "该字形没有来自原文的分数。",
  disclaimer: "分数占比反映选字过程，无法判定译文是否正确。",
  markEdit: "换一个字形",
  again: "从这里续写",
  hint: "输入一个不同的字形，让模型从它继续写下去。",
  priorRun: "修改前",
  altered: "你替换了一个字形，其余字形由模型写出。",
  untouched: "恢复初稿",
  invalidMark: "请输入一个不同的字形。",
  edited: "你替换的字形",
  retain: "保存初稿",
  unsupported: "原文对这个答案的支持较弱。请核对选段。",
  gallery: "原文编号从 1 开始",
  noedit: "要再次替换字形，请先恢复初稿。",
  inputNote: "原始字形流保留了未识别的字形。",
});
function restoreFirst(result) {
  const stream = $("trail");
  stream.replaceChildren();
  for (const src of result.photos) {
    const el = tag("img");
    el.alt = "";
    el.src = src;
    stream.append(el);
  }
  last = result;
  draw(result);
}
const share = (x) =>
  x > 0 && x < 0.001 ? "<0.1%" : (100 * x).toFixed(1) + "%";
function explain(result) {
  const tr = result.trace.translation;
  const cells = tr.provenance;
  if (!cells.length) return;
  const field = tag("section", null, "origin");
  field.id = "origin";
  const tilebar = $("trail");
  const images = Array.from(tilebar.querySelectorAll("img"));
  if (images.length !== cells.length) throw Error(t("broken"));
  if (!result.photos) result.photos = images.map((x) => x.src);
  const authored = !!tr.edited;
  const buttons = cells.map((row, i) => {
    const b = tag("button");
    b.setAttribute("aria-label", t("shown") + " " + (i + 1));
    b.append(images[i]);
    b.classList.toggle("backed", row.source_share >= 0.5);
    b.onclick = () => select(i);
    return b;
  });
  tilebar.replaceChildren(...buttons);
  $("detail").prepend(field);
  if (authored) {
    $("warnings").append(tag("p", t("altered"), "warn"));
    $("status").textContent = t("attention");
    $("save").onclick = () =>
      save(
        "edited-" + result.answer.sha.slice(0, 10) + ".eqr",
        result.answer.packet,
      );
  }
  function select(i) {
    result.selected = i;
    buttons.forEach((b, j) => b.setAttribute("aria-pressed", String(j === i)));
    const z = cells[i],
      entered = z.proposed !== z.written;
    const heading = tag("div", null, "bar");
    const image = tag("img", null, "spot");
    image.src = images[i].src;
    image.alt = t("shown");
    heading.append(
      image,
      tag("h3", entered ? t("edited") : t("explained")),
      tag("span", i + 1 + " / " + cells.length),
    );
    field.replaceChildren(heading);
    if (!entered) {
      const bar = tag("div", null, "bar");
      const clamped = Math.max(0, Math.min(1, z.source_share));
      bar.append(
        tag("span", t("generated") + " " + share(1 - clamped)),
        tag("span", t("copiedShare") + " " + share(clamped)),
      );
      const gauge = tag("progress");
      gauge.max = 1;
      gauge.value = clamped;
      gauge.setAttribute("aria-label", t("copiedShare"));
      field.append(bar, gauge);
      if (z.source.length) {
        const row = tag("div", null, "row");
        row.setAttribute("aria-label", t("gallery"));
        const order = [...z.source].sort((a, b) => b[1] - a[1]).slice(0, 4);
        for (const [pos, mass] of order) {
          const original = tag("img"),
            pill = tag("div", null, "match");
          original.src = "data:image/png;base64," + result.matched[pos];
          original.alt = t("origin") + " " + (pos + 1);
          pill.append(
            original,
            tag("span", "#" + (pos + 1) + " · " + share(mass)),
          );
          row.append(pill);
        }
        field.append(tag("p", t("inputTitle"), "note"), row);
      } else field.append(tag("p", t("zeroMatch"), "note"));
      field.append(tag("p", t("disclaimer"), "note"));
    }
    if (!authored) {
      const row = tag("div", null, "row stepper");
      const code = tag("input");
      code.id = "swap";
      code.autocomplete = "off";
      code.spellcheck = false;
      code.maxLength = 2;
      code.setAttribute("aria-label", t("markEdit"));
      const msg = tag("span", t("hint"), "note"),
        replace = tag("button", t("again"), "soft");
      replace.id = "rewrite";
      code.onkeydown = (e) => {
        if (e.key === "Enter" && !e.isComposing && !e.ctrlKey && !e.metaKey) {
          e.preventDefault();
          replace.click();
        }
      };
      replace.onclick = async () => {
        if (busy) return;
        const value = [...code.value];
        if (value.length !== 1) {
          msg.textContent = t("invalidMark");
          code.focus();
          return;
        }
        const header = [i, value[0].codePointAt(0).toString(16), z.prefix].join(
          ".",
        );
        await run(null, { header, packet: result.source.packet });
        if (last && last.trace.intervened_at === i) {
          last.first = result;
          last.selected = i;
          draw(last);
        } else {
          const error = $("error").textContent || t("invalidMark");
          restoreFirst(result);
          $("warnings").append(tag("p", error, "warn"));
        }
      };
      row.append(code, replace);
      field.append(row, msg);
    } else if (result.first) {
      const before = result.first;
      field.append(
        tag("h3", t("priorRun")),
        tag("p", before.answer.text, "older"),
      );
      const row = tag("div", null, "row");
      const first = tag("button", t("untouched"), "soft");
      first.id = "undo";
      first.onclick = () => restoreFirst(before);
      row.append(first);
      button(row, t("retain"), () =>
        save(
          "draft-" + before.answer.sha.slice(0, 10) + ".eqr",
          before.answer.packet,
        ),
      );
      field.append(row);
    }
  }
  const best = cells.reduce(
    (best, r) => (r.source_share > cells[best].source_share ? r.index : best),
    0,
  );
  select(result.selected ?? best);
}
function draw(result) {
  drawBase(result);
  if (result.trace.supported === false) {
    $("status").textContent = t("attention");
    $("warnings").append(tag("p", t("unsupported"), "warn"));
  }
  if (result.trace.translation?.provenance && result.answer) explain(result);
}
