// Interpret the physically re-entered run boundaries from the server.
Object.assign(en, {
  sub: "Read & Write · Local 4B",
  ink: "Select a group of glyphs",
  tTip: "Write a Chinese draft from English print. Check names, numbers and claims against the source.",
  groupRun: "Writing decision",
  firstShare: "Total mass beginning with",
  disclaimer:
    "Numbers show local model choices. Verify the translation against your source.",
  altHint:
    "Select a different group or enter one glyph. The model will continue from the new ink.",
  again: "Continue writing",
  alt: "New glyph",
  invalid: "Enter one glyph.",
  feedback: "Your change",
  altered: "You replaced one group. The model wrote the rest.",
  unsupported: "Weak evidence for this answer. Check the passage.",
  priorRun: "First draft",
  revert: "Restore first draft",
  saved: "Save first draft",
  before: "Earlier decision",
  after: "Next decision",
  ending: "End",
  space: "Space",
  at: "Glyphs",
});
Object.assign(zh, {
  sub: "读与写 · 本地 4B",
  ink: "点选一组字形",
  tTip: "从英文印刷页写出中文初稿。请对照原文核实名称、数字和事实。",
  groupRun: "本步选字",
  firstShare: "所有选项中以这个字形开头的概率",
  disclaimer: "分数表示模型当时选用这一组字形的概率。请核对译文。",
  altHint: "点选另一组，或换成单个字形，模型会从新字形继续写。",
  again: "继续写",
  alt: "替换字形",
  invalid: "请输入单个字形。",
  feedback: "已替换",
  altered: "你替换了一组字形，其余部分由模型写出。",
  unsupported: "原文对这个答案的支持较弱。请核对选段。",
  priorRun: "初稿",
  revert: "恢复初稿",
  saved: "保存初稿",
  before: "上一步",
  after: "下一步",
  ending: "结束",
  space: "空格",
  at: "字形",
});
const fraction = (p) =>
  (p > 0 && p < 0.001 ? "<0.1" : (p * 100).toFixed(1)) + "%";
const visible = (s) =>
  s === "" ? t("ending") : s === " " ? t("space") : s.replaceAll(" ", "·");
function restoreDraft(result) {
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
function inspect(result) {
  const tr = result.trace.translation;
  const runs = tr.runs;
  if (!runs.length) return;
  const host = $("trail");
  const photos = Array.from(host.querySelectorAll("img"));
  if (!result.photos) result.photos = photos.map((x) => x.src);
  if (photos.length !== tr.glyphs) throw Error(t("broken"));
  const groups = runs.map((r, i) => {
    const btn = tag("button");
    btn.setAttribute(
      "aria-label",
      t("groupRun") + " " + (i + 1) + " · " + visible(r.reading),
    );
    if (r.written !== r.proposed) btn.dataset.changed = "yes";
    btn.append(...photos.slice(r.start, r.end));
    btn.onclick = () => show(i);
    return btn;
  });
  host.replaceChildren(...groups);
  const panel = tag("section", null, "inspector");
  panel.id = "runPanel";
  $("detail").prepend(panel);
  if (tr.edited) {
    $("warnings").append(tag("p", t("altered"), "warn"));
    $("status").textContent = t("attention");
    $("save").onclick = () =>
      save(
        "edited-" + result.answer.sha.slice(0, 10) + ".eqr",
        result.answer.packet,
      );
  }
  async function alter(i, s) {
    if (!s || busy || tr.edited) return;
    const code = Array.from(s, (c) => c.codePointAt(0).toString(16)).join("-");
    const header = [i, code, runs[i].prefix].join(".");
    await run(null, { header, packet: result.source.packet });
    if (last && last.trace.intervened_at === i) {
      last.first = result;
      last.selected = i;
      draw(last);
    } else {
      const msg = $("error").textContent || t("invalid");
      $("error").hidden = true;
      restoreDraft(result);
      $("warnings").append(tag("p", msg, "warn"));
    }
  }
  function show(i) {
    const data = runs[i];
    result.selected = i;
    groups.forEach((b, k) => b.setAttribute("aria-pressed", String(i === k)));
    const header = tag("div", null, "bar"),
      nav = tag("div", null, "nav");
    header.append(
      tag("h3", data.written !== data.proposed ? t("feedback") : t("groupRun")),
      tag("span", i + 1 + " / " + runs.length),
    );
    for (const [l, k, dir] of [
      ["‹", i - 1, "before"],
      ["›", i + 1, "after"],
    ]) {
      if (k < 0 || k >= runs.length) continue;
      const btn = tag("button", l, "line");
      btn.setAttribute("aria-label", t(dir));
      btn.onclick = () => {
        show(k);
        groups[k].scrollIntoView({ block: "nearest" });
      };
      nav.append(btn);
    }
    header.append(nav);
    panel.replaceChildren(header);
    const grid = tag("div", null, "choices");
    for (const v of data.choices) {
      const same = v.id === data.written;
      const b = tag("button", visible(v.run), same ? "actual" : "");
      b.append(tag("span", fraction(v.mass)));
      if (v.run && !same && !tr.edited) b.onclick = () => alter(i, v.run);
      else {
        b.setAttribute("aria-disabled", "true");
        b.tabIndex = -1;
      }
      grid.append(b);
    }
    const first = data.choices[0];
    panel.append(
      grid,
      tag(
        "p",
        t("firstShare") +
          " " +
          visible(Array.from(first.run)[0]) +
          " · " +
          fraction(first.first) +
          "  /  " +
          t("at") +
          " " +
          (data.start + 1) +
          "–" +
          data.end,
        "note",
      ),
    );
    panel.append(tag("p", t("disclaimer"), "note"));
    if (!tr.edited) {
      panel.append(tag("p", t("altHint")));
      const line = tag("div", null, "editbar"),
        code = tag("input"),
        submit = tag("button", t("again"), "soft");
      code.id = "newMark";
      submit.id = "replaceRun";
      code.placeholder = t("alt");
      code.setAttribute("aria-label", t("alt"));
      code.maxLength = 2;
      code.autocomplete = "off";
      const error = tag("p", null, "error");
      error.setAttribute("role", "status");
      submit.onclick = () => {
        if (Array.from(code.value).length !== 1) {
          error.textContent = t("invalid");
          code.focus();
          return;
        }
        alter(i, code.value);
      };
      code.onkeydown = (e) => {
        if (e.key === "Enter" && !e.isComposing && !e.ctrlKey && !e.metaKey) {
          e.preventDefault();
          submit.click();
        }
      };
      line.append(code, submit);
      panel.append(line, error);
    } else if (result.first) {
      const previous = result.first;
      panel.append(
        tag("h3", t("priorRun")),
        tag("p", previous.answer.text, "previous"),
      );
      const line = tag("div", null, "editbar");
      const undo = tag("button", t("revert"), "soft");
      undo.id = "undo";
      undo.onclick = () => restoreDraft(previous);
      line.append(undo);
      button(line, t("saved"), () =>
        save(
          "draft-" + previous.answer.sha.slice(0, 10) + ".eqr",
          previous.answer.packet,
        ),
      );
      panel.append(line);
    }
  }
  const first = runs.findIndex((x) => x.end - x.start > 1);
  show(result.selected ?? Math.max(0, first));
}
function draw(result) {
  drawBase(result);
  if (result.trace.supported === false) {
    $("status").textContent = t("attention");
    $("warnings").append(tag("p", t("unsupported"), "warn"));
  }
  if (result.trace.translation && result.answer) inspect(result);
}
