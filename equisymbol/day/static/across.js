const across = (() => {
  const wrap = make("section"),
    caption = make("div", undefined, "section-heading second");
  const heading = make("h2"),
    other = make("div"),
    rail = make("div");
  wrap.id = "second-panel";
  wrap.hidden = true;
  other.id = "second-source";
  caption.append(heading);
  wrap.append(caption, other);
  el("paper").after(wrap);
  rail.id = "two-stops";
  rail.hidden = true;
  rail.setAttribute("aria-live", "polite");
  el("result").prepend(rail);
  const second = pad(other.id, 4096);
  let complete = null;
  function clear() {
    complete = null;
    rail.replaceChildren();
    rail.hidden = true;
  }
  function sync(ready, running) {
    const enabled = ready && model() === "across";
    wrap.hidden = !enabled;
    second.disable(!enabled || running);
    if (!enabled) return;
    heading.textContent = L("Page 2", "第二页");
    el("passage").querySelector("span").textContent = L("Page 1", "第一页");
    page.edit.setAttribute("aria-label", L("Page 1", "第一页"));
    second.edit.setAttribute("aria-label", heading.textContent);
    for (const k of ["try", "example", "next"]) el(k).hidden = true;
    el("waiting").querySelector("h3").textContent = L(
      "One question, two readings",
      "一个问题，读两页",
    );
    el("waiting").querySelector("p").textContent = L(
      "Give both passages in order. Check the first answer and the final answer separately.",
      "请按顺序给出两段原文。读完后可以分别核对两次回答。",
    );
  }
  function prepare(data) {
    if (data.reader !== "across") return true;
    if (second.pending()) {
      warn("renderFirst");
      return false;
    }
    if (!second.data().data.trim()) {
      warn("missing");
      return false;
    }
    data.second = second.data();
    return true;
  }
  async function verify(r, key) {
    if (key !== "across") return;
    const h = r.handoff;
    if (h?.status === "sent") {
      if (!r.earlier || h.steps !== 2) throw Error("digest");
      await validate(r.earlier, key);
      const a = r.earlier.strips;
      if (
        a.answer?.packet !== h.strip ||
        a.question.packet !== h.question ||
        r.strips.question.packet !== h.submitted ||
        h.start !== 0 ||
        h.stop !== a.answer.marks ||
        h.length !== r.strips.question.marks ||
        h.length !== a.answer.marks + a.question.marks + 1
      )
        throw Error("digest");
      if (page.src()?.pdf) r.earlier.document = page.src().pdf;
      if (second.src()?.pdf) r.document = second.src().pdf;
    } else {
      if (
        h?.steps !== 1 ||
        r.earlier ||
        !["declined", "full"].includes(h.status) ||
        (h.status === "declined") !== !r.strips.answer
      )
        throw Error("digest");
      if (page.src()?.pdf) r.document = page.src().pdf;
    }
  }
  function present(r) {
    if (r.reader !== "across") {
      clear();
      return;
    }
    if (r.handoff) complete = r;
    const first = complete.earlier || complete,
      h = complete.handoff;
    const a = first.strips.answer;
    rail.hidden = false;
    const switcher = make("div"),
      note = make("p", undefined, "fine");
    rail.replaceChildren(switcher, note);
    const choices = [first];
    if (h.status === "sent") choices.push(complete);
    choices.forEach((item, i) => {
      const btn = make("button");
      btn.type = "button";
      btn.id = i ? "second-reply" : "first-reply";
      btn.setAttribute("aria-pressed", String(r === item));
      const stem = i
        ? L("2 · Final", "2 · 最终回答")
        : L("1 · First", "1 · 首次回答");
      btn.append(make("span", stem));
      const ink = item.strips.answer;
      if (ink) {
        const image = make("img");
        image.src = imageURL(item.blobs[ink.png]);
        image.alt = ink.text || stem;
        btn.append(image);
      } else btn.append(make("span", t("declined")));
      btn.onclick = () => {
        if (r !== item) {
          show(item, false);
          el(btn.id).focus();
        }
      };
      switcher.append(btn);
    });
    note.textContent =
      h.status === "sent"
        ? L(
            "Page 2 received the first " +
              a.marks +
              " marks, a space and your question. Inspect either reply.",
            "第二页的输入是首次回答的 " +
              a.marks +
              " 个字形、一个空格和原问题。点选任一回答查看依据。",
          )
        : h.status === "full"
          ? L(
              "First reply only. The combined question exceeds 256 marks.",
              "仅显示首次回答。拼接后的问题超过 256 个字形。",
            )
          : L(
              "The reader declined on page 1. It did not read page 2.",
              "模型在第一页弃答，未继续读第二页。",
            );
  }
  return { clear, sync, prepare, verify, present, second };
})();
