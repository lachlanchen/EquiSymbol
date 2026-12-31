// The two PNGs are layouts of the same verified packet. No transcript
// or web font participates in the display or in recovering the answer.
const paragraph = (() => {
  const ink = el("ink");
  const bar = make("div");
  bar.id = "paragraph-tools";
  bar.hidden = true;
  ink.after(bar);
  let current = null;
  let grid = false;
  function show(r, original) {
    bar.replaceChildren();
    bar.hidden = true;
    ink.classList.remove("reading");
    if (r !== current) {
      current = r;
      grid = false;
    }
    const large = r.paragraphs?.[14];
    if (!large || !r.blobs[large]) return;
    const small = r.paragraphs?.[8];
    const block = make("picture");
    if (small && r.blobs[small]) {
      const variant = make("source");
      variant.media = "(max-width: 525px)";
      variant.srcset = imageURL(r.blobs[small]);
      block.append(variant);
    }
    const result = make("img");
    result.alt = L("Original answer marks", "回答的原始字形");
    result.src = imageURL(r.blobs[large]);
    block.append(result);
    const toggle = make("button");
    toggle.id = "paragraph-grid";
    toggle.type = "button";
    const save = make("a");
    save.id = "paragraph-save";
    save.download = "EquiSymbol-paragraph.png";
    save.href = result.src;
    save.append(
      icon("down"),
      make("span", L("Save paragraph PNG", "保存段落 PNG")),
    );
    save.title = L(
      "Reopen this file here as a page or question.",
      "可将此文件重新作为原文或问题打开。",
    );
    function view() {
      toggle.textContent = grid
        ? L("Show paragraph", "显示段落")
        : L("Show grid", "逐格显示");
      ink.classList.toggle("reading", !grid);
      ink.replaceChildren(grid ? original : block);
    }
    toggle.onclick = () => {
      grid = !grid;
      view();
    };
    view();
    bar.append(toggle, save);
    bar.hidden = false;
  }
  function describe(r) {
    const n = Object.values(r.reopened || {}).reduce((x, y) => x + y, 0);
    if (n)
      el("notes").textContent += L(
        " · Restored " + n + " marks from PNG",
        " · 已从 PNG 恢复 " + n + " 个字形",
      );
  }
  function clear() {
    current = null;
    grid = false;
    bar.replaceChildren();
    bar.hidden = true;
    ink.classList.remove("reading");
  }
  return { show, describe, clear };
})();
