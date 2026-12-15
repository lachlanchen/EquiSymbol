function printView() {
  const mode = $("typeChoice");
  const allowed = new Set(["serif", "sans", "alternating"]);
  const preferred = params.get("face");
  mode.value = allowed.has(preferred) ? preferred : "alternating";
  mode.onchange = () => task(() => ask());
  $("saveReader").hidden = location.protocol !== "blob:" || window.parent === window;
  $("saveReader").onclick = () => parent.postMessage("equiform-paired-save", "*");
}
function printMarks(cells, r) {
  const changes = cells.map((g) => model.compare(g));
  const n = changes.filter(Boolean).length;
  const area = $("projectedMarks");
  const view = $("projection");
  const count = $("changes");
  view.hidden = !n;
  count.hidden = !cells.length;
  count.textContent = tr(
    "匹配时换字形 " + n + " / " + cells.length,
    n + " of " + cells.length + " cells normalized for reading",
  );
  if (!n) {
    area.replaceChildren();
    return;
  }
  const values = cells.map((g, i) => {
    const c = changes[i] || g;
    const x = place(c);
    x.title = tr("第 " + (i + 1) + " 个字形", "Glyph " + (i + 1));
    x.className =
      "opticalCell" + (changes[i] ? " matchedPrint" : "") + (r && i === r.position ? " focusPrint" : "");
    return x;
  });
  area.replaceChildren(...values);
}
