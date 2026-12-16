function readings(info) {
  const checks = $("checks");
  checks.replaceChildren();
  visible("checks", !!info?.review);
  if (!info?.review) return;
  const { requested, total } = info.review;
  const intro = element(
    "span",
    tr(
      "Rechecked " + requested + " uncertain marks. Changed " + total + ".",
      "复核了 " + requested + " 个疑难字形，改动了 " + total + " 个。",
    ),
  );
  checks.append(intro);
  if (!total) return;
  const changed = info.hits.filter((h) => !!h.firstPicture);
  const list = element("div", undefined, "decisions");
  // Preserve access to every changed site without constructing thousands of canvases.
  const pageSize = 9;
  const range = element("span", undefined, "mono");
  let offset = 0;
  const next = action(tr("More", "下一组"), () => {
    offset = offset + pageSize >= total ? 0 : offset + pageSize;
    fill();
  });
  const fill = () => {
    const visible = changed.slice(offset, offset + pageSize);
    const items = visible.map((h) => {
      const index = h.position;
      const b = action("", () => inspect(index, false), "second");
      b.append(
        canvas(h.firstPicture),
        element("span", "→"),
        canvas(info.cells[index]),
        element("span", String(index + 1)),
      );
      label(b, tr("Inspect change at mark ", "查看变动字形 ") + (index + 1));
      return b;
    });
    list.replaceChildren(...items);
    range.textContent =
      offset + 1 + "–" + (offset + visible.length) + " / " + total;
  };
  fill();
  checks.append(list);
  if (total > pageSize) checks.append(range, next);
  checks.append(
    element(
      "span",
      tr(
        "Green boxes mark changes. Select a pair to compare it with the original.",
        "绿色框标出了改动的位置，点选字形可对照原图。",
      ),
    ),
  );
}
