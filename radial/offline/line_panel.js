// This closure lives next to drawInput. It holds just the current
// optical readings. Selecting another crop never changes the answer.
const scanPane = (() => {
  const view = $("scanMode"),
    panel = $("scanControls"),
    area = $("scanViews");
  let records = [],
    choices = [];
  function place(fragment, tag, name, label) {
    const node = document.createElement(tag);
    if (name) node.className = name;
    if (label) node.textContent = label;
    fragment.appendChild(node);
    return node;
  }
  function show() {
    const on =
      tab !== "draft" &&
      ((tab === "page" && $("question-file").files[0] && !$("whole").checked) ||
        $("source-file").files[0]);
    panel.hidden = !on;
    area.replaceChildren();
    if (!on) return;
    $("scanHint").textContent = {
      lines: tr(
        "Horizontal print. The model predicts a glyph for each cut and keeps line breaks.",
        "用于横排印刷文字。模型为每个切片预测字形，保留换行。",
      ),
      flat: tr(
        "Horizontal print. Join the measured lines without a separator.",
        "用于横排印刷文字。各行直接相连，不插入分隔符。",
      ),
      cuts: tr(
        "Feed the original pixels at the predicted positions. Keep line breaks.",
        "按预测位置保留原图像素及换行。",
      ),
      geometry: tr(
        "Cut by spacing alone. Try this for vertical writing or unusual forms.",
        "按字间距切分。竖排或特殊字形可试用此模式。",
      ),
    }[view.value];
    records.forEach(({ role, data, page }, j) => {
      const { route, hits, cells, bands } = data;
      const title =
        role === "q" ? tr("Question", "问题") : tr("Source", "原文");
      if (route !== "learned") {
        const text =
          route === "frame"
            ? tr("Saved glyphs", "原有字形")
            : tr("Spacing", "按间距切分");
        place(area, "p", "scanReport", [title, text, cells.length].join(" · "));
        return;
      }
      const n = hits.length;
      const count = bands.filter((b) => b.count > 0).length;
      const details = place(area, "details", "scanReport");
      const summary = place(details, "summary", "", "");
      summary.textContent = [
        title,
        tr(count + (count === 1 ? " line" : " lines"), count + " 行"),
        tr(n + (n === 1 ? " cut" : " cuts"), n + " 个切片"),
      ].join(" · ");
      const choice = (choices[j] ??= { i: 0, open: j === 0 });
      details.open = choice.open;
      details.ontoggle = () => {
        choice.open = details.open;
      };
      place(
        details,
        "small",
        "",
        tr("Original crop → input glyph", "原始切片 → 实际输入字形"),
      );
      // Scale only the on-screen overview. The reader and crop inspector use native pixels.
      let overlay = null;
      if (
        page.width <= 8192 &&
        page.height <= 8192 &&
        page.height <= page.width * 2
      ) {
        const sheet = place(details, "div", "scanSheet");
        const preview = canvas(page);
        preview.setAttribute(
          "aria-label",
          tr(
            "Original print. Select a mark to inspect it.",
            "原图。选择字形可查看切片。",
          ),
        );
        sheet.append(preview);
        overlay = place(sheet, "span");
        preview.addEventListener("click", (event) => {
          const rect = preview.getBoundingClientRect();
          const x = ((event.clientX - rect.left) * page.width) / rect.width;
          const y = ((event.clientY - rect.top) * page.height) / rect.height;
          let best = Infinity,
            index = 0;
          for (let k = 0; k < n; k++) {
            const [l, t, r, b] = hits[k].box;
            const d =
              Math.max(l - x, 0, x - r) ** 2 + Math.max(t - y, 0, y - b) ** 2;
            if (d < best) {
              best = d;
              index = k;
            }
          }
          slider.value = String(index + 1);
          select();
        });
      }
      const pair = place(details, "div", "scanPairs");
      const slider = place(details, "input");
      slider.type = "range";
      slider.min = "1";
      slider.max = String(n);
      slider.value = String(Math.min(n, choice.i + 1));
      slider.setAttribute(
        "aria-label",
        tr("Inspect crop", "查看切片") + " · " + title,
      );
      function select() {
        const k = +slider.value - 1,
          hit = hits[k],
          g = cells[hit.position];
        choice.i = k;
        const [l, t, r, b] = hit.box;
        if (overlay)
          Object.assign(overlay.style, {
            left: (100 * l) / page.width + "%",
            top: (100 * t) / page.height + "%",
            width: (100 * (r - l)) / page.width + "%",
            height: (100 * (b - t)) / page.height + "%",
          });
        let status =
          data.view === "cuts" || hit.slot === null
            ? tr("Raw", "原图")
            : hit.slot === 0
              ? tr("Space", "空格")
              : tr("Predicted", "预测");
        const a = canvas(hit.original),
          and = canvas(g);
        a.setAttribute("aria-label", tr("Original crop", "原始切片"));
        and.setAttribute("aria-label", tr("Input glyph", "实际输入字形"));
        pair.replaceChildren(a, and);
        place(
          pair,
          "span",
          "",
          k +
            1 +
            " / " +
            n +
            " · " +
            status +
            "\n" +
            l +
            ", " +
            t +
            " · " +
            (r - l) +
            " × " +
            (b - t) +
            " px",
        );
      }
      slider.oninput = select;
      select();
    });
  }
  function reset() {
    records = [];
    choices = [];
    show();
  }
  return {
    reset,
    show,
    set(values) {
      records = values ?? [];
      show();
    },
    async read(img, role, out) {
      const stamp = snapshot;
      const page = await PocketCamera.from(img);
      if (stamp !== snapshot)
        throw new DOMException("Stale picture", "AbortError");
      const data = await pen.scan(page, view.value);
      out.push({ role, data, page: data.route === "learned" ? page : null });
      return data.cells;
    },
  };
})();
