// Single-page study controls for the local reader. No text is sent to a service.
{
  const tools = $("composer").querySelector(".tools");
  const type = make("button", tools, "", tr("Type a page", "输入书页"));
  type.id = "typePage";
  $("addPage").after(type);
  const sheet = make("dialog", document.body, "paper-entry");
  sheet.setAttribute("aria-labelledby", "paperTitle");
  const header = make(
    "h2",
    sheet,
    "",
    tr("A page for the reader", "提供一页文字"),
  );
  header.id = "paperTitle";
  make(
    "p",
    sheet,
    "stats",
    tr(
      "Write or paste a passage. The reader sees it printed on a page. Ask your question in the main box.",
      "输入或粘贴一段文字。模型看到的是排版后的书页。请在主输入框提问。",
    ),
  );
  const entry = make("textarea", sheet);
  entry.id = "pageText";
  entry.setAttribute("aria-labelledby", header.id);
  entry.maxLength = 8192;
  entry.rows = 8;
  const line = make("div", sheet, "chips");
  const cancel = make("button", line, "", tr("Cancel", "取消"));
  const ok = make("button", line, "primary", tr("Attach page", "放入书页"));
  ok.id = "usePageText";
  ok.disabled = true;
  type.onclick = () => {
    if (!busy) {
      sheet.showModal();
      entry.focus();
    }
  };
  entry.oninput = () => {
    ok.disabled = !entry.value.trim() || busy;
  };
  cancel.onclick = () => sheet.close();
  ok.onclick = () => {
    if (busy || !entry.value.trim()) return;
    attach(
      "page",
      { kind: "text", value: entry.value },
      tr("Typed passage", "输入的文字"),
    );
    entry.value = "";
    ok.disabled = true;
    sheet.close();
    promptBox.focus();
  };
  const originalReset = reset;
  reset = async function (...args) {
    if (!busy) {
      sheet.close();
      entry.value = "";
      ok.disabled = true;
    }
    return originalReset(...args);
  };
  $("reset").onclick = reset;
  function follow(t, trail) {
    const pane = details(
      t.response,
      tr("Where the reader looked", "模型阅读的位置"),
    );
    pane.classList.add("sight-trail");
    pane.open = true;
    t.response.querySelector(":scope > .actions")?.before(pane);
    const bar = make("div", pane, "steps");
    const prior = make("button", bar, "", "←");
    prior.setAttribute("aria-label", tr("Previous step", "上一步"));
    const label = make("output", bar);
    const slider = make("input", bar);
    slider.type = "range";
    slider.min = 0;
    slider.max = trail.labels.length - 1;
    slider.value = 0;
    slider.setAttribute("aria-label", tr("Visual decision", "视觉生成步骤"));
    const next = make("button", bar, "", "→");
    next.setAttribute("aria-label", tr("Next step", "下一步"));
    const stage = make("canvas", pane);
    stage.setAttribute("role", "img");
    const note = make("div", pane, "stats");
    const context = stage.getContext("2d");
    const img = new Image();
    const [rows, cols] = trail.grid;
    const values = new DataView(
      Uint8Array.from(atob(trail.weights), (x) => x.charCodeAt(0)).buffer,
    );
    function paint() {
      const step = Number(slider.value),
        word = trail.labels[step];
      const k = step * rows * cols;
      let peak = 0;
      for (let i = 0; i < rows * cols; i++)
        peak = Math.max(peak, values.getFloat32(4 * (k + i), true));
      const name = word === null ? tr("End", "结束") : JSON.stringify(word);
      label.textContent =
        step + 1 + " / " + trail.labels.length + "  ·  " + name;
      note.textContent =
        tr("Strongest cell", "最高权重单元") +
        "  " +
        (100 * peak).toFixed(1) +
        "%" +
        tr(
          " of this attention layer. It can point to the wrong place.",
          "（本层注意力占比）。模型有时会看错位置。",
        );
      stage.setAttribute(
        "aria-label",
        label.textContent + " · " + note.textContent,
      );
      prior.disabled = step === 0;
      next.disabled = step === trail.labels.length - 1;
      if (!img.naturalWidth) return;
      const w = stage.width,
        h = stage.height;
      context.drawImage(img, 0, 0, w, h);
      for (let i = 0; i < rows * cols; i++) {
        const p = values.getFloat32(4 * (k + i), true);
        if (p < peak * 0.04) continue;
        const x = i % cols,
          y = Math.floor(i / cols);
        context.fillStyle =
          "rgba(242,172,54," + 0.42 * Math.sqrt(p / peak) + ")";
        context.fillRect((x * w) / cols, (y * h) / rows, w / cols, h / rows);
      }
      const [x, y, r, b] = trail.boxes[step];
      const u = w / trail.size[0],
        v = h / trail.size[1];
      context.lineWidth = Math.max(2, w / 400);
      context.strokeStyle = "#126157";
      context.strokeRect(u * x, v * y, (r - x) * u, (b - y) * v);
    }
    prior.onclick = () => {
      slider.stepDown();
      paint();
    };
    next.onclick = () => {
      slider.stepUp();
      paint();
    };
    slider.oninput = paint;
    img.onload = () => {
      stage.width = img.naturalWidth;
      stage.height = img.naturalHeight;
      paint();
    };
    img.src = "data:image/png;base64," + trail.preview;
    paint();
    const controls = make("div", pane, "actions");
    const pad = make("select", controls);
    pad.setAttribute(
      "aria-label",
      tr("Include neighboring cells", "包含周围单元"),
    );
    for (const [i, name] of [
      tr("One cell", "单个区域"),
      tr("With neighbors", "周围一圈"),
      tr("Two rings", "周围两圈"),
    ].entries()) {
      make("option", pad, "", name).value = i;
    }
    const cut = async () =>
      (
        await call("cut", {
          digest: trail.digest,
          step: Number(slider.value),
          pad: Number(pad.value),
        })
      ).input;
    addAction(controls, tr("Save region · EQG", "保存该区域 · EQG"), async () =>
      archive("region", await cut()),
    );
    addAction(
      controls,
      tr("Use region as page", "用该区域作书页"),
      async () => {
        const part = await cut();
        attach("page", part, tr("Original page region", "原始书页区域"));
        promptBox.focus();
      },
    );
  }
  const originalFinish = finish;
  finish = function (t, result) {
    originalFinish(t, result);
    if (result.answer.trail) follow(t, result.answer.trail);
  };
}
