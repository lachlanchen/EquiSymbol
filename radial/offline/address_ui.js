// No reference boxes, transcription or answer dictionary enter the reader.
(async () => {
  "use strict";
  const $ = (id) => document.getElementById(id),
    url = new URL(location.href);
  const zh =
    url.searchParams.get("lang") === "zh" ||
    (!url.searchParams.has("lang") && /^zh/.test(navigator.language));
  const t = (s, z) => (zh ? z : s);
  const format = (n) => n.toLocaleString("en-US");
  const choose = (tag, s) => {
    const node = document.createElement(tag);
    node.textContent = s;
    return node;
  };
  const key = $("key"),
    paper = $("paper"),
    status = $("status"),
    exportBox = $("exports");
  const roles = ["first", "second"],
    colors = ["#148467", "#e47214"];
  document.documentElement.lang = zh ? "zh-CN" : "en";
  if (zh) {
    document.querySelectorAll("[data-zh]").forEach((node) => (node.textContent = node.dataset.zh));
    $("lang").textContent = "English";
    document.title = "在书页中找词条和日期 · EquiSymbol";
    key.setAttribute("aria-label", "输入查询词或编码");
    paper.setAttribute("aria-label", "原始书页和模型选择的字形");
  }
  $("lang").onclick = () => {
    url.searchParams.set("lang", t("zh", "en"));
    location.replace(url.href);
  };
  function note(msg, problem = false) {
    status.classList.toggle("error", problem);
    status.textContent = msg;
  }
  function error(e) {
    note(t("Could not read. ", "无法读取。") + e.message, true);
  }
  function save(blob, name) {
    const link = choose("a", "");
    link.href = URL.createObjectURL(blob);
    link.download = name;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 2500);
  }
  function put(buttons, text, fn) {
    const b = choose("button", text);
    b.type = "button";
    b.onclick = async () => {
      b.disabled = true;
      try {
        await fn();
      } catch (e) {
        error(e);
      } finally {
        b.disabled = false;
      }
    };
    buttons.append(b);
  }
  let lib,
    page,
    field,
    result,
    chosen,
    pendingKey = 0,
    seq = 0,
    imageKey = null;
  let ex = t("Reading list", "论文索引");
  const peek = (which) => t(["Heading", "Date"][which], ["词条", "日期"][which]);
  function offer(tag, title, cells, answer) {
    const row = choose("div", "");
    row.className = "downloads";
    row.append(
      choose("strong", title + (answer ? " · " + answer.position[0] + " + " + answer.position[1] : "")),
    );
    put(row, "PNG", async () => save(await lib.frame(cells), tag + ".png"));
    put(row, "HTML", async () =>
      save(new Blob([await lib.sheet(cells)], { type: "text/html" }), tag + ".html"),
    );
    if (answer) {
      put(row, "80 B", () => save(new Blob([answer.packet]), tag + ".bin"));
      if (cells.length <= 24)
        put(row, t("Ask", "再问"), () => {
          setImage(cells);
          predict();
        });
    }
    exportBox.append(row);
  }
  function paint() {
    if (!page) return;
    const g = paper.getContext("2d");
    if (paper.width !== page.surface.width || paper.height !== page.surface.height) {
      paper.width = page.surface.width;
      paper.height = page.surface.height;
    }
    g.clearRect(0, 0, paper.width, paper.height);
    g.drawImage(page.surface, 0, 0);
    const f = Math.max(1, paper.width / 700);
    function rectangle([l, b, r, d], color, pad, thick) {
      g.strokeStyle = color;
      g.lineWidth = thick;
      g.strokeRect(l - pad, b - pad, r - l + 2 * pad, d - b + 2 * pad);
    }
    if ($("boxes").checked) {
      for (const c of page.cells) if (c.bounds) rectangle(c.bounds, "#064c8c99", 0, 0.55 * f);
    }
    for (const [j, k] of roles.entries()) {
      const part = result?.[k];
      if (!part?.bounds) continue;
      const [l, y, r, d] = part.bounds;
      g.fillStyle = colors[j] + "30";
      g.fillRect(l - f, y - f, r - l + 2 * f, d - y + 2 * f);
      rectangle(part.bounds, colors[j], 2 * f, 2.1 * f);
      // Retain the actual selected region even when the answer is wrong.
    }
  }
  function clear() {
    $("prompt").replaceChildren();
    exportBox.replaceChildren();
    result = null;
    chosen = null;
    roles.forEach((key, j) => {
      const block = $(key),
        row = choose("div", "");
      row.className = "item";
      row.append(choose("strong", peek(j)));
      block.replaceChildren(row);
    });
    paint();
  }
  function keys() {
    if (imageKey) return imageKey;
    const style = $("face").value,
      v = key.value.trim(),
      mode = $("kind").value;
    return mode === "text" ? lib.keys(v, style) : lib.tokens(JSON.parse(v), mode, style);
  }
  function predict() {
    clear();
    if (!field) return;
    try {
      const query = keys();
      for (const cell of query) $("prompt").append(PocketInput.canvas(cell));
      const at = performance.now();
      result = field.ask(query);
      const elapsed = performance.now() - at;
      chosen = query;
      offer("key", t("Key", "提问"), query, null);
      let abstained = 0;
      for (const k of roles) {
        const o = result[k],
          b = $(k),
          title = b.firstElementChild;
        title.append(choose("span", t("Score ", "分数 ") + o.p.toPrecision(3)));
        const strip = choose("div", "");
        strip.className = "strip";
        if (o.position) {
          strip.append(PocketInput.canvas(PocketInput.strip(o.cells)));
          offer(k, peek(roles.indexOf(k)), o.cells, o);
        } else {
          strip.textContent = t("No selection", "未选择");
          abstained++;
        }
        b.append(strip);
      }
      note(
        t(
          ["Both selected", "One abstention", "Both declined"][abstained],
          ["两项均已选择", "一项留空", "两项均留空"][abstained],
        ) +
          " · " +
          query.length +
          t(" marks", " 个图块") +
          " · " +
          elapsed.toFixed(1) +
          " ms",
      );
      paint();
    } catch (e) {
      clear();
      error(e);
    }
  }
  function setImage(cells) {
    imageKey = cells;
    key.value = "";
    key.placeholder = t("Image key · type to replace", "已用图片提问，可直接输入替换");
  }
  function typed() {
    pendingKey++;
    imageKey = null;
    key.placeholder = t("Type a word", "输入查询词");
  }
  async function install(f, name) {
    const id = ++seq;
    pendingKey++;
    $("submit").disabled = true;
    note(t("Measuring the page…", "正在分析书页…"));
    field = null;
    page = null;
    clear();
    paper.width = paper.width;
    $("page-name").textContent = name;
    $("measured").textContent = "…";
    try {
      const start = performance.now(),
        p = await lib.file(f);
      if (id !== seq) return;
      if (!p.photo) {
        // A native frame or HTML sheet already carries the correct stream order.
        // Draw a contact sheet only for display; each model input remains unmodified.
        const c = PocketFrame.sheet(p.cells);
        const dx = Math.max(...p.cells.map((x) => x.width)) + 4,
          dy = Math.max(...p.cells.map((x) => x.height)) + 4;
        p.cells.forEach((v, j) => {
          const l = 6 + (j % 16) * dx,
            t = 6 + Math.floor(j / 16) * dy;
          v.bounds = [l, t, l + v.width, t + v.height];
        });
        p.photo = c;
      }
      field = lib.install(p.cells);
      const sec = performance.now() - start;
      page = { ...p, surface: PocketInput.canvas(p.photo) };

      $("measured").textContent =
        format(field.count) + t(" cuts", " 个图块") + " · " + sec.toFixed(0) + " ms";
      $("submit").disabled = false;
      predict();
    } catch (e) {
      $("measured").textContent = t("No page", "未载入");
      error(e);
    }
  }
  function input(id, handler) {
    const el = $(id);
    el.onchange = async () => {
      const f = el.files?.[0];
      el.value = "";
      if (f)
        try {
          await handler(f);
        } catch (e) {
          error(e);
        }
    };
  }
  try {
    lib = await AddressBook.open();
    $("size").textContent =
      "164,806 " +
      t("parameters", "参数") +
      " · " +
      format(lib.weightBytes) +
      t(" B of weights", " 字节权重");
    input("picture", (file) => install(file, file.name));
    input("query-image", async (f) => {
      clear();
      typed();
      key.value = "";
      const gen = ++pendingKey,
        r = await lib.file(f, "key");
      if (gen === pendingKey) {
        setImage(r.cells);
        predict();
      }
    });
    $("upload").onclick = () => $("picture").click();
    $("example").onclick = () => install(lib.page(), ex);
    $("use-image").onclick = () => $("query-image").click();
    $("boxes").onchange = paint;
    $("form").onsubmit = (e) => {
      e.preventDefault();
      predict();
    };
    key.oninput = () => {
      typed();
      clear();
      note(t("Press Find to run the new key.", "点击定位来读取新提问。"));
    };
    $("kind").onchange = () => {
      typed();
      clear();
      key.value = "";
      key.placeholder =
        $("kind").value === "text"
          ? t("Type a word", "输入查询词")
          : t("Enter a JSON array", "输入 JSON 数组");
      note(key.placeholder);
      key.focus();
    };
    $("face").onchange = () => {
      if (!imageKey && key.value) predict();
    };
    for (const b of $("presets").children)
      b.onclick = () => {
        typed();
        key.value = b.textContent;
        $("kind").value = "text";
        predict();
      };
    key.value = url.searchParams.get("key") || "prediction";
    await install(lib.page(), ex);
    // A copy for inspection, without access to the cached model field.
    window.ilmResult = () =>
      result ? structuredClone({ key: chosen, answer: result, size: field.count }) : null;
  } catch (e) {
    error(e);
  }
})();
