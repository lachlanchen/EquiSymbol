(async () => {
  "use strict";
  const $ = (id) => document.getElementById(id),
    all = (q) => Array.from(document.querySelectorAll(q));
  const params = new URLSearchParams(location.search);
  let english = params.get("lang") === "en";
  const tr = (a, b) => (english ? b : a);
  const labels = ["甲骨文", "金文", "春秋文字", "战国文字", "小篆", "隶书"],
    names = ["Oracle bone", "Bronze", "Spring & Autumn", "Warring States", "Small seal", "Clerical"];
  const P = PocketInput,
    F = PocketFrame,
    reader = ChronicleReader;
  const ui = {
    cells: [],
    base: [],
    tab: "ask",
    photo: null,
    active: -1,
    answer: null,
    issue: false,
    results: [],
    step: 0,
    source: "",
    busy: false,
  };
  let model, pack, pageRoom;
  const label = (i) => tr(labels[i], names[i]);
  const num = (n) => String(n).padStart(2, "0");
  const text = (id, t) => {
    $(id).textContent = t;
  };
  const put = (id, ...items) => $(id).replaceChildren(...items);
  const off = (id, v = true) => {
    $(id).hidden = !!v;
  };
  const node = (tag, s = "", cls = "") => {
    const x = document.createElement(tag);
    x.textContent = s;
    if (cls) x.className = cls;
    return x;
  };
  const small = (s) => node("p", s, "note");
  const hex = (a) => Array.from(a, (x) => x.toString(16).padStart(2, "0")).join("");
  function save(data, filename, type = "application/octet-stream") {
    const blob = data instanceof Blob ? data : new Blob([data], { type });
    const link = $("savedFile");
    if (link.href) {
      const old = link.href;
      setTimeout(() => URL.revokeObjectURL(old), 60000);
    }
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    link.textContent = filename;
    off("downloadBar", false);
    link.click();
    // The exact save payload is also available to local consumers and tests.
    document.dispatchEvent(
      new CustomEvent("equiform-export", { detail: Object.freeze({ blob, filename }) }),
    );
  }
  function message(s, problem = false) {
    text("status", s);
    $("status").classList.toggle("error", problem);
  }
  function status() {
    if (!model) return;
    if (pack.preview)
      return message(
        tr("排版预览 · 仅查看图册，尚未载入模型", "Layout preview · Catalogue only, model unavailable"),
      );
    let result = ui.answer;
    const separate = ui.cells.filter((g) => g.external).length;
    if (result) {
      const extra = separate ? tr(" · 系统字形 " + separate, " · " + separate + " system font") : "";
      message(
        tr(
          ui.cells.length + " 个字形 · " + result.elapsed.toFixed(1) + " 毫秒",
          ui.cells.length +
            (ui.cells.length === 1 ? " cell · " : " cells · ") +
            result.elapsed.toFixed(1) +
            " ms",
        ) + extra,
      );
    } else message(tr("准备就绪，可重读改过的字形流。", "Ready to read the edited stream."));
  }
  function applyLanguage() {
    document.documentElement.lang = english ? "en" : "zh-Hans";
    all("[data-en]").forEach((el) => {
      if (!("local" in el.dataset)) el.dataset.local = el.textContent;
      el.textContent = tr(el.dataset.local, el.dataset.en);
    });
    document.title = tr("字形册 · EquiSymbol", "Form atlas · EquiSymbol");
    text("language", tr("EN", "中文"));
    pageRoom?.language();
    $("search").placeholder = tr("字、拼音或英文释义", "Character, pinyin or English gloss");
    $("q").placeholder = tr("输入一个汉字或问题", "Type a Chinese character or question");
    if (pack?.archive) {
      const suffix = tr("本机馆藏", "Local archive");
      document.title += " · " + suffix;
      text("editionType", suffix);
      text("plateLegend", tr("本机馆藏 · 原书索引", "Local archive · indexed plates"));
      off("privateNotice", false);
      text(
        "privateNotice",
        tr(
          "本机资料，不公开传播。图版取自 EVOBC、汉字源和 OBIMD。",
          "Private collection. Keep this file local. The plates come from EVOBC, Hanziyuan and OBIMD.",
        ),
      );
      off("publicSource");
      all("[data-extra]").forEach((e) => (e.hidden = false));
      text(
        "drawingNotes",
        tr(
          "图版来自本机保存的 32 或 64 像素黑白字形。点击可查来源记录。分期沿用资料库标注，单个字形不能证明年代或语源。同一字的全部写法可能远多于所示例图。",
          "Each 32 or 64 pixel monochrome plate has a local source record. Period and script names follow that collection. An isolated drawing cannot establish a date, ancestry or full range of forms.",
        ),
      );
      text(
        "directReading",
        tr(
          "像素完全一致时另列出处。相似候选供比对，没有为本机扩展图集校准识别阈值。",
          "Exact digital matches have a separate attribution. Neighbour scores are suggestions. There is no calibrated threshold for this larger collection.",
        ),
      );
      text(
        "limits",
        pack.preview
          ? tr("排版预览", "Layout preview")
          : tr(
              "这版沿用公开版的提问模型，改用了本机图册。选字和顺序都可能出错。19 个字目没有可用的印刷字形，依然可以查阅图片。",
              "The question model is shared with the public edition. Subject and order can be wrong. Nineteen entries without a printed heading remain available for browsing.",
            ),
      );
    } else if (pack) {
      const c = pack.criteria;
      text(
        "limits",
        pack.preview
          ? tr("当前版本只作界面检查。", "This build is a layout check.")
          : tr(
              "在固定评测里，模型" +
                (c.primary ? "通过" : "未通过") +
                "中英文选字和顺序的联合要求。" +
                "训练目标是选择图版，不能据此推断它掌握了历史或日常问答。",
              "In the bilingual evaluation the system " +
                (c.primary ? "met" : "missed") +
                " the overall criterion for locating a character and returning its illustrations in order. The reader was trained to select plates. Historical reasoning and general dialogue require separate tests.",
            ),
      );
    }
  }
  function lock(v) {
    ui.busy = v;
    $("read").disabled = v || !model || !!pack?.preview;
    $("again").disabled = $("read").disabled;
    $("catalogue").disabled = v || !model;
    $("openPage").disabled = v || !model;
    $("read").setAttribute("aria-busy", String(v));
  }
  function problem(e) {
    message((e instanceof Error ? e.message : String(e)) || tr("请检查输入", "Check the input"), true);
    $("empty").className = "note";
    if (!model)
      text(
        "empty",
        tr(
          "未能载入数据。请使用支持 WebAssembly 的新版浏览器。",
          "Reader unavailable. Use a current browser with WebAssembly.",
        ),
      );
  }
  async function task(f) {
    if (ui.busy) return;
    lock(true);
    try {
      await f();
    } catch (e) {
      problem(e);
    } finally {
      lock(false);
    }
  }
  function act(label, action, style) {
    const x = node("button", label, style);
    x.type = "button";
    x.onclick = () => task(action);
    return x;
  }
  function action(id, f) {
    $(id).onclick = () => task(f);
  }
  function show(id) {
    if (!$(id).open) $(id).showModal();
    $(id).scrollTop = 0;
  }
  function closeAll() {
    all("dialog[open]")
      .reverse()
      .forEach((x) => x.close());
  }
  function count() {
    const n = Array.from($("q").value).length;
    text("length", n + " / 320");
    $("q").classList.toggle("short", n < 6);
  }
  function codeText() {
    const s = $("q").value;
    if (!model || !s) return;
    let enc = $("format").value;
    const data =
      enc === "native"
        ? model.codec.encode(s)
        : enc === "bytes"
          ? Array.from(s, (x) => btoa(String.fromCharCode(...new TextEncoder().encode(x))))
          : Array.from(new TextEncoder().encode(s));
    text("codes", "");
    $("codes").value = JSON.stringify(data);
  }
  function tab(type) {
    for (const b of all("[data-tab]")) {
      const ok = b.dataset.tab === type;
      b.setAttribute("aria-pressed", String(ok));
      off(b.dataset.tab, !ok);
    }
    ui.tab = type;
    if ($("status").classList.contains("error")) status();
    text(
      "verb",
      tr(
        type === "photo" ? "从图片读取" : type === "write" ? "读手写字形" : "读字形",
        type === "photo" ? "Read image" : type === "write" ? "Read drawing" : "Read the glyphs",
      ),
    );
    if (type === "ids" && !$("codes").value) codeText();
    if (type === "ids" || type === "ask") count();
    if (type === "ask" && matchMedia("(pointer:fine)").matches) $("q").focus({ preventScroll: true });
    else if (type === "ids") $("codes").focus();
  }
  function place(cell, cls) {
    const im = P.canvas(cell);
    im.setAttribute("aria-hidden", "true");
    if (cls) im.className = cls;
    return im;
  }
  function graphic(label, cell, fn, cls = "cell") {
    const x = act("", fn, cls);
    x.append(place(cell));
    x.title = label;
    x.setAttribute("aria-label", label);
    return x;
  }
  const real = (k) => model.refs[k];
  const titleOf = (r) =>
    pack.font.absent.includes(r.head) ? "U+" + r.head.codePointAt(0).toString(16).toUpperCase() : r.head;
  const stamp = (r) =>
    titleOf(r) +
    "   " +
    [r.pron, ...r.names.filter((t) => !pack.font.absent.includes(t))].filter(Boolean).join("  ·  ");
  function infoForGlyph(g) {
    if (!g) return null;
    return {
      width: g.width,
      height: g.height,
      rgba: g.rgba.length,
      code: g.label ? P.project([g], model.codec) : null,
    };
  }
  async function openPicture(k, g, title) {
    text("detailTitle", title);
    const d = $("detail");
    d.replaceChildren(place(g));
    const tools = node("div", "", "tools");
    if (k !== null && pack.archive) {
      const a = real(k);
      d.append(
        node("p", a.collection, "credit"),
        small(a.record.map(String).join(" · ")),
        small(a.side + " × " + a.side + " px · " + tr("本机图片", "local image")),
      );
      tools.append(
        act(tr("保存图形", "Save plate"), () =>
          save(model.raw(k), a.collection + "-" + a.bit_sha256.slice(0, 12) + ".png", "image/png"),
        ),
      );
    } else if (k !== null) {
      const a = real(k);
      const page = node("a", a.file);
      page.href = a.page;
      page.target = "_blank";
      page.rel = "noopener noreferrer";
      const credit = node("p", "", "credit");
      credit.append(page);
      d.append(
        credit,
        small((a.creator || "Wikimedia Commons") + " · " + a.license),
        small(a.timestamp.slice(0, 10) + " · 128 × 128"),
      );
      tools.append(
        act(tr("下载原图", "Save plate"), () =>
          save(model.raw(k), a.file.slice(5, -4) + ".png", "image/png"),
        ),
      );
    } else {
      d.append(small(g.width + " × " + g.height + " px"));
      tools.append(act("PNG", async () => save(await F.png(g), "mark.png")));
    }
    tools.append(
      act(
        tr("用这幅图重读", "Read this mark"),
        async () => {
          closeAll();
          await begin([{ width: g.width, height: g.height, rgba: g.rgba }], "reentry");
        },
        "strong",
      ),
    );
    d.append(tools);
    show("details");
  }
  async function entry(i) {
    const rec = model.rows[i];
    text("detailTitle", stamp(rec));
    const box = node("div", "", "largeImages"),
      details = $("detail");
    details.replaceChildren(
      small(tr("本条目全部收录 · 手动查阅", "All available forms · manual lookup")),
      node("p", rec.meaning, "credit"),
      box,
    );
    for (let j = 0; j < 6; j++) {
      const key = rec.fields[j];
      if (key === null) continue;
      const g = await model.draw(key);
      const f = graphic(label(j), g, () => openPicture(key, g, label(j)), "");
      f.append(node("span", label(j)));
      box.append(f);
    }
    const bar = node("div", "", "tools");
    bar.append(
      act(
        tr("用此字提问", "Ask about this character"),
        async () => {
          closeAll();
          await ask(rec.head);
        },
        "strong",
      ),
    );
    if (!pack.font.absent.includes(rec.head)) details.append(bar);
    show("details");
  }
  function norm(s) {
    return s.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "").trim();
  }
  function heading(i) {
    const r = model.rows[i];
    if (!pack.font.absent.includes(r.head))
      return graphic(stamp(r), model.convert(r.head)[0], () => entry(i), "");
    const b = act("", () => entry(i));
    b.append(node("span", titleOf(r), "noFont"));
    b.title = stamp(r);
    return b;
  }
  function catalogue(refresh = true) {
    if (refresh) {
      const t = norm($("search").value),
        stage = +$("stage").value;
      ui.results = model.rows.flatMap((s, i) =>
        (stage < 0 || s.fields[stage] !== null) &&
        (!t || norm([s.head, titleOf(s), ...s.names, s.meaning, s.pron].join(" ")).includes(t))
          ? [i]
          : [],
      );
      ui.step = 0;
      put("list");
    }
    text(
      "total",
      tr(
        "共 " + ui.results.length + " 个字目，点击查看原图。",
        ui.results.length + " entries. Choose one to inspect the drawings.",
      ),
    );
    for (const i of ui.results.slice(ui.step, ui.step + 60)) {
      const r = model.rows[i];
      const f = heading(i);
      f.append(node("small", r.pron));
      $("list").append(f);
    }
    ui.step += 60;
    off("more", ui.step >= ui.results.length);
  }
  function ticket(info, rank) {
    const k = info.ref,
      j = info.stage;
    const tile =
      k === null ? node("div", "", "plate") : act("", () => openPicture(k, info.image, label(j)), "plate");
    const panel = node("div", "", "figCanvas");
    if (k !== null) panel.append(place(info.image));
    else panel.append(node("span", tr("本版缺图", "No plate"), "unavailable"));
    const tags = node("div", "", "legend");
    tags.append(node("b", label(j)), node("small", tr(names[j], labels[j])));
    tile.append(panel, tags, node("span", num(rank + 1), "figNo"));
    if (k !== null) tile.setAttribute("aria-label", label(j) + " · " + tr("查看出处", "View source"));
    return tile;
  }
  function candidates(group) {
    const element = $("neighbors");
    off("neighbors", !group);
    element.replaceChildren();
    if (!group) return;
    const pieces = node("div", "", "possibles");
    const t = pack.archive
      ? tr("仅供比对", "Uncalibrated gallery")
      : group.passes
        ? tr("超过相似度阈值", "Above the similarity threshold")
        : tr("未过相似度阈值", "Below the similarity threshold");
    element.append(
      node("strong", tr("相近的字形", "Visual neighbours")),
      pieces,
      small(
        t +
          tr(
            "。候选仅供比对。数值为余弦相似度，不能当作识别概率。",
            ". Inspect the alternatives. Scores are cosine similarities, not probabilities.",
          ),
      ),
    );
    for (const item of group.candidates) {
      const f = heading(item.row);
      f.append(node("small", item.score.toFixed(3)));
      pieces.append(f);
    }
  }
  function plate(r) {
    const i = r.row,
      isEntry = i !== null,
      b = isEntry ? model.rows[i] : null;
    off("empty");
    off("answer", false);
    text("ordinal", b ? String(i + 1).padStart(4, "0") + " / " + model.rows.length : "—");
    text(
      "entryTag",
      r.manual
        ? tr("图册浏览 · 排版预览", "Catalogue · layout preview")
        : r.fromWire
          ? tr("重放地址", "Address replay")
          : tr("模型读图", "Visual reading"),
    );
    put("titleMark", place(r.reply[0]));
    text("reading", b ? b.pron || b.head : tr("未匹配字目", "No matching heading"));
    text(
      "spelling",
      b ? [b.head, ...b.names.filter((t) => !pack.font.absent.includes(t))].join("  ·  ") : "",
    );
    text("definition", b ? b.meaning : "");
    text(
      "attribution",
      b && b.meaning ? tr("注音与释义取自 Unihan 17", "Reading and definition from Unihan 17") : "",
    );
    const set = r.items;
    const seq = $("figures");
    seq.style.setProperty("--n", String(Math.min(set.length || 1, 3)));
    seq.replaceChildren(...set.map(ticket));
    text(
      "notice",
      !b
        ? tr(
            "保留模型选中的字形。它与本册的印刷字头没有逐像素对应。",
            "The chosen glyph is preserved. Its pixels have no exact match among this edition’s printed headings.",
          )
        : set.length === 0
          ? tr("模型发出了停止信号，未选取任何图版。", "The reader stopped before choosing a plate.")
          : set.some((t) => t.ref === null)
            ? tr(
                "空位表示本版没有收录相应图形。",
                "An empty position means this edition lacks that plate.",
              )
            : "",
    );
    off("explore", !isEntry);
    off("plateLegend", !set.some((s) => s.ref !== null));
    const exact = r.exactPlate;
    off("provenance", !exact);
    if (exact) {
      const a = exact.row,
        rec = model.rows[a];
      put(
        "provenance",
        node("strong", tr("原图核对一致", "Exact digital plate")),
        node("p", stamp(rec) + " · " + label(exact.stage)),
        small(rec.meaning),
        act(tr("本字的所有图形", "View this entry"), () => entry(a), "strong"),
        act(
          tr("查看出处", "Source"),
          () => openPicture(exact.ref, r.reply[0], label(exact.stage)),
          "under",
        ),
      );
    }
    candidates(r.neighbors);
    off("plateFooter", !isEntry);
  }
  function wire(r) {
    const v = r.location,
      packets = hex(r.wire);
    text("packet", packets.match(/../g).join(" "));
    const n = r.plan.map(label).concat(tr("停止", "stop")).join(" → ");
    text(
      "wireNote",
      tr("第 " + (r.position + 1) + " 个字形 · ", "Cell " + (r.position + 1) + " · ") +
        n +
        tr(
          "。46 字节只描述同一问题与图册里的位置。",
          ". These 46 bytes locate fields in a shared question and catalogue.",
        ),
    );
    const meter = $("meter");
    meter.replaceChildren();
    off("meter", !v);
    if (v) {
      const p = FormEngine.distribution(v).map(Math.exp);
      const high = Math.max(...p);
      p.forEach((value, i) => {
        const bar = node("i", "", r.position === i ? "max" : "");
        bar.title = "#" + (i + 1) + " · " + (value * 100).toFixed(2) + "%";
        bar.style.height = 3 + (95 * value) / high + "%";
        meter.append(bar);
      });
      text(
        "meterLabel",
        tr("模型在各输入位置分配的相对权重", "Relative weight of each question position"),
      );
    } else text("meterLabel", tr("地址校正位数 ", "Corrected bits ") + r.errors.join(" / "));
  }
  function controls() {
    const i = ui.active,
      n = ui.cells.length;
    off("cellTools", !n);
    for (const name of ["index", "earlier", "later", "sub", "remove"]) off(name, i < 0);
    off("restore", ui.source !== "edited");
    text("index", i < 0 ? "" : i + 1 + " / " + n);
    $("earlier").disabled = i < 1;
    $("later").disabled = i < 0 || i >= n - 1;
    $("remove").disabled = n === 1;
    const frags = Array.from($("questionMarks").children);
    frags.forEach((x, j) => {
      x.classList.toggle("set", i === j);
      x.setAttribute("aria-pressed", String(i === j));
    });
  }
  function stream() {
    const r = ui.answer;
    off("streamPanel", !ui.cells.length || !!pack.preview);
    put(
      "questionMarks",
      ...ui.cells.map((g, j) =>
        graphic(
          "#" + (j + 1),
          g,
          () => {
            ui.active = ui.active === j ? -1 : j;
            controls();
          },
          "cell" + (r && j === r.position ? " predicted" : ""),
        ),
      ),
    );
    controls();
    all("[data-save]").forEach((e) => (e.disabled = !r));
    for (const id of ["outputRow", "inspect"]) off(id, !r);
    if (!r) return;
    const answer = $("replyMarks");
    answer.replaceChildren(
      graphic(tr("原字形", "Original glyph"), r.reply[0], () =>
        openPicture(null, r.reply[0], tr("原字形", "Original glyph")),
      ),
    );
    for (const it of r.items) {
      answer.append(
        graphic(
          label(it.stage),
          reader.body(model.headers[it.stage]),
          () => openPicture(null, reader.body(model.headers[it.stage]), label(it.stage)),
          "cell field",
        ),
      );
      if (it.ref !== null)
        answer.append(
          graphic(
            label(it.stage),
            it.image,
            () => openPicture(it.ref, it.image, label(it.stage)),
            "cell large",
          ),
        );
    }
    wire(r);
    text("outTokens", "");
    $("toTokens").disabled = !r.reply[0].label;
  }
  function trace() {
    const r = ui.answer;
    return {
      schema: "equiform/1",
      edition: pack.archive ? "private" : "commons",
      pins: pack.pins,
      source: ui.source,
      input: ui.cells.map(infoForGlyph),
      position: r.position,
      zero_based: true,
      page: r.row,
      order: r.plan,
      fields: r.items.map((t) => ({
        field: labels[t.stage],
        source: t.ref === null ? null : real(t.ref),
      })),
      heading: r.row === null ? null : model.rows[r.row].head,
      stop: true,
      exact_plate: r.exactPlate
        ? { ...r.exactPlate, head: model.rows[r.exactPlate.row].head, source: real(r.exactPlate.ref) }
        : null,
      channel: { hex: hex(r.wire), corrected: r.errors },
      inspection: r.fromWire
        ? null
        : { location: r.location, logits: Array.from(r.logits), early: r.early },
      alternatives: r.neighbors
        ? r.neighbors.candidates.map((x) => ({ ...x, head: model.rows[x.row].head }))
        : [],
      output: r.reply.map(infoForGlyph),
    };
  }
  function edited() {
    ui.answer = null;
    ui.source = "edited";
    stream();
    off("empty", false);
    off("answer");
    text(
      "empty",
      tr(
        "已修改字形，点击「重读字形流」。",
        "The input has changed. Read this stream to make a new selection.",
      ),
    );
    text("entryTag", tr("等待重读", "Ready to read"));
    text("ordinal", "");
    status();
  }
  function move(direction) {
    const a = ui.active,
      b = a + direction;
    if (a < 0 || b < 0 || b >= ui.cells.length) return;
    [ui.cells[a], ui.cells[b]] = [ui.cells[b], ui.cells[a]];
    ui.active = b;
    edited();
  }
  function anon(g) {
    return { width: g.width, height: g.height, rgba: g.rgba };
  }
  async function run() {
    if (!ui.cells.length || pack.preview) return;
    const output = await model.answer(ui.cells.map(anon));
    // Only after both decisions may we rejoin the original labelled cell.
    output.reply[0] = ui.cells[output.position];
    ui.answer = output;
    ui.active = -1;
    stream();
    plate(output);
    status();
  }
  async function browsePreview(s) {
    const i = model.find(s[0]);
    const items = [];
    if (i !== null)
      for (const [stage, ref] of model.rows[i].fields.entries())
        if (ref !== null) items.push({ stage, ref, image: await model.draw(ref) });
    plate({ manual: true, row: i, items, reply: s });
    status();
  }
  async function begin(arr, source, selected = null) {
    off("returnPage", !["passage", "passage-mark"].includes(source));
    if (!arr.length || arr.length > 320)
      throw Error(
        tr("每次输入 1–320 个字形，请裁短图片。", "Please use 1–320 glyphs. Crop a shorter sample."),
      );
    ui.base = arr.slice();
    ui.cells = arr.slice();
    ui.source = source;
    ui.active = -1;
    ui.answer = null;
    if (source !== "photo") off("cuts");
    if (pack.preview) return browsePreview(arr);
    if (selected) {
      ui.answer = selected;
      stream();
      plate(selected);
      status();
      return;
    }
    stream();
    await run();
  }
  async function ask(s) {
    if (typeof s === "string") {
      $("codes").value = "";
      $("q").value = s;
      count();
    }
    tab("ask");
    await begin(model.convert($("q").value), "text");
  }
  function overlay(src, results) {
    const out = $("inputPreview"),
      factor = Math.min(1, 900 / src.width, 600 / src.height);
    out.width = Math.max(1, Math.round(src.width * factor));
    out.height = Math.max(1, Math.round(src.height * factor));
    const ctx = out.getContext("2d");
    ctx.drawImage(place(src), 0, 0, out.width, out.height);
    ctx.strokeStyle = "#c34932";
    ctx.lineWidth = 1.75;
    for (const cell of results.cells)
      if (cell.bounds) ctx.strokeRect(...cell.bounds.map((v) => v * factor));
    text(
      "cutInfo",
      tr("自动切分 ", "Image · ") +
        results.cells.length +
        tr(" 格", " cells") +
        (results.cells.some((g) => g.reduced)
          ? tr(" · 视图缩至 128 像素内", " · resized to at most 128 px")
          : ""),
    );
    off("cuts", false);
  }
  async function usePhoto() {
    if (!ui.photo) {
      $("imageFile").click();
      return;
    }
    const f = ui.photo;
    if (f.name?.toLowerCase().endsWith(".html") || f.type === "text/html") {
      const marks = await PocketSheet.read(f);
      return begin(marks, "carrier");
    }
    const src = await PocketCamera.from(f);
    const result =
      $("scope").value === "auto" && (await model.identify(src))
        ? { cells: [src], route: "digital" }
        : model.photograph(src, $("scope").value);
    overlay(src, result);
    await begin(result.cells, "photo");
  }
  async function importSource(f) {
    if (!f) return;
    ui.photo = f;
    tab("photo");
    await usePhoto();
  }
  function pad() {
    const cv = $("pad"),
      ctx = cv.getContext("2d");
    let drawing = null,
      lines = [];
    function clear() {
      ctx.fillStyle = "white";
      ctx.fillRect(0, 0, 384, 384);
      ctx.lineCap = ctx.lineJoin = "round";
      ctx.strokeStyle = "black";
      ctx.fillStyle = "black";
    }
    function draw(points) {
      ctx.beginPath();
      ctx.arc(points[0].x, points[0].y, points[0].size / 2, 0, Math.PI * 2);
      ctx.fill();
      for (let i = 1; i < points.length; i++) {
        ctx.beginPath();
        ctx.moveTo(points[i - 1].x, points[i - 1].y);
        ctx.lineTo(points[i].x, points[i].y);
        ctx.lineWidth = points[i].size;
        ctx.stroke();
      }
    }
    function point(e) {
      const r = cv.getBoundingClientRect();
      return {
        x: ((e.clientX - r.left) * 384) / r.width,
        y: ((e.clientY - r.top) * 384) / r.height,
        size: e.pointerType === "pen" ? Math.min(31, 9 + e.pressure * 23) : 15,
      };
    }
    clear();
    cv.onpointerdown = (e) => {
      if (drawing !== null || ui.busy) return;
      cv.setPointerCapture(e.pointerId);
      drawing = e.pointerId;
      const line = [point(e)];
      lines.push(line);
      draw(line);
    };
    cv.onpointermove = (e) => {
      if (e.pointerId !== drawing) return;
      const line = lines[lines.length - 1];
      line.push(point(e));
      draw(line.slice(-2));
    };
    cv.onlostpointercapture = (e) => {
      if (drawing === e.pointerId) drawing = null;
    };
    $("clear").onclick = () => {
      lines = [];
      drawing = null;
      clear();
    };
    $("undo").onclick = () => {
      lines.pop();
      drawing = null;
      clear();
      lines.forEach(draw);
    };
    return () => {
      if (!lines.length) throw Error(tr("请先写一个字形。", "Draw a mark first."));
      return PocketCamera.resize(P.image(cv));
    };
  }
  const drawing = pad();
  async function submit() {
    if (ui.tab === "photo") return usePhoto();
    if (ui.tab === "write") return begin([drawing()], "drawing");
    if (ui.tab === "ids") {
      const s = model.codec.read(JSON.parse($("codes").value), $("format").value);
      return begin(model.convert(s.text), "tokens");
    }
    return ask();
  }
  function onFile(id, handler) {
    const file = $(id);
    file.onchange = () => {
      const f = file.files[0];
      file.value = "";
      if (f) task(() => handler(f));
    };
  }
  function listen() {
    for (const b of all("[data-tab]")) b.onclick = () => task(() => tab(b.dataset.tab));
    for (const b of all("[data-close]")) b.onclick = () => b.closest("dialog").close();
    for (const d of all("dialog"))
      d.addEventListener("click", (e) => {
        if (e.target !== d) return;
        const r = d.getBoundingClientRect();
        if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
          d.close();
      });
    for (const t of Array.from("馬水魚日車鳥山")) {
      const b = act(t, () => ask(t));
      $("swatches").append(b);
    }
    $("q").oninput = () => {
      count();
      $("codes").value = "";
    };
    for (const k of ["q", "codes"])
      $(k).onkeydown = (e) => {
        if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
          e.preventDefault();
          task(submit);
        }
      };
    $("format").onchange = () => task(codeText);
    for (const t of ["search", "stage"]) $(t).oninput = () => catalogue();
    action("pair", () => ask($("pair").querySelector("span").textContent));
    action("language", () => {
      english = !english;
      applyLanguage();
      status();
      if (ui.answer) {
        stream();
        plate(ui.answer);
      } else if (pack.preview) return browsePreview(ui.cells);
    });
    action("read", submit);
    action("fromText", codeText);
    action("about", () => show("info"));
    action("catalogue", () => {
      catalogue();
      show("browse");
    });
    action("more", () => catalogue(false));
    action("explore", () => entry(ui.answer?.row ?? model.find(ui.cells[0])));
    action("again", run);
    action("earlier", () => move(-1));
    action("later", () => move(1));
    action("sub", () => $("cellFile").click());
    action("remove", () => {
      if (ui.active >= 0 && ui.cells.length > 1) {
        ui.cells.splice(ui.active, 1);
        ui.active = Math.min(ui.active, ui.cells.length - 1);
        edited();
      }
    });
    action("restore", () => {
      ui.cells = ui.base.slice();
      ui.active = -1;
      edited();
    });
    action("inputSheet", async () => save(await PocketSheet.sheet(ui.cells), "ask.html", "text/html"));
    action("upload", () => $("imageFile").click());
    onFile("imageFile", importSource);
    onFile("cellFile", async (f) => {
      if (ui.active < 0) return;
      ui.cells[ui.active] = PocketCamera.resize(await PocketCamera.from(f));
      edited();
    });
    $("scope").onchange = () =>
      task(() => {
        if (ui.photo) return usePhoto();
      });
    for (const kind of ["dragenter", "dragover"])
      document.addEventListener(kind, (e) => {
        e.preventDefault();
        document.body.classList.add("drag");
      });
    document.addEventListener("dragleave", (e) => {
      if (e.relatedTarget === null) document.body.classList.remove("drag");
    });
    document.addEventListener("drop", (e) => {
      e.preventDefault();
      document.body.classList.remove("drag");
      const f = e.dataTransfer.files[0];
      if (f && !document.querySelector("dialog[open]")) task(() => importSource(f));
    });
    document.addEventListener("paste", (e) => {
      const f = e.clipboardData?.files?.[0];
      if (!f || document.querySelector("dialog[open]")) return;
      e.preventDefault();
      task(() => importSource(f));
    });
    for (const b of all("[data-save]"))
      b.onclick = () =>
        task(async () => {
          const r = ui.answer;
          if (!r) return;
          const which = b.dataset.save;
          if (which === "zip")
            save(await FormExport.save(ui.cells, r.reply, trace(), r.wire), "EquiSymbol.zip");
          if (which === "sheet") save(await PocketSheet.sheet(r.reply), "glyphs.html", "text/html");
          if (which === "frame")
            save(await F.png(F.sheet(r.reply, Math.min(14, r.reply.length))), "glyphs.png");
          if (which === "metadata")
            save(JSON.stringify(trace(), null, 2) + "\n", "selection.json", "application/json");
        });
    action("wireDownload", () => save(ui.answer.wire, "address.bin"));
    action("sendBack", () => begin(ui.answer.reply.map(anon), "reentry"));
    action("toTokens", () => {
      const p = P.project([ui.answer.reply[0]], model.codec);
      text("outTokens", p ? JSON.stringify(p) : "∅");
    });
    action("replay", () => $("wireFile").click());
    onFile("wireFile", async (f) => {
      if (f.size !== 46) throw Error(tr("地址文件需要 46 字节。", "Expected a 46-byte address."));
      const start = performance.now();
      const r = await model.deliver(ui.cells, new Uint8Array(await f.arrayBuffer()));
      r.fromWire = true;
      r.elapsed = performance.now() - start;
      ui.answer = r;
      stream();
      plate(r);
      status();
    });
  }
  try {
    lock(true);
    applyLanguage();
    pack = JSON.parse($("pack").textContent);
    $("pack").remove();
    const preload = params.get("q");
    if (preload && Array.from(preload).length <= 320) $("q").value = preload;
    if (pack.preview) document.title = "PRIVATE PREVIEW / " + document.title;
    text("noticeText", pack.notice);
    text("receipts", JSON.stringify(pack.pins, null, 2));
    text("pHash", pack.passage_sha256 || "");
    model = await reader.restore(pack);
    $("counts").getElementsByTagName("b")[0].textContent = model.rows.length.toLocaleString("en-US");
    $("counts").getElementsByTagName("b")[1].textContent = model.refs.length.toLocaleString("en-US");
    if (pack.passage && !pack.preview) {
      pageRoom = PassageRoom.attach({
        model,
        bundle: pack.passage,
        tr,
        task,
        save,
        adopt: async (arr, focus, manual) => {
          $("q").value = "";
          $("codes").value = "";
          tab("ask");
          await begin(arr, manual ? "passage-mark" : "passage", focus);
        },
      });
    }
    applyLanguage();
    count();
    listen();
    ui.busy = false;
    document.body.dataset.ready = "true";
    await task(() => begin(model.convert($("q").value), "text"));
    if (params.get("mode") === "page" && pageRoom) pageRoom.open();
  } catch (e) {
    problem(e);
  }
})();
