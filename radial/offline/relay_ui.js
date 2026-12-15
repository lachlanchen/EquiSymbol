// UI for the frozen passage head. No spelling travels across the relay.
const PassageRoom = (() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const node = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  };
  function attach({ model, bundle, tr, task, save, adopt }) {
    const room = $("pageRoom"),
      stage = $("pMap");
    let service = null,
      last = null,
      origin = null,
      active = 0;
    let columns = 24,
      edge = 26;
    const cache = new WeakMap();
    function canvas(g) {
      if (!cache.has(g)) cache.set(g, PocketInput.canvas(g));
      return cache.get(g);
    }
    function say(s, error = false) {
      $("pMessage").classList.toggle("p-error", error);
      $("pMessage").textContent = s;
    }
    function invoke(fn) {
      return task(async () => {
        room.setAttribute("aria-busy", "true");
        for (const e of room.querySelectorAll("textarea")) e.readOnly = true;
        try {
          await fn();
        } catch (e) {
          say(e.message || String(e), true);
        } finally {
          for (const e of room.querySelectorAll("textarea")) e.readOnly = false;
          room.setAttribute("aria-busy", "false");
        }
      });
    }
    function on(id, f) {
      $(id).onclick = () => invoke(f);
    }
    function clear() {
      last = null;
      stage.replaceChildren();
      $("pResult").hidden = true;
      $("pDownload").hidden = true;
      say("");
    }
    function input(id, chinese, english, rows) {
      const host = node("div", "p-field");
      const top = node("div", "p-line");
      const label = node("label", null, chinese);
      label.htmlFor = id;
      label.dataset.en = english;
      const formats = node("select");
      formats.id = id + "Mode";
      formats.setAttribute("aria-label", english + " format");
      for (const [key, zh, en] of [
        ["plain", "文字", "Text"],
        ["native", "词元编号", "Token IDs"],
        ["utf8", "字节", "UTF-8"],
      ]) {
        const o = node("option", null, zh);
        o.dataset.en = en;
        o.value = key;
        formats.append(o);
      }
      const pick = node("button", "p-load", "图片或字形流");
      pick.id = id + "Upload";
      pick.dataset.en = "Picture or sheet";
      const file = node("input");
      file.hidden = true;
      file.type = "file";
      file.id = id + "File";
      file.accept = "image/png,image/jpeg,image/webp,text/html,.html";
      const field = node("textarea");
      field.rows = rows;
      field.spellcheck = false;
      field.id = id;
      field.maxLength = 131072;
      const view = node("div", "p-preview"),
        rail = node("div", "p-line"),
        tag = node("span", "note");
      view.hidden = true;
      const undo = node("button", null, "退回文字");
      undo.dataset.en = "Back to text";
      undo.id = id + "Undo";
      rail.append(tag, undo);
      const raw = node("div", "p-pictures");
      view.append(raw, rail);
      const footer = node("span", "p-count");
      top.append(label, formats, pick);
      host.append(top, field, view, footer, file);
      $("pEditor").append(host);
      let stream = null,
        kind = "plain",
        lane = null;
      function fallback() {
        stream = null;
        lane = null;
        view.hidden = true;
        field.hidden = formats.disabled = false;
        file.value = "";
        count();
      }
      function count() {
        footer.textContent = stream
          ? ""
          : kind === "plain"
            ? String(Array.from(field.value).length)
            : "JSON";
      }
      async function load(f) {
        if (!f) return;
        let v;
        if (f.name?.toLowerCase().endsWith(".html") || f.type === "text/html") {
          v = { route: "sheet", cells: await PocketSheet.read(f) };
        } else {
          const photo = await PocketCamera.from(f);
          try {
            v = model.photograph(photo, "auto");
          } catch (e) {
            // An empty proposal has no address. Preserve any successful proposal,
            // and try the existing projection camera only if there were no cuts.
            if (e.message !== "No legible run detected") throw e;
            const alternate = model.photograph(photo, "plain");
            v = { ...alternate, route: "projection / " + alternate.route };
          }
        }
        if (!v.cells.length || v.cells.length > (rows === 1 ? 576 : 8192))
          throw Error(tr("请核对图片长度", "Check image length"));
        clear();
        stream = v.cells.map(PassageRelay.strip);
        lane = v.route;
        field.hidden = formats.disabled = true;
        view.hidden = false;
        raw.replaceChildren(...stream.slice(0, 100).map(PocketInput.canvas));
        tag.textContent =
          lane +
          " · " +
          stream.length +
          (stream.length > 100 ? tr("（预览前 100 格）", " (first 100 shown)") : "");
        count();
      }
      const decode = (mode, v) => (mode === "plain" ? v : model.codec.read(JSON.parse(v), mode).text);
      const set = (value) => {
        clear();
        formats.value = kind = "plain";
        field.value = value;
        fallback();
      };
      function get() {
        if (stream) return stream;
        const cells = model.passage(decode(kind, field.value));
        if (rows === 1 && cells.length > 576)
          throw Error(tr("问题最多 576 格", "Use at most 576 question glyphs"));
        return cells;
      }
      function language() {
        field.placeholder =
          rows === 1
            ? tr("想从文章里找什么？", "What do you want to find?")
            : tr(
                "输入原文，或拖入横排、竖排的文字图片",
                "Paste text, or drop a picture of printed lines or columns",
              );
        if (stream)
          tag.textContent =
            lane +
            " · " +
            stream.length +
            (stream.length > 100 ? tr("（预览前 100 格）", " (first 100 shown)") : "");
      }
      formats.onchange = () => {
        const want = formats.value;
        formats.value = kind;
        invoke(() => {
          if (want === kind) return;
          const s = field.value ? decode(kind, field.value) : "";
          const bytes = want === "utf8" ? Array.from(new TextEncoder().encode(s)) : null;
          if (bytes && bytes.length > 16384)
            throw Error(tr("该编码超过 16,384 字节。", "Encoding exceeds 16,384 bytes."));
          const rendered = s && want !== "plain" ? JSON.stringify(bytes || model.codec.encode(s)) : s;
          if (rendered && decode(want, rendered) !== s) throw Error("Token readback failed");
          field.value = rendered;
          formats.value = kind = want;
          count();
          clear();
        });
      };
      pick.onclick = () => file.click();
      file.onchange = () => {
        const f = file.files[0];
        file.value = "";
        invoke(() => load(f));
      };
      undo.onclick = () =>
        invoke(() => {
          clear();
          fallback();
          field.focus();
        });
      field.oninput = () => {
        clear();
        count();
      };
      field.onkeydown = (e) => {
        if (e.key === "Enter" && !e.shiftKey && !e.isComposing && (rows === 1 || e.metaKey || e.ctrlKey)) {
          e.preventDefault();
          invoke(submit);
        }
      };
      const accept = (e, f) => {
        if (!f) return;
        e.preventDefault();
        e.stopPropagation();
        document.body.classList.remove("drag");
        invoke(() => load(f));
      };
      host.addEventListener("paste", (e) => accept(e, e.clipboardData?.files[0]));
      host.addEventListener("drop", (e) => accept(e, e.dataTransfer.files[0]));
      return { set, get, language, load, field };
    }
    const q = input("pQuestion", "问题", "Question", 1),
      page = input("pPage", "原文", "Passage", 3);
    function example(en) {
      q.set(en ? "What did Tom write on the board?" : "小明在纸上写了哪个字？");
      page.set(
        en
          ? "Tom wrote 水 on the board. Lee wrote 山 on the board."
          : "小明在纸上写了水。小红在纸上写了山。",
      );
    }
    function language() {
      q.language();
      page.language();
      if (last) captions();
      if (origin)
        $("pageOrigin").textContent = tr(
          "回到原文 · 第 " + origin + " 格",
          "Return to passage · Cell " + origin,
        );
    }
    function open() {
      if (!room.open) room.showModal();
      if (last) draw();
      else if (matchMedia("(pointer:fine)").matches) q.field.focus({ preventScroll: true });
    }
    function putCell(g, idx, cls) {
      const b = node("button", cls);
      const title = tr("查阅原文第 " + (idx + 1) + " 格", "Inspect cell " + (idx + 1));
      b.title = title;
      b.setAttribute("aria-label", title);
      b.onclick = () => invoke(() => inspect(idx));
      b.append(PocketInput.canvas(g));
      return b;
    }
    async function send(sequence, focus, index, manual = false) {
      origin = index + 1;
      await adopt(sequence.map(PassageRelay.strip), focus, manual);
      language();
    }
    function follow() {
      room.close();
      $("folio").scrollIntoView({ block: "nearest" });
      $("returnPage").focus({ preventScroll: true });
    }
    async function inspect(i) {
      const z = last;
      if (!z || i >= z.value.page.length || i < 0) return;
      const sequence = [z.value.page[i]];
      const focus = await model.answer(sequence);
      if (z !== last) return;
      await send(sequence, focus, i, true);
      follow();
    }
    function captions() {
      const { value: v, project } = last;
      const d = v.decision;
      const x = v.offset + 1,
        stop = d.start + d.length;
      $("pFocus").textContent =
        v.focus.row != null
          ? tr("看字形 · ", "See forms · ") + model.rows[v.focus.row].head
          : tr("查看第 " + x + " 格", "Inspect cell " + x);
      $("pScore").textContent = [
        tr("片段概率 ", "Span mass ") + (d.probability * 100).toFixed(2) + "%",
        v.total_ms.toFixed(1) + " ms",
      ].join(" · ");
      $("pPosition").textContent =
        (d.start + 1 === stop ? stop : d.start + 1 + "–" + stop) +
        " / " +
        v.page.length +
        "   ·   " +
        d.intervals.toLocaleString("en-US") +
        tr(" 个片段", " spans") +
        "   ·   " +
        d.views.length +
        tr(" 个视窗", d.views.length === 1 ? " view" : " views");
      $("pBack").textContent = project
        ? tr("原字回读 ", "Source text ") + project.text + "   ·   " + JSON.stringify(project.ids)
        : tr(
            "所选图片没有文字标签，保留原始字形。",
            "This selection has no text labels. Its original pictures are retained.",
          );
    }
    function chart() {
      const { decision: d } = last.value;
      const chart = node("canvas");
      chart.width = 1600;
      chart.height = 60;
      const c = chart.getContext("2d"),
        w = chart.width / d.positions.length;
      let peak = 0;
      for (const v of d.positions) peak = Math.max(peak, v);
      for (let i = 0; i < d.positions.length; i++) {
        const h = Math.max(1, (58 * d.positions[i]) / peak);
        c.fillStyle = "#568677";
        c.fillRect(Math.floor(w * i), 59 - h, Math.max(1, Math.floor(w * 0.88)), h);
      }
      c.fillStyle = "#a53924";
      c.fillRect(Math.floor(w * d.start), 0, Math.max(3, w * 0.88), 60);
      $("pChart").replaceChildren(chart);
    }
    function draw() {
      if (!room.open || !last || stage.clientWidth === 0) return;
      const v = last.value,
        d = v.decision;
      edge = 28;
      columns = Math.max(1, Math.floor((stage.clientWidth - 4) / edge));
      const out = document.createDocumentFragment();
      for (let i = 0; i < v.page.length; i += columns * 8) {
        const n = Math.min(columns * 8, v.page.length - i);
        const tile = node("canvas");
        tile.dataset.start = i;
        tile.width = 2 * edge * columns;
        tile.height = 2 * edge * Math.ceil(n / columns);
        tile.style.width = edge * columns + "px";
        const c = tile.getContext("2d");
        c.scale(2, 2);
        for (let j = 0; j < n; j++) {
          const pos = i + j,
            src = v.page[pos];
          const x = (j % columns) * edge,
            y = Math.floor(j / columns) * edge;
          const ratio = (edge - 3) / Math.max(src.width, src.height);
          const w = ratio * src.width,
            h = ratio * src.height;
          c.drawImage(canvas(src), x + (edge - w) / 2, y + (edge - h) / 2, w, h);
          if (pos >= d.start && pos < d.start + d.length) {
            c.fillStyle = "#b3532329";
            c.fillRect(x, y, edge, edge);
            c.fillStyle = "#af371f";
            c.fillRect(x, y + edge - 2, edge, 2);
          }
          if (pos === v.offset || pos === active) {
            c.strokeStyle = pos === v.offset ? "#ae321b" : "#286857";
            c.lineWidth = 1.5;
            c.strokeRect(x + 1.5, y + 1.5, edge - 3, edge - 3);
          }
        }
        out.append(tile);
      }
      stage.replaceChildren(out);
      center();
    }
    function center() {
      stage.scrollTop = Math.max(0, edge * (Math.floor(active / columns) + 0.5) - stage.clientHeight / 2);
    }
    stage.onclick = (e) => {
      if (!last || e.target.tagName !== "CANVAS") return;
      const i =
        Number(e.target.dataset.start) +
        Math.floor(e.offsetY / edge) * columns +
        Math.floor(e.offsetX / edge);
      invoke(() => inspect(i));
    };
    stage.onkeydown = (e) => {
      if (!last) return;
      const delta = { ArrowUp: -columns, ArrowDown: columns, ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (delta !== undefined) {
        e.preventDefault();
        active = Math.min(last.value.page.length - 1, Math.max(0, active + delta));
        draw();
      }
      if (e.key === "Enter") {
        e.preventDefault();
        invoke(() => inspect(active));
      }
    };
    let lastWidth = 0;
    new ResizeObserver(([r]) => {
      if (r.contentRect.width !== lastWidth) {
        lastWidth = r.contentRect.width;
        draw();
      }
    }).observe(stage);
    async function submit() {
      clear();
      const questions = q.get(),
        passage = page.get();
      say(tr("正在读取字形…", "Reading the pictures…"));
      $("pSubmit").disabled = true;
      try {
        if (!service) service = await PassageRelay.restore(bundle, model);
        const value = await service.read(questions, passage);
        const selected = passage.slice(value.decision.start, value.decision.start + value.answer.length);
        let project = null;
        try {
          project = PocketInput.project(selected, model.codec);
        } catch (_) {
          /* Pixels remain available. */
        }
        last = { value, project };
        active = value.offset;
        $("pResult").hidden = false;
        $("pQuery").replaceChildren(...value.question.map(PocketInput.canvas));
        $("pRaw").replaceChildren(
          ...value.answer.map((g, j) =>
            putCell(g, j + value.decision.start, j === value.focus.position ? "p-selected" : ""),
          ),
        );
        await send(value.answer, value.focus, value.offset);
        chart();
        draw();
        say("");
        $("pResult").scrollIntoView({ block: "nearest" });
      } finally {
        $("pSubmit").disabled = false;
      }
    }
    function download(v, f, t) {
      save(v, f, t);
      const a = $("pDownload");
      a.href = $("savedFile").href;
      a.textContent = f;
      a.download = f;
      a.hidden = false;
    }
    on("pSubmit", submit);
    on("pShow", () => {
      active = last.value.offset;
      draw();
      stage.focus({ preventScroll: true });
    });
    on("pFollow", async () => {
      const v = last.value;
      await send(v.answer, v.focus, v.offset);
      follow();
    });
    on("pOut", async () =>
      download(await PocketSheet.sheet(last.value.focus.reply), "forms.html", "text/html"),
    );
    on("pSave", async () =>
      download(await PocketSheet.sheet(last.value.answer), "selected.html", "text/html"),
    );
    on("pFull", async () => download(await PocketSheet.sheet(last.value.page), "page.html", "text/html"));
    on("pSaveQ", async () =>
      download(await PocketSheet.sheet(last.value.question), "question.html", "text/html"),
    );
    on("pJson", async () =>
      download(
        JSON.stringify(await PassageRelay.record(last.value), null, 2) + "\n",
        "passage.json",
        "application/json",
      ),
    );
    on("pEn", () => example(true));
    on("pZh", () => example(false));
    on("pReset", () => {
      q.set("");
      page.set("");
      q.field.focus();
    });
    on("openPage", open);
    on("returnPage", open);
    $("pageInfo").hidden = $("openPage").hidden = false;
    example(document.documentElement.lang === "en");
    language();
    return { language, open };
  }
  return Object.freeze({ attach });
})();
