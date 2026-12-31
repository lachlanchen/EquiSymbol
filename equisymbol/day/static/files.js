// File bytes live in this dialog until it closes or a page is attached.
(() => {
  "use strict";
  const s = say;
  const common = () => s("Read a PDF", "读 PDF");
  const on = (id, label, fn, cls = "", glyph = "") => {
    const b = button(label, fn, cls, glyph);
    b.id = id;
    return b;
  };
  const b1 = on("find-pdf", common(), papers, "", "paper"),
    b2 = on("find-file", common(), papers, "", "paper");
  $("starts").append(b1);
  $("new").after(b2);
  const update = () => {
    for (const b of [b1, b2]) {
      b.querySelector("span").textContent = common();
      b.disabled = $("upload").disabled;
    }
  };
  update();
  const observer = new MutationObserver(update);
  observer.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["lang"],
  });
  observer.observe($("upload"), {
    attributes: true,
    attributeFilter: ["disabled"],
  });

  const phrase = (e) =>
    ({
      search_size: s(
        "Search up to 256 pages. You can still select a page.",
        "搜索限 256 页，仍可手动选页。",
      ),
      page: s("Choose an existing page.", "请选择有效页码。"),
      busy: s(
        "Another request is finishing. Try again in a moment.",
        "上一项任务即将结束，请稍后再试。",
      ),
      unsupported: s(
        "Check the file, printed characters or length. Try a shorter question.",
        "请检查文档、字形及长度，或尝试更短的问题。",
      ),
      writer: s(
        "Use the 8B writer for this feature.",
        "此功能需要 8B 写作模型。",
      ),
      pdf: s(
        "Choose an unlocked PDF of up to 16 MiB.",
        "请选择不超过 16 MiB 且无需密码的 PDF。",
      ),
      length: s(
        "Search questions can use up to 256 marks.",
        "搜索问题最多含 256 个字形。",
      ),
      raster: s(
        "The rendering is too large. Open a page from the main desk.",
        "图片过大。请返回主页打开单页。",
      ),
      offline: s("Could not reach the desk.", "无法连接本地服务。"),
    })[e.message] ||
    s(
      "This request failed. Check that the document opens, then try one page.",
      "读取失败。请确认文档可用，或尝试单页。",
    );

  async function get(payload, signal, pulse) {
    const src = await request("/files", payload, signal);
    const input = src.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest = "",
      result;
    while (true) {
      const { value, done } = await input.read();
      if (done) break;
      const list = (rest + value).split("\n");
      rest = list.pop();
      for (const row of list) {
        const obj = JSON.parse(row);
        if (obj.progress) pulse(obj.progress);
        else if (obj.error) throw new Error(obj.error);
        else if (obj.result) result = obj.result;
      }
    }
    if (rest || !result || result.action !== payload.action)
      throw new Error("document");
    return result;
  }

  function proofPicture(page, box) {
    const image = photo(page.image, s("Printed number", "印刷数字"));
    const cut = elt("canvas", "operand");
    cut.width = 420;
    cut.height = 92;
    const ctx = cut.getContext("2d");
    image.onload = () => {
      const [x, y, u, v] = box,
        w = u - x,
        h = v - y;
      const scale = Math.min(2, 370 / w, 64 / h),
        sw = cut.width / scale,
        sh = cut.height / scale;
      const dx = Math.max(
        0,
        Math.min(x - (sw - w) / 2, image.naturalWidth - sw),
      );
      const dy = Math.max(
        0,
        Math.min(y - (sh - h) / 2, image.naturalHeight - sh),
      );
      ctx.fillStyle = "white";
      ctx.fillRect(0, 0, 420, 92);
      ctx.drawImage(image, dx, dy, sw, sh, 0, 0, 420, 92);
      ctx.strokeStyle = "#ad5930";
      ctx.lineWidth = 2;
      ctx.strokeRect(
        (x - dx) * scale - 2,
        (y - dy) * scale - 2,
        w * scale + 4,
        h * scale + 4,
      );
    };
    return cut;
  }

  function showCalculation(area, page, r) {
    const reply = r.response,
      proof = r.calculation;
    area.replaceChildren(
      elt(
        "h3",
        "",
        s("Proposed calculation · p. ", "计算草案 · 第 ") +
          page.number +
          (zh ? " 页" : ""),
      ),
    );
    const intro = elt(
      "p",
      "risk",
      s(
        "Check the expression and scale on the original page. A matching magnitude can have the wrong label, sign or units.",
        "请在原页核对算式与单位。数值即使吻合，也可能行列、正负号或量级有误。",
      ),
    );
    area.append(intro);
    if (reply.text) area.append(elt("code", "file-term", reply.text));
    area.append(
      elt(
        "small",
        "",
        s("Qwen3-VL-8B · ", "千问 3-VL-8B · ") +
          reply.stop +
          " · " +
          r.seconds.toFixed(1) +
          " s",
      ),
    );
    const answer = r.images.answer;
    if (answer?.png)
      area.append(frame(answer.png, s("Returned glyphs", "返回字形")));
    if (answer?.eqg)
      area.append(
        link("answer.eqg", () =>
          make("answer.eqg", "application/octet-stream", blob(answer.eqg)),
        ),
      );
    if (proof.status !== "parsed") {
      area.append(
        elt(
          "p",
          "",
          s(
            "No complete, readable expression. No value reported.",
            "未获得完整可读的算式，无法计算。",
          ) +
            " (" +
            proof.status +
            ")",
        ),
      );
      return;
    }
    const x = proof.result,
      unit = x.unit === "none" ? "" : x.unit === "percent" ? "%" : " " + x.unit;
    const out = elt("output", "file-number", x.rounded + unit);
    out.id = "file-total";
    area.append(
      out,
      elt(
        "small",
        "",
        s("Exact value in the proposed units · ", "按建议单位的精确值 · ") +
          x.rational,
      ),
    );
    area.append(elt("h3", "", s("Printed magnitudes", "印刷数值")));
    for (const op of x.operands) {
      const row = elt("div", "file-matches");
      const k = op.count;
      row.append(
        elt("b", "", op.digits),
        elt(
          "span",
          "",
          k
            ? s(k + " numerical matches", k + " 处数值相同")
            : s("No printed match", "无印刷匹配"),
        ),
      );
      if (k > 4)
        row.append(elt("small", "", s("First four shown", "显示前四处")));
      op.examples.forEach((p) => row.append(proofPicture(page, p.box)));
      area.append(row);
    }
    area.append(
      link(s("Save calculation and positions", "保存算式与位置"), () =>
        make(
          "calculation.json",
          "application/json",
          JSON.stringify(r, null, 2),
        ),
      ),
    );
  }

  function papers() {
    if (changing || active || !about?.files) return;
    const m = modal(common());
    const wrap = elt("section", "file-panel"),
      form = elt("div", "file-form");
    m.append(wrap);
    const quiet = elt(
      "p",
      "",
      s(
        "Trusted PDFs only · up to 16 MiB · on this computer",
        "只读可信 PDF · 最多 16 MiB · 仅限本机",
      ),
    );
    const pick = elt("input");
    pick.type = "file";
    pick.id = "file-pick";
    pick.accept = "application/pdf,.pdf";
    title(pick, common());
    const q = elt("input");
    q.id = "file-query";
    q.type = "text";
    q.maxLength = 1400;
    q.autocomplete = "off";
    q.placeholder = s(
      "Ask a question or look for a passage",
      "输入问题或查找段落",
    );
    q.value = $("ask").value;
    title(q, q.placeholder);
    const actions = elt("div", "file-row"),
      pages = elt("div", "file-nav"),
      hits = elt("div", "file-hits");
    const open = elt("div", "file-open"),
      status = elt("div", "file-status"),
      trace = elt("div", "file-trace");
    status.setAttribute("role", "status");
    const info = elt(
      "p",
      "file-info",
      s(
        "Match searches visible print on up to 256 pages. On scans, open the page by number.",
        "Match 可查找最多 256 页可见文字。扫描件请用页码打开。",
      ),
    );
    const label = (op, a, b) =>
      s(a, b) +
      (about.files[op] === "experimental" ? s(" · trial", " · 试验") : "");
    const find = on(
      "file-find",
      label("find", "Find pages", "查找页面"),
      () => run("find"),
      "primary",
      "eye",
    );
    const calc = on("file-calc", label("calculate", "Calculate", "计算"), () =>
      run("calculate"),
    );
    const num = elt("input");
    num.id = "file-num";
    num.type = "number";
    num.value = "1";
    num.min = "1";
    title(num, s("Page", "页码"));
    const count = elt("small");
    const go = on("file-open", s("Open page", "打开此页"), () => run("open"));
    const prev = on("file-back", "", () => turn(-1), "icon", "back");
    title(prev, s("Previous page", "上一页"));
    const next = on("file-next", "", () => turn(1), "icon", "next");
    title(next, s("Next page", "下一页"));
    const cancel = on("file-stop", s("Stop", "停止"), () => task?.abort());
    const take = on(
      "file-take",
      s("Use this page", "使用此页"),
      () => attach(false),
      "primary",
    );
    const marks = on(
      "file-marks",
      s("Use original marks", "使用原始字形"),
      () => attach(true),
    );
    actions.append(find);
    if (about.writer === "8b") actions.append(calc);
    actions.append(cancel);
    pages.append(prev, num, count, next, go);
    form.append(quiet, pick, q, actions, info, pages, status);
    wrap.append(form, hits, open, trace);
    $("actions").append(marks, take);
    let source = null,
      file = null,
      page = null,
      task = null,
      total = 0,
      closed = false;
    const allowed = () => !closed && m.contains(wrap) && $("modal").open;
    function state() {
      const busy = !!task,
        ok = source && !busy,
        can = page && page.number === num.valueAsNumber;
      pick.disabled = busy;
      num.disabled = q.disabled = busy;
      find.disabled = !ok || !q.value.trim() || total > 256;
      calc.disabled = !ok || !can || !q.value.trim();
      go.disabled = !ok;
      take.disabled = !ok || !can;
      marks.hidden = !page?.marks;
      marks.disabled = take.disabled;
      cancel.hidden = !busy;
      prev.disabled = !ok || !(num.valueAsNumber > 1);
      next.disabled = !ok || !(num.valueAsNumber < total);
      for (const b of hits.querySelectorAll("button")) b.disabled = busy;
    }
    function clear() {
      trace.replaceChildren();
      status.textContent = "";
    }
    const error = (e) => {
      status.textContent = phrase(e);
    };
    function turn(d) {
      num.value = String(num.valueAsNumber + d);
      run("open");
    }
    function attach(ink) {
      if (!page || task || page.number !== num.valueAsNumber) return;
      const plain = page.image,
        key = ink ? page.marks.eqg : plain;
      question = null;
      accept(
        {
          name: file.name + " · p. " + page.number + (ink ? " · EQG" : ""),
          field: { kind: "pixels", data: key },
          thumb: plain,
          number: page.number,
          file,
          mode: about.writer === "native" ? "native" : "ask",
        },
        false,
      );
      $("ask").value = q.value;
      $("ask").oninput();
    }
    function showHits(r) {
      hits.replaceChildren();
      const x = r.summary;
      hits.append(
        elt(
          "p",
          "",
          s("Pages searched", "已查页数") +
            " " +
            x.searched +
            " / " +
            x.pages +
            (x.truncated
              ? s(" · partly read ", " · 仅部分读取 ") + x.truncated
              : ""),
        ),
      );
      if (!r.hits.length)
        hits.append(
          elt(
            "p",
            "risk",
            s(
              "No searchable print. Open the page you want to read.",
              "没有可检索的印刷字形。请手动选择页码。",
            ),
          ),
        );
      else
        hits.append(
          elt(
            "small",
            "",
            s(
              "Proposed pages in order. Compare the original before asking.",
              "按顺序列出候选页，请先核对原页。",
            ),
          ),
        );
      for (const h of r.hits) {
        const b = button(
          "",
          () => {
            num.value = String(h.page);
            run("open");
          },
          "file-hit",
        );
        b.dataset.page = h.page;
        b.append(
          photo(h.thumb, s("Page ", "第 ") + h.page),
          elt("b", "", s("p. ", "页 ") + h.page),
          elt("span", "", h.excerpt),
        );
        hits.append(b);
      }
    }
    function showPage(r) {
      page = r;
      const n = r.render.positions;
      open.replaceChildren(
        elt(
          "h3",
          "",
          s("Page ", "第 ") +
            r.number +
            (zh ? " 页" : "") +
            " · " +
            n +
            s(" visible marks", " 个可见字形"),
        ),
        frame(r.image, s("Original page", "原页")),
      );
      if (!n)
        open.append(
          elt(
            "p",
            "risk",
            s(
              "Only a picture is available. Use this page to read it.",
              "此页只有图像。请使用此页进行阅读。",
            ),
          ),
        );
      else if (r.marks) {
        const links = elt("div", "links");
        links.append(
          link("page.eqg", () =>
            make("page.eqg", "application/octet-stream", blob(r.marks.eqg)),
          ),
          link("positions.json", () =>
            make(
              "positions.json",
              "application/json",
              JSON.stringify({
                pdf: r.pdf,
                page: r.number,
                image: r.render,
                stream: r.marks.sha,
                boxes: r.marks.boxes,
                lines: r.marks.lines,
              }),
            ),
          ),
        );
        open.append(links);
      }
    }
    async function run(action) {
      if (task || !source || !allowed()) return;
      clear();
      const payload = { action, document: source };
      if (action !== "open") payload.question = { kind: "text", data: q.value };
      if (action !== "find") payload.number = num.valueAsNumber;
      if (action === "open") {
        page = null;
        open.replaceChildren();
      }
      if (action === "find") {
        hits.replaceChildren();
        page = null;
        open.replaceChildren();
      }
      task = new AbortController();
      state();
      status.textContent =
        action === "find" ? s("Reading pages…", "正在读页…") : t("working");
      try {
        const r = await get(
          payload,
          task.signal,
          (a) =>
            (status.textContent =
              s("Reading page ", "正在读页 ") + a.at + " / " + a.count),
        );
        if (!allowed() || task.signal.aborted) return;
        total = r.pages;
        num.max = String(total);
        count.textContent = "/ " + total;
        if (action === "calculate") {
          if (r.pdf !== page.pdf || r.render.rgb !== page.render.rgb)
            throw new Error("document");
          showCalculation(trace, page, r);
          trace.scrollIntoView({ block: "start" });
        }
        if (action === "find") showHits(r);
        if (action === "open") {
          showPage(r);
          if (hits.childElementCount) open.scrollIntoView({ block: "start" });
        }
        status.textContent = r.seconds.toFixed(1) + " s";
      } catch (e) {
        if (allowed()) {
          if (task.signal.aborted) status.textContent = s("Stopped", "已停止");
          else error(e);
        }
      } finally {
        task = null;
        state();
      }
    }
    pick.onchange = async () => {
      clear();
      file = pick.files[0];
      source = null;
      page = null;
      total = 0;
      count.textContent = "";
      num.removeAttribute("max");
      num.value = "1";
      hits.replaceChildren();
      open.replaceChildren();
      state();
      if (!file) return;
      if (file.size > 16 * 1024 * 1024 || !file.size) {
        error(new Error("pdf"));
        return;
      }
      const chosen = file;
      try {
        const data = (await fileUrl(file)).split(",")[1];
        if (file !== chosen || !allowed()) return;
        source = { kind: "pixels", data };
        state();
        await run("open");
      } catch (e) {
        error(e);
      }
    };
    q.oninput = () => {
      clear();
      hits.replaceChildren();
      state();
    };
    num.oninput = () => {
      clear();
      state();
    };
    q.onkeydown = (e) => {
      if (!e.isComposing && e.key === "Enter" && !find.disabled) find.click();
    };
    num.onkeydown = (e) => {
      if (!e.isComposing && e.key === "Enter" && !go.disabled) go.click();
    };
    $("modal").addEventListener(
      "close",
      () => {
        closed = true;
        task?.abort();
        source = file = page = null;
        if (m.contains(wrap)) {
          m.replaceChildren();
          $("actions").replaceChildren();
        }
      },
      { once: true },
    );
    state();
    pick.focus();
  }
})();
