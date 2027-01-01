"use strict";
(() => {
  const $ = (id) => document.getElementById(id),
    expect = SIGNED_FILE_HERE,
    examples = DEMONSTRATIONS_HERE;
  const embedded = $("payload").textContent,
    offline = !!embedded.length;
  // Save this before restoring any inputs or populating the page.
  const pristine = offline
    ? null
    : "<!doctype html>\n" + document.documentElement.outerHTML;
  const mib = (expect.size / 1048576).toFixed(1);
  const labels = new Map(
    [...document.querySelectorAll("[data-zh]")].map((x) => [
      x,
      [x.textContent, x.dataset.zh],
    ]),
  );
  const T = (en, han) => (zh ? han : en);
  let zh = navigator.language.startsWith("zh"),
    busy = false,
    last = null,
    artifact = null,
    thread = null,
    ready = false,
    serial = 0,
    waiting = null,
    controller = null,
    seq = 0;
  const progress = document.querySelector("progress");
  function node(tag, cls, label) {
    let el = document.createElement(tag);
    if (cls) el.className = cls;
    if (label) el.textContent = label;
    return el;
  }
  function message(x, amount, bad = false) {
    $("note").textContent = x;
    $("note").className = bad ? "error" : "";
    progress.hidden = amount === undefined;
    if (amount === null) progress.removeAttribute("value");
    else if (amount !== undefined) progress.value = amount * 100;
  }
  function banner() {
    if (offline)
      return T(
        "Offline edition. The model is in this file.",
        "离线版本，已包含模型。",
      );
    if (ready)
      return T(
        "Model ready. You can ask another question.",
        "模型已就绪，可以继续提问。",
      );
    if (artifact) return T("Model file verified.", "已核对模型文件。");
    return T(
      "First use downloads " + mib + " MiB. Your files stay in this tab.",
      "首次使用下载 " + mib + " MiB。你的文件只在本页处理。",
    );
  }
  function lock(value) {
    busy = value;
    for (let x of document.querySelectorAll("button,textarea,input")) {
      if (
        !["stop", "library", "close", "show"].includes(x.id) &&
        x.closest("dialog") === null
      )
        x.disabled = busy;
    }
    $("stop").hidden = !value;
    $("results").setAttribute("aria-busy", String(value));
  }
  function forget() {
    last = null;
    $("reading").hidden = true;
    $("waiting").hidden = false;
    $("timing").textContent = "";
    $("label").textContent = T("Reading", "读取结果");
    for (const k of ["a", "b", "under"]) {
      $(k).width = 1;
      $(k).height = 1;
    }
    for (const k of ["written", "stats", "read-p", "read-q", "why", "qual"])
      $(k).replaceChildren();
    if (!busy) message(banner());
  }
  function download(data, name, type = "application/octet-stream") {
    const blob = data instanceof Blob ? data : new Blob([data], { type });
    const a = node("a"),
      url = URL.createObjectURL(blob);
    a.href = url;
    a.download = name;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  function png(canvas, name) {
    canvas.toBlob((blob) => {
      if (blob) download(blob, name + ".png");
      else
        message(
          T("Image too wide to save.", "图片太宽，无法保存。"),
          undefined,
          true,
        );
    }, "image/png");
  }
  function alertUser(e) {
    const error = e.message || String(e);
    const glossary = [
      [
        /No lines|No usable|Unable to separate|Choose one clear/,
        "未能分辨印刷行。请使用清晰的单栏横排图片。",
      ],
      [/Use 1 to 960/, "原文和问题总计最多 960 个字形。"],
      [
        /Choose a shorter|More than|Use between/,
        "请缩短原文。仅读取最多 4,096 个字形。",
      ],
      [/Some print/, "识别到的文字不足以作答。只读取仍可保留未知字形。"],
      [/packet|glyph|stream|valid data/i, "请检查输入的字形文件或数字地址。"],
    ];
    message(
      zh ? (glossary.find(([re]) => re.test(error))?.[1] ?? error) : error,
      undefined,
      true,
    );
  }
  function acquire(key, kind) {
    const area = $(key);
    const head = node("div", "tools"),
      title = node("label"),
      switcher = node("div", "tabs");
    const typing = node("textarea"),
      well = node("button", "well"),
      image = node("img"),
      caption = node("span", "fileinfo"),
      choose = node("input");
    typing.id = key + "-text";
    typing.autocomplete = "off";
    typing.spellcheck = false;
    typing.maxLength = 81920;
    well.type = "button";
    well.id = key + "-file";
    choose.id = key + "-open";
    choose.type = "file";
    choose.hidden = true;
    choose.accept = ".eqr,.eqg,.json,.txt,.png,.jpg,.jpeg,.webp,.bmp";
    choose.autocomplete = "off";
    image.hidden = true;
    image.alt = "";
    well.append(image, caption);
    head.append(title, switcher);
    area.append(head, typing, well, choose);
    let mode = "text",
      file,
      where = null,
      rev = 0,
      stored = { text: "", tokens: "" },
      stamp = 0,
      authored = false,
      bitmap = null;
    const tabs = ["text", "file", "tokens"].map((v, i) => {
      const tab = node("button");
      switcher.append(tab);
      tab.type = "button";
      tab.id = key + "-mode-" + v;
      tab.onclick = () => {
        adopt(v);
        if (v !== "file") typing.focus();
        else if (!file) choose.click();
        else well.focus();
      };
      return tab;
    });
    function labels() {
      let a = kind ? T("Question", "问题") : T("Passage", "原文");
      title.textContent = a;
      title.htmlFor = mode === "file" ? well.id : typing.id;
      typing.setAttribute("aria-label", a);
      typing.placeholder =
        mode === "tokens"
          ? T(
              "Paste a JSON list of EquiSymbol IDs",
              "粘贴 JSON 格式的 EquiSymbol 地址数组",
            )
          : kind
            ? T("What would you like to find?", "想从文中找什么？")
            : T(
                "Paste a paragraph or a screenshot here.",
                "粘贴一段文字或截图。",
              );
      tabs.forEach((tab, i) => {
        tab.textContent = [T("Text", "文字"), T("File", "文件"), "IDs"][i];
        tab.setAttribute(
          "aria-pressed",
          String(["text", "file", "tokens"][i] === mode),
        );
      });
      well.setAttribute("aria-label", a + " · " + T("Open file", "打开文件"));
      caption.textContent = file
        ? file.name + " · " + T("Replace", "替换")
        : T(
            "Choose or drop an image, EQR or EQG",
            "打开或拖入图片、EQR 或 EQG 文件",
          );
      if (file) caption.title = file.name;
      else caption.removeAttribute("title");
      typing.hidden = mode === "file";
      well.hidden = !typing.hidden;
    }
    function changed() {
      rev++;
      if (!kind) thread?.postMessage({ op: "forget" });
      forget();
      authored = false;
    }
    function dropFile() {
      where && URL.revokeObjectURL(where);
      where = file = bitmap = null;
      image.hidden = true;
      image.removeAttribute("src");
      choose.value = "";
    }
    function adopt(m) {
      if (m !== mode) {
        if (mode !== "file") stored[mode] = typing.value;
        mode = m;
        typing.value = stored[m] || "";
        changed();
      }
      labels();
    }
    async function take(f, example = false) {
      if (!f || busy) return;
      try {
        const tag = ++stamp;
        if (!f.size || f.size > 16 * 1024 * 1024)
          throw Error(
            T(
              "Choose a nonempty file up to 16 MiB.",
              "文件不能为空或超过 16 MiB。",
            ),
          );
        if (/\.(json|txt)$/i.test(f.name)) {
          if (f.size > 81920)
            throw Error(T("Choose a shorter file.", "文本文件太长。"));
          const value = await f.text();
          if (tag !== stamp || busy) return;
          dropFile();
          adopt(/\.json$/i.test(f.name) ? "tokens" : "text");
          typing.value = value;
          changed();
          return;
        }
        if (
          !/\.(eqr|eqg|png|jpeg|jpg|webp|bmp)$/i.test(f.name) &&
          !/^image\/(png|jpeg|webp|bmp)$/.test(f.type)
        )
          throw Error(
            T(
              "Open a PNG, JPEG, WebP, EQR or EQG.",
              "请选择 PNG、JPEG、WebP、EQR 或 EQG 文件。",
            ),
          );
        const picture = !/\.eq[rg]$/i.test(f.name);
        let data;
        if (picture) {
          const reader = await createImageBitmap(f);
          try {
            if (tag !== stamp || busy) return;
            const { width, height } = reader;
            if (
              Math.min(width, height) < 2 ||
              Math.max(width, height) > 16384 ||
              width * height > 16e6
            )
              throw Error(
                T(
                  "Choose an image up to 16 megapixels.",
                  "图片应不超过 1,600 万像素。",
                ),
              );
            const c = node("canvas");
            c.width = width;
            c.height = height;
            const ctx = c.getContext("2d");
            ctx.drawImage(reader, 0, 0);
            data = ctx.getImageData(0, 0, width, height);
            c.width = 1;
            c.height = 1;
          } finally {
            reader.close();
          }
        }
        dropFile();
        file = f;
        bitmap = data;
        if (picture) {
          where = URL.createObjectURL(f);
          image.src = where;
          image.hidden = false;
        }
        adopt("file");
        changed();
        authored = example;
      } catch (e) {
        alertUser(e);
      }
    }
    function reset() {
      stamp++;
      dropFile();
      stored = { text: "", tokens: "" };
      typing.value = "";
      adopt("text");
      changed();
    }
    function present() {
      return mode === "file" ? !!file : !!typing.value.trim();
    }
    async function get() {
      if (!present()) return null;
      if (mode === "text") return { kind: mode, text: typing.value };
      if (mode === "tokens") {
        try {
          const ids = JSON.parse(typing.value);
          if (
            !Array.isArray(ids) ||
            !ids.length ||
            ids.length > 16384 ||
            !ids.every(Number.isSafeInteger)
          )
            throw Error();
          return { kind: mode, ids };
        } catch {
          throw Error(
            T(
              "Enter a JSON array of token IDs.",
              "请输入 JSON 格式的数字地址数组。",
            ),
          );
        }
      }
      if (bitmap)
        return {
          kind: "image",
          image: {
            width: bitmap.width,
            height: bitmap.height,
            data: bitmap.data,
          },
        };
      return {
        kind: file.name.slice(-3).toLowerCase(),
        buffer: await file.arrayBuffer(),
      };
    }
    typing.oninput = () => {
      stamp++;
      changed();
    };
    well.onclick = () => choose.click();
    choose.onchange = () => {
      take(choose.files[0]);
      choose.value = "";
    };
    area.ondragover = (e) => {
      e.preventDefault();
      if (!busy) area.classList.add("drag");
    };
    area.ondragleave = () => area.classList.remove("drag");
    area.ondrop = (e) => {
      e.preventDefault();
      area.classList.remove("drag");
      if (!busy) take(e.dataTransfer.files[0]);
    };
    area.onpaste = (e) => {
      if (!busy && e.clipboardData?.files?.length) {
        e.preventDefault();
        take(e.clipboardData.files[0]);
      }
    };
    typing.onkeydown = (e) => {
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        $("ask").click();
      }
    };
    labels();
    return {
      labels,
      take,
      reset,
      present,
      get,
      own: () =>
        !!(
          !authored &&
          (file || present() || Object.values(stored).some(Boolean))
        ),
      version: () => rev,
      pixels: () => (mode === "file" ? bitmap : null),
    };
  }
  const page = acquire("p", false),
    question = acquire("q", true);
  function replaceBoth(demo) {
    if (
      (page.own() || question.own()) &&
      !confirm(
        demo
          ? T(
              "Replace the current inputs with the example?",
              "用示例替换当前输入吗？",
            )
          : T("Clear the current inputs?", "清除当前输入吗？"),
      )
    )
      return false;
    page.reset();
    question.reset();
    return true;
  }
  $("clear").onclick = () => replaceBoth(false);
  const base64 = (x) => Uint8Array.from(atob(x), (c) => c.charCodeAt(0));
  for (const lang of ["en", "zh"]) {
    $("example-" + lang).onclick = async () => {
      if (!replaceBoth(true)) return;
      const file = (k) =>
        new File(
          [base64(examples[lang][k])],
          "print-" + lang + "-" + k + ".png",
          { type: "image/png" },
        );
      await Promise.all([
        page.take(file("page"), true),
        question.take(file("question"), true),
      ]);
    };
  }
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => e.preventDefault());

  function check(ticket) {
    if (ticket !== serial) throw new DOMException("Stopped", "AbortError");
  }
  function interrupt(failed) {
    ++serial;
    controller?.abort();
    controller = null;
    thread?.terminate();
    thread = null;
    ready = false;
    waiting?.reject(new DOMException("Stopped", "AbortError"));
    waiting = null;
    lock(false);
    if (!failed) message(T("Stopped. You can try again.", "已停止，可重试。"));
  }
  async function readPayload(ticket) {
    if (artifact) return artifact;
    if (
      !window.crypto?.subtle ||
      !window.DecompressionStream ||
      !window.CompressionStream ||
      !window.Worker
    )
      throw Error(
        T(
          "Use a current browser on HTTPS, localhost or an offline file.",
          "请用近期浏览器打开 HTTPS、本机页面或离线版。",
        ),
      );
    const data = new Uint8Array(expect.size);
    if (offline) {
      message(T("Opening the offline model…", "正在打开离线模型…"), null);
      let n = 0;
      for (let k = 0; k < embedded.length; k += 262144) {
        const x = base64(embedded.slice(k, k + 262144));
        data.set(x, n);
        n += x.length;
      }
      if (n !== data.length) throw Error("Incomplete model");
    } else {
      message(T("Downloading the model…", "正在下载模型…"), 0);
      controller = new AbortController();
      const response = await fetch(expect.file, {
        credentials: "omit",
        referrerPolicy: "no-referrer",
        redirect: "error",
        signal: controller.signal,
      });
      if (!response.ok)
        throw Error(
          T(
            "Could not load the model. Check the connection and try again.",
            "模型下载失败，请检查连接后重试。",
          ),
        );
      const handle = response.body.getReader();
      let n = 0;
      try {
        for (;;) {
          const { done, value } = await handle.read();
          check(ticket);
          if (done) break;
          if (n + value.length > data.length)
            throw Error("Unexpected file size");
          data.set(value, n);
          n += value.length;
          message(
            T("Loading", "下载中") +
              " · " +
              Math.floor((n / data.length) * 100) +
              "% · " +
              mib +
              " MiB",
            n / data.length,
          );
        }
        if (n !== expect.size) throw Error("Incomplete model");
      } finally {
        await handle.cancel();
      }
    }
    const digest = Array.from(
      new Uint8Array(await crypto.subtle.digest("SHA-256", data)),
      (x) => x.toString(16).padStart(2, "0"),
    ).join("");
    check(ticket);
    if (digest !== expect.sha)
      throw Error(
        T("Incorrect model file. Please try again.", "模型校验失败，请重试。"),
      );
    artifact = data;
    return artifact;
  }
  function send(msg) {
    if (waiting) throw Error("Task in progress");
    return new Promise((resolve, reject) => {
      waiting = { resolve, reject };
      try {
        thread.postMessage(msg);
      } catch (e) {
        waiting = null;
        reject(e);
      }
    });
  }
  async function start(ticket) {
    if (ready) return;
    const payload = await readPayload(ticket);
    check(ticket);
    if (!thread) {
      const url = URL.createObjectURL(
        new Blob([$("engine").textContent], { type: "text/javascript" }),
      );
      try {
        thread = new Worker(url);
      } finally {
        URL.revokeObjectURL(url);
      }
      thread.onmessage = ({ data }) => {
        if (data.op === "scan") {
          const { label, i, n } = data;
          const status =
            label === "p" ? T("Passage", "原文") : T("Question", "问题");
          message(status + " · " + i + " / " + n, i / n);
          return;
        }
        const task = waiting;
        waiting = null;
        if (data.op === "failed") task?.reject(Error(data.error));
        else task?.resolve(data);
      };
      thread.onerror = () => {
        interrupt(true);
        message(
          T(
            "Could not start the local model. Check browser support.",
            "无法启动本地模型，请检查浏览器兼容性。",
          ),
          undefined,
          true,
        );
      };
    }
    message(T("Preparing the reader…", "正在加载阅读器…"), null);
    const r = await send({ op: "load", payload, expected: expect });
    if (r.op !== "ready") throw Error("Model could not start");
    ready = true;
  }
  // Preserve every channel and native cell dimension in the files. The PNG
  // contact sheet may wrap after a glyph but the packet retains every cut.
  function strip(id, cells) {
    const c = $(id);
    const rows = [];
    const limit = 1200;
    let total = 0;
    for (const item of cells) {
      const { w, h } = item;
      let row = rows.at(-1);
      if (
        !row ||
        row.w + w > limit ||
        (w > 128 && row.w > 0) ||
        (h > 128 && row.w > 0)
      ) {
        row = { w: 0, h: 0, cells: [] };
        rows.push(row);
      }
      row.w += w;
      row.h = Math.max(row.h, h);
      row.cells.push(item);
    }
    const h = rows.reduce((n, r) => n + r.h, 0) + 4 * (rows.length - 1);
    const w = Math.max(...rows.map((r) => r.w));
    const tooBig = h > 16384 || w * h > 16000000;
    $(id === "a" ? "source-png" : "view-png").hidden = tooBig;
    const draw = tooBig ? rows.slice(0, 1) : rows;
    c.width = tooBig ? draw[0].w : w;
    c.height = tooBig ? draw[0].h : h;
    const ctx = c.getContext("2d");
    for (const row of draw) {
      let x = 0;
      for (const g of row.cells) {
        ctx.putImageData(
          new ImageData(
            new Uint8ClampedArray(
              g.data.buffer,
              g.data.byteOffset,
              g.data.length,
            ),
            g.w,
            g.h,
          ),
          x,
          total + Math.floor((row.h - g.h) / 2),
        );
        x += g.w;
      }
      total += row.h + 4;
    }
    // Zoom short glyph runs for the reader. Their file remains at 1:1.
    const zoom = Math.max(
      1,
      Math.min(3, 54 / c.height, (c.parentElement.clientWidth - 27) / c.width),
    );
    c.style.width = Math.round(zoom * c.width) + "px";
    c.style.height = "auto";
    c.parentElement.scrollTo(0, 0);
    return tooBig;
  }
  function inspect(r) {
    const p = page.pixels();
    $("look").hidden = !r.q;
    $("focus").hidden = !p || !r.cuts || !r.q;
    if (!$("focus").hidden) {
      const c = $("under");
      c.width = p.width;
      c.height = p.height;
      const ctx = c.getContext("2d");
      ctx.putImageData(p, 0, 0);
      ctx.fillStyle = "rgba(246, 182, 21,.33)";
      for (const [l, t, u, v, a, extra] of r.cuts)
        if (!extra) ctx.fillRect(l, t, u - l, v - t);
      $("focus").scrollTop = Math.max(
        0,
        (c.getBoundingClientRect().height * r.cuts[0][1]) / p.height - 70,
      );
    }
    if (r.q) {
      $("read-q").textContent = r.q.text;
      const x = Array.from(r.p.text),
        m = node("mark", null, x.slice(r.first, r.end).join(""));
      $("read-p").replaceChildren(
        x.slice(0, r.first).join(""),
        m,
        x.slice(r.end).join(""),
      );
      const area = $("read-p");
      area.scrollTop = 0;
      area.scrollTop =
        m.getBoundingClientRect().top - area.getBoundingClientRect().top - 50;
    }
  }
  function paint(r) {
    $("waiting").hidden = true;
    $("reading").hidden = false;
    $("label").textContent = r.q
      ? T("Selected answer", "选中的回答")
      : T("Passage reading", "原文辨读");
    $("timing").textContent =
      Math.round(r.ms.read + r.ms.find + r.ms.pack) +
      " ms" +
      (r.reused ? T(" · page reused", " · 复用原文") : "");
    const one = strip("a", r.original),
      two = strip("b", r.reading);
    $("written").textContent = r.text;
    const loose = [
      r.anonymous
        ? T(
            "Some marks have no text name. Keep the EQR for their ink.",
            "部分字形无法用文字表示，请用 EQR 保留图形。",
          )
        : null,
      one || two
        ? T(
            "Large sheet. Preview shows the first row. EQR contains every glyph.",
            "长页仅预览首行，EQR 中保留全部字形。",
          )
        : null,
      r.q && r.p.unknown + r.q.unknown
        ? T(
            "Some input marks are outside the reader’s alphabet.",
            "部分输入字形未列入模型词表。",
          )
        : null,
    ].filter(Boolean);
    $("qual").hidden = !loose.length;
    $("qual").textContent = loose.join(" ");
    $("why").textContent = r.q
      ? T(
          "Marks " +
            (r.first + 1) +
            "–" +
            r.end +
            " of " +
            r.p.count +
            " · check the highlight below.",
          "原文第 " +
            (r.first + 1) +
            " 至 " +
            r.end +
            " 个字形，共 " +
            r.p.count +
            " 个。请核对高亮处。",
        )
      : T(
          r.count + " marks in the original order.",
          r.count + " 个字形，顺序与原文相同。",
        );
    $("tokens").hidden = !!r.proposed.objects;
    $("copy").hidden = !!r.anonymous;
    $("stats").textContent = JSON.stringify(
      {
        ...(r.q
          ? {
              page: r.p.count,
              question: r.q.count,
              from_zero: r.first,
              end_exclusive: r.end,
              runs: r.runs,
              span_mass: Number(Math.exp(r.logMass).toPrecision(4)),
            }
          : {}),
        marks: r.count,
        literal: r.anonymous,
        reading_ids: r.proposed.ids,
        original_sha256: r.observed.pixels,
        reading_sha256: r.proposed.pixels,
        compute_ms: Object.fromEntries(
          Object.entries(r.ms).map(([k, v]) => [k, Math.round(v)]),
        ),
      },
      null,
      2,
    ).replace(/\[\s+[\d,\s]+\]/g, (x) => x.replace(/\s+/g, " "));
    inspect(r);
  }
  async function use(op) {
    if (busy) return;
    const ticket = ++serial;
    try {
      if (op !== "save" && !page.present())
        throw Error(
          T(
            "Enter a passage first or try one of the prints.",
            "请先输入原文，或选择示例图片。",
          ),
        );
      if (op !== "save") forget();
      lock(true);
      if (op === "save") {
        const data = await readPayload(ticket);
        const chunks = [];
        const point =
          pristine.indexOf('id="payload">') + 'id="payload">'.length;
        chunks.push(pristine.slice(0, point));
        for (let i = 0; i < data.length; i += 49152) {
          chunks.push(
            btoa(String.fromCharCode(...data.subarray(i, i + 49152))),
          );
          if (i % 3145728 === 0) {
            message(
              T("Saving a clean copy…", "正在生成离线版…"),
              i / data.length,
            );
            await new Promise((ok) => setTimeout(ok, 0));
            check(ticket);
          }
        }
        chunks.push(pristine.slice(point));
        download(
          new Blob(chunks, { type: "text/html;charset=utf-8" }),
          "EquiSymbol-Read.html",
        );
        message(
          T(
            "Open the saved HTML in your browser to read offline.",
            "使用浏览器打开保存的 HTML 文件即可离线使用。",
          ),
        );
        return;
      }
      const source = await page.get(),
        query = op === "ask" ? await question.get() : null;
      check(ticket);
      await start(ticket);
      check(ticket);
      message(T("Reading the marks…", "正在辨读字形…"), null);
      const r = await send({
        op: "read",
        page: source,
        question: query,
        version: page.version(),
      });
      check(ticket);
      last = r;
      paint(r);
      message(banner());
      if (matchMedia("(max-width:830px)").matches) {
        $("results").focus({ preventScroll: true });
        $("results").scrollIntoView({ block: "start" });
      }
    } catch (e) {
      if (ticket === serial) {
        if (!ready) interrupt(true);
        alertUser(e);
      }
    } finally {
      if (ticket === serial) {
        controller = null;
        lock(false);
      }
    }
  }
  $("ask").onclick = () => use("ask");
  $("scan").onclick = () => use("scan");
  $("stop").onclick = () => interrupt(false);
  $("save").onclick = () => use("save");
  $("save").hidden = offline;
  $("again").onclick = async () => {
    if (!last) return;
    const d = last.eqr;
    if (!replaceBoth(true)) return;
    await page.take(new File([d], "reading.eqr"));
    message(
      T(
        "Both layers loaded. Ask a new question or read the strip.",
        "双层字形已加载，可以继续提问或直接读取。",
      ),
    );
    $("q-text").focus();
  };
  $("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(last.text);
      message(T("Text copied.", "已复制文字。"));
    } catch {
      const s = window.getSelection();
      s.selectAllChildren($("written"));
      message(T("Select Copy to keep the text.", "已选中文字，可手动复制。"));
    }
  };
  $("pair").onclick = () => download(last.eqr, "reading.eqr");
  $("source-eqg").onclick = () => download(last.observed.data, "original.eqg");
  $("view-eqg").onclick = () => download(last.proposed.data, "reading.eqg");
  $("source-png").onclick = () => png($("a"), "original");
  $("view-png").onclick = () => png($("b"), "reading");
  $("tokens").onclick = () =>
    download(
      JSON.stringify(last.proposed.ids),
      "reading.json",
      "application/json",
    );
  function translate() {
    document.documentElement.lang = zh ? "zh-Hans" : "en";
    for (const [x, v] of labels) x.textContent = v[+zh];
    page.labels();
    question.labels();
    $("language").textContent = zh ? "English" : "中文";
    $("language").lang = zh ? "en" : "zh";
    $("record").textContent = "";
    const p = node("p", null, T(expect.en, expect.zh));
    $("record").append(p);
    if (last) paint(last);
    message(banner());
  }
  $("language").onclick = () => {
    zh = !zh;
    translate();
  };
  $("library").onclick = () => {
    $("help").showModal();
    $("help").scrollTop = 0;
  };
  $("close").onclick = () => $("help").close();
  $("show").onclick = () => {
    $("credits").open = true;
    $("help").showModal();
    $("credits").scrollIntoView();
  };
  translate();
})();
