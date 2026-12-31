// A native request carries the complete physical inputs. Nothing is written to storage.
(() => {
  "use strict";
  const mount = document.createElement("div");
  mount.id = "glyph-reader";
  document.body.append(mount);
  const shadow = mount.attachShadow({ mode: "open" });
  shadow.append(document.getElementById("visual-desk").content.cloneNode(true));
  const el = (id) => shadow.getElementById(id),
    win = el("window");
  const companion = !!document.getElementById("starts");
  const narrow = matchMedia("(max-width:840px)");
  const make = (tag, value, cls) => {
    const node = document.createElement(tag);
    if (value !== undefined) node.textContent = String(value);
    if (cls) node.className = cls;
    return node;
  };
  function icon(id) {
    const ns = "http://www.w3.org/2000/svg",
      svg = document.createElementNS(ns, "svg"),
      use = document.createElementNS(ns, "use");
    use.setAttribute("href", "#" + id);
    svg.setAttribute("aria-hidden", "true");
    svg.append(use);
    return svg;
  }
  const words = {
    volume: ["Local books", "本机藏书"],
    bothVolumes: ["Search both volumes", "两本书一起查找"],
    secondVolume: ["汉字演变五百例 · 2nd edition", "汉字演变五百例 · 第 2 版"],
    lastVolume: ["汉字演变五百例及续编", "汉字演变五百例及续编"],
    bookNote: [
      "Ask about one character in English or Chinese. You can also supply its printed picture. The reader looks for its column in the original books.",
      "可用中文或英语询问一个汉字，也可以提供印刷图片。模型会在原书中寻找对应的字形栏。",
    ],
    bookHint: [
      "Which character would you like to look up?",
      "想查看哪个字的演变？",
    ],
    bookAction: ["Find the drawings", "查找字形"],
    bookInput: ["Illustrated dictionary", "图解字典"],
    bookEmpty: ["View a character through time", "查看汉字在不同时期的写法"],
    formNote: [
      "Open the source page and tap a drawing to see its original strokes. The reader can select the wrong column.",
      "打开原页，点选字形即可检查原始笔画。模型可能会选错字形栏。",
    ],
    drawings: ["Book drawings", "原书字形"],
    books: [
      "The original local volumes or their index could not be verified.",
      "无法验证本机原书或索引。",
    ],
    needQuestion: [
      "Enter a question or a character first.",
      "请先输入问题或一个汉字。",
    ],
    unclear_question: [
      "I couldn't locate one character in the question. Try just the character.",
      "模型未能确定所问的字，请试试只输入一个汉字。",
    ],
    no_column: [
      "No matching column was found in this selection.",
      "所选书中未找到相符的字形栏。",
    ],
    uncertain: [
      "The match was uncertain. No drawing was returned.",
      "无法确定对应字形，未返回图片。",
    ],
    ambiguous: [
      "More than one page could match. Choose a volume to narrow the search.",
      "多页可能包含此字，请选择一本书缩小范围。",
    ],
    makeclip: ["Get selection", "提取选区"],
    local: ["On this device", "本机运行"],
    clear: ["Clear", "清空"],
    chat: ["Chat", "对话"],
    title: ["Visual reader", "字形阅读器"],
    line: [
      "Ask about a passage. See the marks the model used.",
      "就原文提问，核对模型实际读到的字形。",
    ],
    reader: ["Reader", "阅读模型"],
    page: ["Passage", "原文"],
    question: ["Question", "问题"],
    answer: ["Answer", "回答"],
    example: ["Load example", "载入示例"],
    next: ["Second question", "第二个问题"],
    submit: ["Read and answer", "阅读并回答"],
    follow: ["Include the previous question", "带上上一个问题"],
    empty: ["Read the ink behind the answer", "逐字查看回答的依据"],
    emptyNote: [
      "Inspect each mark on the page. Save the answer as an image or send its glyphs into a new question.",
      "可查看原文的每个字形，保存回答图片，或把回答的字形用于新问题。",
    ],
    try: ["Try two questions", "试试两个问题"],
    copy: ["Copy", "复制"],
    keepPage: ["Keep both views", "保留原文与读法"],
    asPage: ["Use as passage", "用作原文"],
    asQuestion: ["Use as question", "用作问题"],
    toChat: ["Attach passage in chat", "附到对话中"],
    inChat: ["Discuss answer", "在对话中讨论"],
    inspect: ["Inspect marks", "逐字查看"],
    save: ["Save", "保存"],
    leaf: ["Save full reading", "保存完整阅读页"],
    leafNote: [
      "Offline HTML includes the page and question.",
      "离线 HTML 文件包含原页与问题。",
    ],
    leafLimit: [
      "This reading exceeds 48 MiB. Save the individual strips instead.",
      "本页超过 48 MiB，请分别保存各段字形。",
    ],
    details: ["How it was read", "本次阅读详情"],
    footer: [
      "Your inputs stay on this computer. Verify the highlighted marks before relying on a reply.",
      "原文和问题仅在本机处理。请核对原文和回答。",
    ],
    native: ["Local visual model", "本机视觉模型"],
    paste: [
      "Paste a passage or drop an image, a trusted PDF, EQG or text file.",
      "粘贴原文，或拖入图片、可信 PDF、EQG 字形流或文本文件。",
    ],
    prompt: ["What would you like to find?", "你想了解什么？"],
    text: ["Text", "文字"],
    ids: ["Token IDs", "词元 ID"],
    idPrompt: [
      "Paste a JSON array of EquiSymbol IDs",
      "粘贴 EquiSymbol 词元 ID 的 JSON 数组",
    ],
    file: ["Add file", "选择文件"],
    remove: ["Remove", "移除"],
    letters: ["characters", "字符"],
    mark: ["marks", "字形"],
    stop: ["Cancel", "取消"],
    read: ["Reading the page…", "正在阅读原文…"],
    restore: ["Opening the model…", "正在加载模型…"],
    quote: ["Quoted passage", "摘录原文"],
    learned: ["Learned reply", "学得的回答"],
    declined: ["No answer selected", "模型弃答"],
    literal: ["Predicted number", "预测的数字"],
    sum: ["Sum", "加法"],
    difference: ["Absolute difference", "绝对差"],
    complement: ["Remainder of 100", "与 100 的差"],
    operand: ["Operand", "运算数"],
    number: ["Number from the page", "读取的数字"],
    support: ["Suggested evidence", "模型标记的依据"],
    quotation: ["Selected ink", "选中的字形"],
    changed: ["Read differently", "识别有变化"],
    view: ["Page as read", "模型读到的原文"],
    original: ["Original answer marks", "原文中的字形"],
    capture: ["Original question", "原始问题"],
    source: ["Original page", "原始页面"],
    questionView: ["Question as read", "模型读到的问题"],
    blocked: [
      "Some marks have no spelling. Save EQG to keep them intact.",
      "有未编码字形。保存 EQG 可保留全部笔画。",
    ],
    ruler: ["Framed PNG", "带框 PNG"],
    receipt: ["Record", "记录"],
    copied: ["Copied", "已复制"],
    status: ["Model output", "模型实际输出"],
    research: ["Research only", "仅供研究"],
    lo: [
      "The page or question is too long. Use a shorter excerpt.",
      "原文或问题过长。请缩短内容。",
    ],
    request: [
      "That request was incomplete. Check both fields.",
      "输入不完整，请检查原文和问题。",
    ],
    previous: [
      "The previous question could not be restored. Try again without it.",
      "无法还原前一个问题。请重试。",
    ],
    pdf: [
      "Choose a page in an unlocked, trusted PDF.",
      "请选择可信、未加密的 PDF 中的有效页码。",
    ],
    renderFirst: [
      "Open the selected PDF page first.",
      "请先打开选中的 PDF 页面。",
    ],
    size: [
      "Use a smaller file or a shorter passage.",
      "请使用较小文件或缩短原文。",
    ],
    busy: [
      "The desk is finishing another request. Try again in a moment.",
      "正在处理其他请求，请稍后重试。",
    ],
    input: [
      "The reader could not open this input. Try a clear, single-column image or a shorter passage.",
      "无法读取。请试试清晰的单栏图片或较短的原文。",
    ],
    invalidPage: [
      "Check the passage format. The limit is 4,096 marks.",
      "请检查原文格式，最多 4,096 个字形。",
    ],
    invalidQuestion: [
      "Check the question format. The limit is 256 marks.",
      "请检查问题格式，最多 256 个字形。",
    ],
    missing: ["Add a passage and a question first.", "请先输入原文和问题。"],
    model: [
      "No answer was returned. Check the local model files and try again.",
      "没有返回答案。请检查本机模型文件。",
    ],
    network: [
      "The local reader is unavailable. Reopen the desk and try again.",
      "无法连接本机阅读器。请重新打开。",
    ],
    digest: [
      "Could not verify the returned ink. No answer was retained.",
      "无法验证返回的字形，未保留回答。",
    ],
    unsupported: [
      "Use a PNG, JPEG, WebP, EQG, EQR, TXT or JSON file.",
      "请选择 PNG、JPEG、WebP、EQG、EQR、TXT 或 JSON 文件。",
    ],
    sample: ["Example", "示例"],
    receiptCopy: [
      "Marks are numbered from one. Ranges include both ends.",
      "字形从 1 开始编号，范围包含首尾。",
    ],
    pdfLoad: ["Opening the PDF page…", "正在打开 PDF 页面…"],
    pageFirst: [
      "Open the original page before importing its bookmark.",
      "请先打开原文，再导入该页书签。",
    ],
    bookmarkError: [
      "Check the bookmark and use the identical page file or text with the same reader.",
      "请检查书签，并使用相同的读者和原始文件或文字。",
    ],
    resume: ["Open bookmark", "打开书签"],
    focus: ["Next focus", "下次关注"],
    loading: ["Opening the example…", "正在打开示例…"],
    glyphs: ["Glyphs", "字形"],
    image: ["Picture", "图片"],
    paired: ["Paired glyphs", "双层字形"],
    tokens: ["Token IDs", "词元 ID"],
    followIgnored: [
      "The previous question did not fit and was omitted.",
      "前一个问题超出长度限制，已省略。",
    ],
    followUsed: ["Includes the previous question.", "已使用上一个问题。"],
    nativeOnly: ["Native reader only", "仅使用本机视觉模型"],
    langName: ["Chinese", "English"],
    clip: ["Select the text and copy it manually.", "请选中文字并手动复制。"],
  };
  let cn = companion ? zh : navigator.language.startsWith("zh");
  const t = (k) => (words[k] || words.input)[Number(cn)],
    L = (en, zhText) => (cn ? zhText : en);
  let d = null,
    prior = null,
    answer = null,
    flight = null,
    example = null,
    activePlane = "",
    scale = 1,
    pointer = 0,
    epoch = 0,
    paint = 0;
  const model = () => el("model").value;
  const props = () => d.readers[model()];
  const stop = () => {
    if (flight) flight.abort();
  };
  const bytes = (str) => Uint8Array.from(atob(str), (c) => c.charCodeAt(0));
  const imageURL = (x) => "data:image/png;base64," + x;
  const fieldBlob = (raw) => ({ kind: "pixels", data: raw });
  const sampleFile = (x) => ({
    name: t("sample") + " · EQG",
    field: x.field,
    picture: imageURL(x.preview),
  });
  const displayName = (k) =>
    ({
      page: t("source"),
      question: t("questionView"),
      answer: t("answer"),
      view: t("view"),
      capture: t("capture"),
      original: t("original"),
    })[k] || t("operand") + " " + k.slice(-1);
  const requestJSON = (path, body, signal) =>
    fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
      cache: "no-store",
      credentials: "omit",
    });
  function warn(code = "") {
    el("warning").hidden = !code;
    el("warning").textContent = code
      ? t(
          code === "page"
            ? "invalidPage"
            : code === "question"
              ? "invalidQuestion"
              : code,
        )
      : "";
  }
  function fileData(file) {
    return new Promise((ok, no) => {
      const x = new FileReader();
      x.onload = () => ok(x.result);
      x.onerror = () => no(Error("input"));
      x.readAsDataURL(file);
    });
  }
  function pad(id, limit) {
    const isPage = id === "paper";
    const wrap = el(id),
      edit = make("textarea"),
      bar = make("div", undefined, "filebar"),
      attach = make("div", undefined, "attachment");
    const file = make("input"),
      upload = make("button"),
      clear = make("button", undefined, "remove"),
      channel = make("select"),
      count = make("span"),
      caption = make("span");
    const buttonText = make("span");
    let attachment = null,
      version = 0;
    wrap.className = "pad";
    edit.autocomplete = "off";
    edit.spellcheck = false;
    edit.setAttribute("autocorrect", "off");
    edit.setAttribute("autocapitalize", "off");
    file.type = "file";
    file.hidden = true;
    file.accept =
      ".png,.jpg,.jpeg,.webp,.eqg,.eqr,.txt,.json,image/png,image/jpeg,image/webp";
    upload.append(icon("upload"), buttonText);
    for (const k of ["text", "ids"]) channel.append(new Option("", k));
    attach.tabIndex = 0;
    attach.hidden = true;
    bar.append(upload, channel, clear, count);
    wrap.append(edit, file, attach, bar);
    const picker = make("div", undefined, "sheet-picker"),
      fileTitle = make("strong"),
      notice = make("small"),
      pageLabel = make("label"),
      number = make("input"),
      openPage = make("button"),
      total = make("span");
    let picked = null;
    if (isPage) {
      picker.hidden = true;
      file.accept += ",.pdf,application/pdf";
      number.type = "number";
      number.inputMode = "numeric";
      number.min = "1";
      number.step = "1";
      number.required = true;
      pageLabel.htmlFor = number.id = "sheet-number";
      openPage.type = "button";
      picker.append(fileTitle, pageLabel, number, total, openPage, notice);
      wrap.insertBefore(picker, edit);
      number.oninput = () => {
        if (attachment) set(null, true, picked);
        else warn();
      };
      number.onkeydown = (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          e.stopPropagation();
          if (!flight && !attachment) openPage.click();
        }
      };
      openPage.onclick = async () => {
        if (!picked || flight || attachment) return;
        if (!number.reportValidity()) return;
        const n = number.valueAsNumber,
          pdf = picked,
          guard = ++epoch;
        const controller = new AbortController();
        flight = controller;
        clearResult();
        warn();
        controls();
        work("pdfLoad");
        try {
          const data = (await fileData(pdf)).split(",")[1];
          const res = await requestJSON(
            "/answer",
            {
              mode: "raster",
              document: fieldBlob(data),
              number: n,
            },
            controller.signal,
          );
          const msg = JSON.parse(await res.text());
          if (!res.ok || msg.error) throw Error(msg.error || "pdf");
          const { image, info } = msg.result;
          if (info.number !== n || info.pages < n || info.dpi !== 144 || !image)
            throw Error("pdf");
          const original = await crypto.subtle.digest(
            "SHA-256",
            await pdf.arrayBuffer(),
          );
          if (hex(original) !== info.pdf) throw Error("digest");
          await verifyInk({ [info.raster]: image }, {});
          if (guard !== epoch || controller.signal.aborted) return;
          total.textContent = "/ " + info.pages;
          number.max = String(info.pages);
          set(
            {
              name: pdf.name + " · " + n + " / " + info.pages,
              picture: imageURL(image),
              field: fieldBlob(image),
              pdf: info,
            },
            true,
            pdf,
          );
        } catch (e) {
          if (guard === epoch && !controller.signal.aborted) warn(e.message);
        } finally {
          flight = null;
          clearResult();
          controls();
        }
      };
    }
    function translate() {
      const label = isPage ? t("page") : t("question");
      edit.setAttribute("aria-label", label);
      channel.setAttribute(
        "aria-label",
        label + " · " + t("text") + " / " + t("ids"),
      );
      upload.setAttribute("aria-label", label + " · " + t("file"));
      clear.setAttribute("aria-label", label + " · " + t("remove"));
      edit.placeholder =
        channel.value === "ids"
          ? t("idPrompt")
          : isPage
            ? t("paste")
            : t("prompt");
      buttonText.textContent = t("file");
      if (isPage) {
        pageLabel.textContent = L("Page", "页码");
        openPage.textContent = L("Open page", "打开该页");
        notice.textContent = L(
          "Trusted PDFs up to 16 MiB. Only visible page pixels go to the reader.",
          "仅处理 16 MiB 以内的可信 PDF。模型只读取可见页面像素。",
        );
      }
      clear.textContent = t("remove");
      for (const o of channel.options) o.textContent = t(o.value);
      update();
    }
    function update() {
      const n = Array.from(edit.value).length;
      count.classList.toggle("over", channel.value === "text" && n > limit);
      count.textContent = attachment
        ? ""
        : channel.value === "ids"
          ? "JSON"
          : n.toLocaleString() + " / " + limit.toLocaleString();
      edit.hidden = channel.hidden = !!attachment || !!picked;
      attach.hidden = !attachment;
      clear.hidden = !attachment && !picked;
      count.hidden = !!picked;
      picker.hidden = !picked;
      openPage.hidden = !!attachment;
    }
    function notify() {
      if (isPage) {
        example = null;
        prior = null;
      }
      clearResult();
      warn();
      update();
      controls();
    }
    function set(src, inform = true, pdf = null) {
      ++version;
      if (picked !== pdf) {
        fileTitle.textContent = pdf?.name || "";
        total.textContent = "";
        number.removeAttribute("max");
        number.value = "1";
      }
      picked = pdf;
      attachment = null;
      file.value = "";
      edit.value = "";
      channel.value = "text";
      attach.replaceChildren();
      if (src?.field.kind === "pixels") {
        attachment = src;
        if (src.picture || src.thumb) {
          const im = make("img");
          im.alt = src.name;
          im.src = src.picture || imageURL(src.thumb);
          attach.append(im);
        }
        caption.textContent = src.name;
        attach.append(caption);
      } else if (src) {
        edit.value = src.field.data;
        channel.value = src.field.kind;
      }
      translate();
      if (inform) notify();
    }
    async function use(file) {
      if (flight || !file) return;
      const token = ++version,
        when = epoch;
      const valid = () => token === version && when === epoch && !flight;
      try {
        if (file.size > 16777216 || !file.size) throw Error("size");
        const name = file.name.toLowerCase();
        if (
          isPage &&
          (name.endsWith(".pdf") || file.type === "application/pdf")
        ) {
          set(null, true, file);
          number.select();
          number.focus();
          return;
        }
        if (/\.(txt|json)$/.test(name)) {
          const data = new TextDecoder("utf-8", { fatal: true }).decode(
            await file.arrayBuffer(),
          );
          if (valid())
            set({
              name: file.name,
              field: { kind: name.endsWith(".json") ? "ids" : "text", data },
            });
        } else {
          if (
            !/\.(png|jpg|jpeg|webp|eqg|eqr)$/.test(name) &&
            !/^image\/(png|jpeg|webp)$/.test(file.type)
          )
            throw Error("unsupported");
          const buf = await fileData(file);
          if (valid())
            set({
              name: file.name,
              field: fieldBlob(buf.split(",")[1]),
              picture: /\.(eqg|eqr)$/.test(name) ? null : buf,
            });
        }
      } catch (e) {
        if (valid()) {
          warn(e.message);
          clearResult();
        }
      }
    }
    upload.onclick = () => file.click();
    file.onchange = () => {
      const f = file.files[0];
      file.value = "";
      use(f);
    };
    clear.onclick = () => {
      set(null);
      edit.focus();
    };
    edit.oninput = () => {
      version++;
      notify();
    };
    channel.onchange = () => {
      version++;
      translate();
      notify();
      edit.focus();
    };
    wrap.ondragover = (e) => {
      e.preventDefault();
      if (!flight) wrap.classList.add("hover");
    };
    wrap.ondragleave = () => wrap.classList.remove("hover");
    wrap.ondrop = (e) => {
      wrap.classList.remove("hover");
      if (e.dataTransfer.files.length) {
        e.preventDefault();
        use(e.dataTransfer.files[0]);
      }
    };
    wrap.onpaste = (e) => {
      const f = e.clipboardData.files[0];
      if (f) {
        e.preventDefault();
        use(f);
      } else if (attachment && !flight) {
        const data = e.clipboardData.getData("text/plain");
        if (data) {
          e.preventDefault();
          set({ field: { kind: "text", data } });
        }
      }
    };
    return {
      set,
      translate,
      edit,
      channel,
      focus: () => (attachment ? attach : edit).focus(),
      src: () => attachment,
      pending: () => !!picked && !attachment,
      data: () =>
        attachment?.field || { kind: channel.value, data: edit.value },
      disable: (state) => {
        for (const x of [upload, edit, channel, clear, file, number, openPage])
          x.disabled = state;
      },
    };
  }
  const page = pad("paper", 4096),
    questionBox = pad("askbox", 256);
  function displayMode(ready, running) {
    const book = ready && model() === "history";
    for (const id of ["paper", "example", "try"]) el(id).hidden = book;
    el("books").hidden = !book;
    el("volume").disabled = !book || running;
    el("next").hidden = book || !example;
    el("carry").hidden = book || !companion || !page.data().data.trim();
    el("passage").querySelector("span").textContent = t(
      book ? "bookInput" : "page",
    );
    el("waiting").querySelector("h3").textContent = t(
      book ? "bookEmpty" : "empty",
    );
    el("waiting").querySelector("p").textContent = t(
      book ? "formNote" : "emptyNote",
    );
    if (questionBox.channel.value === "text")
      questionBox.edit.placeholder = t(book ? "bookHint" : "prompt");
    if (book && !running)
      el("submit").querySelector("span").textContent = t("bookAction");
  }
  function leaveBooks() {
    if (model() === "history") {
      el("model").value = d.default;
      example = null;
      resetPrior();
    }
  }
  function controls() {
    const running = !!flight,
      ready = !!d;
    for (const x of [page, questionBox]) x.disable(running || !ready);
    for (const name of [
      "lang",
      "model",
      "example",
      "try",
      "back",
      "next",
      "carry",
      "follow",
    ])
      el(name).disabled = running || !ready;
    el("submit").disabled = !ready;
    el("submit").replaceChildren(
      make("span", t(running ? "stop" : "submit")),
      icon(running ? "stop" : "arr"),
    );
    el("submit").classList.toggle("abort", running);
    el("next").hidden = !example;
    el("resume").hidden = !ready || !props().bookmark;
    el("resume").disabled = running;
    el("antecedent").hidden = !prior || !ready || !props().previous;
    el("last").textContent = prior ? prior.name : "";
    el("talk").hidden = el("back").hidden = !companion;
    displayMode(ready, running);
    if (ready) {
      const p = props(),
        experimental = p.research;
      el("purpose").textContent =
        (experimental ? t("research") + " · " : "") +
        (cn ? p.purpose_zh : p.purpose);
      el("purpose").classList.toggle("research", !!experimental);
    }
  }
  function translate() {
    win.lang = cn ? "zh-Hans" : "en";
    shadow
      .querySelectorAll("[data-t]")
      .forEach((x) => (x.textContent = t(x.dataset.t)));
    el("lang").textContent = cn ? "English" : "中文";
    el("lang").setAttribute("aria-label", t("langName"));
    for (const x of [page, questionBox]) x.translate();
    for (const o of el("model").options) {
      const spec = d.readers[o.value];
      o.textContent =
        (spec.research ? t("research") + " · " : "") +
        (cn ? spec.title_zh : spec.title);
    }
    controls();
    if (answer) show(answer, false);
  }
  function clearResult() {
    dropClip();
    answer = null;
    paint++;
    el("result").hidden = true;
    el("progress").hidden = true;
    el("waiting").hidden = false;
    el("method").textContent = "";
    el("pageimg").removeAttribute("src");
    el("ticket").removeAttribute("src");
    el("citation").textContent = "";
    for (const id of [
      "ink",
      "transcript",
      "receipt",
      "links",
      "address",
      "coords",
      "finding",
      "notes",
    ])
      el(id).replaceChildren();
    for (const id of ["tile", "overlay"]) {
      const x = el(id);
      x.getContext("2d").clearRect(0, 0, x.width, x.height);
    }
    releaseLinks();
  }
  function clearAll() {
    stop();
    epoch++;
    prior = null;
    example = null;
    page.set(null, false);
    questionBox.set(null, false);
    el("follow").checked = true;
    el("details").open = false;
    warn();
    clearResult();
    controls();
  }
  function resetPrior() {
    prior = null;
    el("follow").checked = true;
    el("antecedent").hidden = true;
    el("last").textContent = "";
  }
  function focusResult() {
    if (narrow.matches) {
      el("output").scrollIntoView({ block: "start" });
      el("output").focus({ preventScroll: true });
    }
  }
  function work(state) {
    el("progress").hidden = false;
    el("waiting").hidden = true;
    el("state").textContent = t(state);
  }
  async function sample() {
    if (flight) return;
    const guard = ++epoch;
    clearResult();
    warn();
    flight = new AbortController();
    controls();
    work("loading");
    try {
      const res = await fetch("/example", {
        signal: flight.signal,
        cache: "no-store",
      });
      if (!res.ok) throw Error("input");
      const data = await res.json();
      if (guard !== epoch) return;
      resetPrior();
      page.set(sampleFile(data.page), false);
      questionBox.set(sampleFile(data.first), false);
      example = data.next;
      el("model").value = d.default;
      clearResult();
      el("paper").scrollIntoView({ block: "nearest" });
    } catch (e) {
      clearResult();
      if (!flight.signal.aborted) warn("network");
    } finally {
      flight = null;
      controls();
    }
  }

  function interval(entry) {
    return entry.start + 1 + "–" + entry.stop;
  }
  function info(r) {
    const names = [
      t("nativeOnly"),
      model(),
      t(r.input) + " / " + t(r.question_input),
      r.release,
    ];
    if (r.memory)
      names.push(
        L("Previous focus", "上一问的位置权重") +
          " · " +
          {
            first: L("New page", "新页面"),
            replayed: L("One question replayed", "重读上一问"),
            certified: L(
              "From the image. Confidence is approximate.",
              "来自位置图。置信度为近似值。",
            ),
            recovered: L(
              "Reconstructed using the saved glyphs",
              "使用保存的字形重建",
            ),
          }[r.memory.route],
      );
    const timings = [
      (1000 * r.restore_s).toFixed(0),
      (1000 * r.warm_s).toFixed(0),
    ];
    const lines = [
      names.join("\n"),
      L("Restore / read", "加载 / 阅读") + "   " + timings.join(" / ") + " ms",
      L("Windows", "窗口数") + "   " + r.windows,
      L("Action", "动作") +
        "   " +
        t(r.action === "read" ? "number" : r.action),
    ];
    if (r.document)
      lines.push(
        "PDF  " +
          r.document.number +
          " / " +
          r.document.pages +
          "  ·  " +
          r.document.dpi +
          " dpi\n" +
          r.document.pdf,
      );
    if (r.gate)
      lines.push(
        L("Evidence score / cutoff", "证据分数 / 阈值") +
          "   " +
          r.gate.score.toFixed(3) +
          " / " +
          r.gate.threshold.toFixed(3),
      );
    if (Number.isFinite(r.mass))
      lines.push(
        L("Selected model mass, uncalibrated", "模型给出的质量，未经校准") +
          "   " +
          r.mass.toPrecision(6),
      );
    if (r.candidates !== undefined)
      lines.push(L("Number positions", "数字位置") + "   " + r.candidates);
    for (const [k, v] of Object.entries(r.strips)) {
      lines.push(
        "",
        displayName(k) + " · " + v.marks + " " + t("mark"),
        "EQG  " + v.packet,
        "PNG  " + v.png,
      );
    }
    return lines.join("\n");
  }
  let objectURLs = [];
  function releaseLinks() {
    for (const url of objectURLs) URL.revokeObjectURL(url);
    objectURLs = [];
  }
  async function pairedBytes([raw, proposed]) {
    // The page can be made before any question. Keep the two fields separate.
    const length = 16 + raw.length + proposed.length;
    if (length + 32 > 16777216) throw Error("limit");
    const record = new Uint8Array(length + 32);
    record.set(new TextEncoder().encode("eqread01"));
    const frame = new DataView(record.buffer);
    frame.setUint32(8, raw.length);
    frame.setUint32(12, proposed.length);
    record.set(raw, 16);
    record.set(proposed, 16 + raw.length);
    const sig = await crypto.subtle.digest(
      "SHA-256",
      record.subarray(0, length),
    );
    record.set(new Uint8Array(sig), length);
    return record;
  }
  function pairOf(r, key) {
    if (!globalThis.crypto?.subtle || r?.reader !== "printed") return null;
    const { page, view, capture, question } = r.strips;
    const fields =
      ["page", "view"].includes(key) && ["image", "paired"].includes(r.input)
        ? [page, view || page]
        : ["question", "capture"].includes(key) && capture
          ? [capture, question]
          : null;
    if (!fields || fields[0].marks !== fields[1].marks) return null;
    return fields.map((x) => bytes(r.blobs[x.packet]));
  }
  function saveOptions() {
    const key = el("export").value,
      a = answer.strips[key],
      links = el("links");
    releaseLinks();
    links.replaceChildren();
    function save(title, ext, buffer, mime) {
      const a = make("a"),
        b = URL.createObjectURL(new Blob([buffer], { type: mime }));
      objectURLs.push(b);
      a.download = "EquiSymbol-" + key + ext;
      a.href = b;
      a.append(icon("down"), make("span", title));
      links.append(a);
    }
    save(
      "EQG",
      ".eqg",
      bytes(answer.blobs[a.packet]),
      "application/octet-stream",
    );
    const pair = pairOf(answer, key);
    if (pair) {
      const generation = objectURLs;
      pairedBytes(pair)
        .then((record) => {
          if (objectURLs !== generation) return;
          save(
            L("Both views · EQR", "双层字形 · EQR"),
            ".eqr",
            record,
            "application/octet-stream",
          );
        })
        .catch((e) => {
          if (objectURLs === generation) {
            links.append(
              make(
                "span",
                e.message === "limit"
                  ? L("Both views exceed 16 MiB.", "两层字形合计超过 16 MiB。")
                  : t("digest"),
              ),
            );
          }
        });
    }
    save("PNG", ".png", bytes(answer.blobs[a.png]), "image/png");
    if (a.framed)
      save(
        t("ruler"),
        "-framed.png",
        bytes(answer.blobs[a.framed]),
        "image/png",
      );
    if (a.addresses)
      save("IDs", ".json", JSON.stringify(a.addresses), "application/json");
    if (a.text !== null)
      save("TXT", ".txt", a.text, "text/plain;charset=utf-8");
    if (answer.bookmark) {
      save(
        L("Bookmark", "书签"),
        "-memory.eqm",
        JSON.stringify(answer.bookmark),
        "application/octet-stream",
      );
      save(
        L("Focus PNG", "位置权重 PNG"),
        "-focus.png",
        bytes(answer.bookmark.focus),
        "image/png",
      );
    }
    const { blobs, ...record } = answer;
    save(
      t("receipt"),
      "-regions.json",
      JSON.stringify(
        {
          format: "EquiSymbol/Lens/1",
          export: key,
          indexing: "zero-based [start, stop), boxes [x0,y0,x1,y1)",
          ...record,
        },
        null,
        2,
      ),
      "application/json",
    );
  }
  // A saved page is separate from the export selector for an individual strip.
  el("leaf").onclick = () => {
    const current = answer;
    if (!current) return;
    try {
      const spec = d.readers[current.reader];
      const html = window.EquiSymbolReadingFile(current, {
        cn,
        t,
        L,
        displayName,
        reader:
          (spec.research ? t("research") + " · " : "") +
          (cn ? spec.title_zh : spec.title),
        info: info(current),
        summary: findSelection(current),
      });
      const url = URL.createObjectURL(html);
      const link = make("a");
      link.href = url;
      link.download = "EquiSymbol-reading.html";
      link.click();
      // Let the browser claim the download before discarding its memory.
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    } catch (e) {
      warn(e?.message === "leafLimit" ? "leafLimit" : "digest");
    }
  };
  function findSelection(r) {
    const loc = r.locations;
    const parts = [];
    if (loc.length)
      parts.push(
        loc
          .map(
            (item) =>
              (item.kind === "operand"
                ? t("operand") + " " + item.operand
                : t(item.kind === "quote" ? "quotation" : item.kind)) +
              " · " +
              interval(item),
          )
          .join("   /   "),
      );
    if (r.input === "paired" || r.question_input === "paired")
      parts.push(
        L(
          "Using the reading supplied with the crops. Check both views. Boxes refer to the new contact sheet.",
          "模型使用文件中保存的读法。请对照两层字形，选框指向重新排版的原始字形。",
        ),
      );
    if (r.changed.length)
      parts.push(
        L(
          "Different readings on " +
            r.changed.length +
            " marks. Compare both views.",
          "有 " + r.changed.length + " 个字形的读法有变化。请对比两种视图。",
        ),
      );
    if (!loc.length)
      parts.push(
        L("This reply has no selected span.", "此回答没有对应原文的选区。"),
      );
    if (r.memory?.used_focus)
      parts.push(
        r.memory.changed_choice
          ? L(
              "The previous focus changed the choice. This does not establish correctness.",
              "上一问的关注位置改变了本次选择，仍需核对。",
            )
          : L(
              "The same selection wins with or without previous focus.",
              "无论是否使用上一问的位置权重，模型的选择都相同。",
            ),
      );
    if (r.used_previous) parts.push(t("followUsed"));
    if (!r.used_previous && r.offered_previous) parts.push(t("followIgnored"));
    return parts.join("\n");
  }
  function zoom(factor = 1) {
    scale = Math.max(1, Math.min(5, factor));
    el("sheet").style.width = 100 * scale + "%";
    el("reset").textContent = Math.round(100 * scale) + "%";
    el("less").disabled = scale === 1;
    el("more").disabled = scale >= 5;
    focusMark();
  }
  function focusMark() {
    if (!answer || !activePlane || !answer.strips[activePlane]) return;
    const box = answer.strips[activePlane].boxes[pointer];
    const img = el("pageimg"),
      port = el("viewport");
    if (!box || !img.naturalWidth || !img.naturalHeight) return;
    port.scrollLeft =
      (((box[0] + box[2]) / 2) * img.width) / img.naturalWidth -
      port.clientWidth / 2;
    port.scrollTop =
      (((box[1] + box[3]) / 2) * img.height) / img.naturalHeight -
      port.clientHeight / 2;
  }
  function inspect(i, move = false) {
    if (!answer) return;
    const view = answer.strips[activePlane],
      img = el("pageimg"),
      overlay = el("overlay");
    if (!view || !img.naturalWidth) return;
    pointer = Math.min(view.marks - 1, Math.max(0, i));
    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    const bx = view.boxes;
    if (["page", "view"].includes(activePlane)) {
      for (const loc of [...answer.locations].sort(
        (a, b) => Number(b.kind === "support") - Number(a.kind === "support"),
      )) {
        ctx.fillStyle = loc.kind === "support" ? "#f0b94f5c" : "#2abe9473";
        for (let j = loc.start; j < loc.stop; j++) {
          const [x, y, r, b] = bx[j];
          ctx.fillRect(x, y, r - x, b - y);
        }
      }
      const trace = ribbons.get(answer);
      if (trace) {
        const peak = Math.max(...trace);
        for (let j = 0; j < trace.length; j++) {
          if (!trace[j]) continue;
          const [x, y, r, b] = bx[j];
          ctx.fillStyle = "#1d6593";
          ctx.globalAlpha = Math.sqrt(trace[j] / peak);
          ctx.fillRect(x, y, r - x, Math.max(2, (b - y) * 0.16));
        }
        ctx.globalAlpha = 1;
      }
      ctx.fillStyle = "#cf543f";
      for (const j of answer.changed) {
        const [x, y, r, b] = bx[j];
        ctx.fillRect(x, b - 2, r - x, 2);
      }
    }
    if (anchor !== null) {
      clipUpdate();
      ctx.fillStyle = "#6594e066";
      for (
        let j = Math.min(anchor, pointer);
        j <= Math.max(anchor, pointer);
        j++
      ) {
        const [x, y, r, b] = bx[j];
        ctx.fillRect(x, y, r - x, b - y);
      }
    }
    const [x, y, right, bottom] = bx[pointer],
      w = right - x,
      h = bottom - y;
    ctx.lineWidth = Math.max(1.3, img.naturalWidth / 640);
    ctx.strokeStyle = "#11564a";
    ctx.strokeRect(x, y, w, h);
    const canvas = el("tile"),
      ctx2 = canvas.getContext("2d");
    ctx2.imageSmoothingEnabled = false;
    ctx2.clearRect(0, 0, canvas.width, canvas.height);
    const ratio = 104 / Math.max(w, h, 1);
    if (w > 0 && h > 0)
      ctx2.drawImage(
        img,
        x,
        y,
        w,
        h,
        (120 - ratio * w) / 2,
        (120 - ratio * h) / 2,
        ratio * w,
        ratio * h,
      );
    el("address").textContent =
      L("Mark ", "字形 ") + (pointer + 1) + " / " + view.marks;
    el("coords").textContent =
      "(" + x + ", " + y + ") · " + w + " × " + h + " px";
    const trace = ribbons.get(answer);
    const onPage = trace && (activePlane === "page" || activePlane === "view");
    el("dot").textContent = onPage
      ? L("Mark ", "字形 ") +
        (pointer + 1) +
        " · " +
        ((trace[pointer] * 100) / 65535).toFixed(3) +
        "%"
      : "";
    el("before").disabled = pointer === 0;
    el("after").disabled = pointer + 1 === view.marks;
    if (move) focusMark();
  }
  async function display(key) {
    dropClip();
    const ver = ++paint;
    activePlane = key;
    const meta = answer.strips[key],
      photo = el("pageimg");
    const original = ["page", "view"].includes(key);
    const legend = el("legend");
    legend.replaceChildren();
    if (original) {
      const kinds = answer.locations.some((v) => v.kind !== "support")
        ? ["quotation"]
        : [];
      if (answer.locations.some((v) => v.kind === "support"))
        kinds.push("support");
      if (answer.changed.length) kinds.push("changed");
      if (ribbons.has(answer)) kinds.push("focus");
      for (const k of kinds) legend.append(make("span", t(k), k));
    }
    el("readback").querySelector("summary").textContent = L(
      "Read as text",
      "查看文字",
    );
    el("readback").querySelector("p").textContent =
      meta.text === null ? t("blocked") : meta.text;
    el("readback").open = false;
    if (!legend.childNodes.length)
      legend.textContent = meta.marks + " " + t("mark");
    photo.alt = displayName(key);
    photo.src = imageURL(answer.blobs[meta.png]);
    try {
      await photo.decode();
    } catch {
      if (ver === paint) {
        warn("digest");
        clearResult();
        resetPrior();
      }
      return;
    }
    if (!answer || ver !== paint) return;
    const c = el("overlay");
    c.width = photo.naturalWidth;
    c.height = photo.naturalHeight;
    let focus = original
      ? (
          answer.locations.find((l) => l.kind !== "support") ||
          answer.locations[0]
        )?.start
      : 0;
    if (focus == null) focus = 0;
    pointer = Math.min(meta.marks - 1, focus);
    zoom(1);
    inspect(pointer);
  }
  el("overlay").addEventListener("click", (e) => {
    if (!answer || !activePlane) return;
    const c = el("overlay"),
      rect = c.getBoundingClientRect(),
      x = ((e.clientX - rect.left) * c.width) / rect.width,
      y = ((e.clientY - rect.top) * c.height) / rect.height;
    let best = Infinity,
      chosen = 0;
    answer.strips[activePlane].boxes.forEach(([a, b, r, d], j) => {
      const distance =
        Math.max(a - x, x - r, 0) ** 2 + Math.max(b - y, y - d, 0) ** 2;
      if (distance < best) {
        best = distance;
        chosen = j;
      }
    });
    inspect(chosen);
  });
  el("less").onclick = () => zoom(scale / 1.45);
  el("more").onclick = () => zoom(scale * 1.45);
  el("reset").onclick = () => zoom(1);
  el("before").onclick = () => inspect(pointer - 1, true);
  el("after").onclick = () => inspect(pointer + 1, true);
  el("plane").onchange = (e) => display(e.target.value);
  el("export").onchange = saveOptions;
  function reuse(k = "answer") {
    const s = answer.strips[k];
    return {
      name: displayName(k) + " · EQG",
      field: fieldBlob(answer.blobs[s.packet]),
      mode: "ask",
      thumb: answer.blobs[s.png],
    };
  }
  const keepPage = make("button");
  keepPage.id = "keeppage";
  keepPage.dataset.t = "keepPage";
  keepPage.hidden = true;
  el("usepage").before(keepPage);
  keepPage.onclick = async () => {
    const source = answer,
      fields = pairOf(source, "page");
    if (!fields || flight) return;
    keepPage.disabled = true;
    try {
      const file = new Blob([await pairedBytes(fields)], {
        type: "application/octet-stream",
      });
      const data = await fileData(file);
      if (answer !== source || flight) return;
      example = null;
      // Preserve the previous question, never the previous answer.
      page.set(
        {
          field: fieldBlob(data.split(",")[1]),
          name: L("Same page · EQR", "同一原文 · EQR"),
        },
        false,
      );
      questionBox.set(null);
      questionBox.focus();
      el("paper").scrollIntoView({ block: "nearest" });
    } catch (e) {
      if (answer === source) warn(e.message === "limit" ? "size" : "digest");
    } finally {
      keepPage.disabled = false;
    }
  };
  el("usepage").onclick = () => {
    leaveBooks();
    const item = reuse();
    item.picture = imageURL(item.thumb);
    questionBox.set(null, false);
    page.set(item);
    questionBox.focus();
    el("paper").scrollIntoView({ block: "nearest" });
  };
  el("usequestion").onclick = () => {
    const item = reuse();
    item.picture = imageURL(item.thumb);
    resetPrior();
    questionBox.set(item);
    questionBox.focus();
  };
  el("copy").onclick = async () => {
    const entry = answer?.strips.answer;
    if (entry?.text == null) return;
    try {
      await navigator.clipboard.writeText(entry.text);
      el("copy").querySelector("span").textContent = t("copied");
    } catch {
      warn("clip");
    }
  };
  function show(record, move = true) {
    const r = record,
      s = r.strips.answer;
    answer = r;
    drawRibbon();
    el("progress").hidden = el("waiting").hidden = true;
    el("result").hidden = false;
    el("method").textContent = t(r.action === "read" ? "number" : r.action);
    const img = make("img");
    if (s) {
      img.src = imageURL(r.blobs[s.png]);
      img.alt = t("answer");
      if (s.marks > 12) img.className = "long";
    }
    el("citation").hidden = el("ticket").hidden = !r.book;
    if (r.book) {
      const b = r.book;
      img.className = "drawings";
      el("ticket").src = imageURL(r.blobs[b.prompt]);
      el("citation").textContent =
        b.focus +
        " · " +
        b.volume +
        " · " +
        L("PDF page ", "PDF 第 ") +
        b.number +
        " / " +
        b.count;
    }
    el("ink").replaceChildren(...(s ? [img] : []));
    el("ink").hidden = !s;
    el("transcript").textContent = !s
      ? L(
          "The reader found too little support to quote an answer. Check the page below or ask a more specific question.",
          "读者没有找到充分依据，未摘录答案。可以核对下方原文，或问得更具体。",
        )
      : s.text === null
        ? t("blocked")
        : s.text;
    el("transcript").classList.toggle("opaque", s?.text == null);
    el("copy").hidden = s?.text == null;
    keepPage.hidden =
      !globalThis.crypto?.subtle ||
      r.reader !== "printed" ||
      r.input !== "image";
    el("usepage").hidden = el("usequestion").hidden = !s;
    el("talk").disabled = !s;
    el("copy").querySelector("span").textContent = t("copy");
    el("notes").textContent =
      (s ? s.marks + " " + t("mark") + " · " + t("status") : t("declined")) +
      " · " +
      Math.round(r.seconds * 1000).toLocaleString() +
      " ms";
    el("finding").textContent = findSelection(r);
    el("receipt").textContent = t("receiptCopy") + "\n" + info(r);
    el("usequestion").disabled = !s || s.marks > 256;
    const items = Object.keys(r.strips),
      keys = [
        "page",
        "view",
        "capture",
        "question",
        "answer",
        "original",
        ...items.filter((x) => x.startsWith("operand")),
      ].filter((k) => r.strips[k]);
    for (const id of ["plane", "export"]) {
      const keep = move ? null : el(id).value;
      el(id).replaceChildren(...keys.map((k) => new Option(displayName(k), k)));
      el(id).value = keys.includes(keep)
        ? keep
        : id === "plane" || !s
          ? "page"
          : "answer";
    }
    saveOptions();
    display(el("plane").value);
    if (move) focusResult();
  }
  const ribbons = new WeakMap();
  // PNG filter 0, one 16-bit grey row, no metadata. Read the PNG samples
  // directly to avoid losing low ink values in the browser's 8-bit canvas.
  async function traceRibbon(r) {
    const x = r.bookmark;
    await checkBookmark(x);
    if (x.n !== r.strips.page.marks || x.last !== r.strips.question.marks)
      throw Error("digest");
    if (!globalThis.DecompressionStream) return;
    const a = bytes(x.focus);
    const stream = new Blob([a.slice(41, -16)])
      .stream()
      .pipeThrough(new DecompressionStream("deflate"));
    const buffer = await new Response(stream).arrayBuffer();
    const data = new DataView(buffer);
    if (buffer.byteLength !== 1 + x.n * 2 || data.getUint8(0) !== 0)
      throw Error("digest");
    const row = Uint16Array.from(
      { length: x.n },
      (_, i) => 65535 - data.getUint16(1 + 2 * i),
    );
    if (row.reduce((n, j) => n + j, 0) !== 65535) throw Error("digest");
    ribbons.set(r, row);
  }
  async function checkBookmark(x) {
    if (
      !x ||
      x.format !== "EquiSymbol/Focus/1" ||
      !Number.isInteger(x.n) ||
      x.n < 1 ||
      x.n > 4096 ||
      typeof x.focus !== "string" ||
      x.focus.length > 12000
    )
      throw Error("bookmarkError");
    // The canonical record has only ASCII fields and integers.
    const ordered = Object.create(null);
    for (const k of Object.keys(x).sort()) if (k !== "check") ordered[k] = x[k];
    const hash = async (v) => hex(await crypto.subtle.digest("SHA-256", v));
    if (
      (await hash(new TextEncoder().encode(JSON.stringify(ordered)))) !==
        x.check ||
      (await hash(bytes(x.focus))) !== x.raster
    )
      throw Error("bookmarkError");
  }
  el("resume").onclick = () => el("memoryfile").click();
  el("memoryfile").onchange = async () => {
    const input = el("memoryfile"),
      file = input.files[0],
      ver = epoch,
      old = page.data();
    input.value = "";
    if (flight || !file) return;
    const same = () =>
      !flight &&
      epoch === ver &&
      model() === "english" &&
      old.data === page.data().data;
    try {
      if (!old.data.trim() || page.pending()) throw Error("pageFirst");
      if (!file.size || file.size > 2097152) throw Error("size");
      const data = JSON.parse(await file.text());
      await checkBookmark(data);
      if (!same()) return;
      prior = { field: { kind: "bookmark", data }, name: file.name };
      el("follow").checked = true;
      clearResult();
      warn();
      controls();
      questionBox.focus();
    } catch (e) {
      if (same()) {
        resetPrior();
        controls();
        warn(
          e.message === "pageFirst" || e.message === "size"
            ? e.message
            : "bookmarkError",
        );
      }
    }
  };
  function drawRibbon() {
    const row = ribbons.get(answer);
    const pane = el("focus-panel");
    pane.hidden = !row;
    if (!row) return;
    const canvas = el("positions");
    const n = row.length,
      peak = Math.max(...row);
    canvas.width = Math.min(n, 900);
    canvas.height = 54;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#1d6593";
    for (let i = 0; i < n; i++)
      if (row[i]) {
        const h = Math.max(1, Math.ceil(51 * Math.sqrt(row[i] / peak)));
        ctx.fillRect(Math.floor((i * canvas.width) / n), 54 - h, 1, h);
      }
    el("toPeak").textContent =
      L("Inspect peak", "查看峰值") + " · " + (row.indexOf(peak) + 1);
    el("focus-note").textContent = L(
      "Position weight passed to the next question. Height shows its square root. Check the quotation separately.",
      "传给下一问的位置权重。高度对应权重的平方根，请另外核对引文。",
    );
  }
  async function goTo(i) {
    const current = answer;
    if (!current) return;
    if (activePlane !== "page" || !el("pageimg").naturalWidth) {
      el("plane").value = "page";
      await display("page");
    }
    if (answer === current && activePlane === "page") inspect(i, true);
  }
  el("positions").onclick = (e) => {
    if (!answer) return;
    const rect = el("positions").getBoundingClientRect();
    goTo(
      Math.floor((answer.bookmark.n * (e.clientX - rect.left)) / rect.width),
    );
  };
  el("toPeak").onclick = () => {
    const v = ribbons.get(answer);
    if (v) goTo(v.indexOf(Math.max(...v)));
  };
  async function validate(r, key) {
    if (
      r.native !== true ||
      r.reader !== key ||
      r.release !== d.readers[key].pin ||
      !r.strips.page ||
      (!r.strips.answer &&
        !(
          d.readers[key].can_decline &&
          r.action === "declined" &&
          !r.locations.length &&
          !r.strips.original
        )) ||
      (d.readers[key].can_decline &&
        r.action === "declined" &&
        !!r.strips.answer) ||
      (key === "history"
        ? !r.book || !r.blobs[r.book.prompt]
        : !r.strips.question)
    )
      throw Error("digest");
    if (d.readers[key].bookmark) await traceRibbon(r);
    await verifyInk(r.blobs, r.strips);
  }
  const hex = (hash) =>
    Array.from(new Uint8Array(hash), (b) =>
      b.toString(16).padStart(2, "0"),
    ).join("");
  async function verifyInk(blobs, strips) {
    const r = { blobs, strips };
    for (const [pin, str] of Object.entries(r.blobs)) {
      const actual = await crypto.subtle.digest("SHA-256", bytes(str));
      if (hex(actual) !== pin) throw Error("digest");
    }
    for (const m of Object.values(r.strips)) {
      if (
        !r.blobs[m.png] ||
        !r.blobs[m.packet] ||
        (m.framed && !r.blobs[m.framed]) ||
        m.boxes.length !== m.marks ||
        !m.marks
      )
        throw Error("digest");
    }
  }

  let anchor = null,
    temporary = null;
  function dropClip() {
    anchor = null;
    el("rulerbar").hidden = true;
    if (temporary) URL.revokeObjectURL(temporary);
    temporary = null;
    el("downclip").removeAttribute("href");
    el("peek").replaceChildren();
    el("clipok").hidden = true;
    el("clipline").textContent = "";
    el("begin").textContent = L("Select marks", "选取字形");
  }
  function clipUpdate() {
    if (anchor === null || !answer) return;
    el("clipok").hidden = true;
    el("makeclip").disabled = false;
    el("clipline").textContent =
      L("Move to the last mark · ", "点选最后一个字形 · ") +
      (1 + Math.min(anchor, pointer)) +
      "–" +
      (1 + Math.max(anchor, pointer));
  }
  el("begin").onclick = () => {
    if (!answer) return;
    if (anchor !== null) {
      dropClip();
      inspect(pointer);
      return;
    }
    anchor = pointer;
    el("rulerbar").hidden = false;
    el("begin").textContent = L("Deselect", "取消选择");
    clipUpdate();
    inspect(pointer);
  };
  el("makeclip").onclick = async () => {
    if (!answer || anchor === null || flight) return;
    const k = activePlane,
      from = answer.strips[k].packet;
    const a = anchor,
      b = pointer,
      start = Math.min(a, b),
      stop = Math.max(a, b) + 1,
      when = epoch,
      turn = answer;
    const still = () =>
      answer === turn &&
      activePlane === k &&
      a === anchor &&
      b === pointer &&
      epoch === when;
    el("makeclip").disabled = true;
    try {
      const response = await requestJSON("/answer", {
        mode: "cut",
        start,
        stop,
        packet: fieldBlob(turn.blobs[from]),
      });
      if (!still()) return;
      const msg = JSON.parse(await response.text());
      if (msg.error) throw Error(msg.error);
      const r = msg.result,
        m = r.strip;
      if (
        r.from_packet !== from ||
        r.start !== start ||
        r.stop !== stop ||
        m.marks !== stop - start
      )
        throw Error("digest");
      await verifyInk(r.blobs, { clip: m });
      if (!still()) return;
      if (temporary) URL.revokeObjectURL(temporary);
      temporary = URL.createObjectURL(
        new Blob([bytes(r.blobs[m.packet])], {
          type: "application/octet-stream",
        }),
      );
      el("downclip").href = temporary;
      el("downclip").download =
        "EquiSymbol-" + k + "-" + (start + 1) + "-" + stop + ".eqg";
      const preview = r.blobs[m.png],
        img = make("img");
      img.alt = L("Selected ink", "选取的字形");
      img.src = imageURL(preview);
      el("peek").replaceChildren(img);
      const src = {
        field: fieldBlob(r.blobs[m.packet]),
        picture: img.src,
        name: displayName(k) + " · " + (start + 1) + "–" + stop + " · EQG",
      };
      el("clipok").hidden = false;
      el("clipq").disabled = m.marks > 256;
      el("clipline").textContent = src.name;
      el("clipq").onclick = () => {
        resetPrior();
        questionBox.set(src);
        questionBox.focus();
      };
      el("clipp").onclick = () => {
        questionBox.set(null, false);
        leaveBooks();
        page.set(src);
        questionBox.focus();
      };
    } catch (e) {
      if (still()) {
        el("clipline").textContent = words[e.message]
          ? t(e.message)
          : t("network");
        el("makeclip").disabled = false;
      }
    }
  };

  async function submit() {
    if (flight) return stop();
    if (!d) return;
    const ver = ++epoch,
      key = model(),
      remember = prior && el("follow").checked && props().previous;
    const data = {
      mode: "lens",
      reader: key,
      page: page.data(),
      question: questionBox.data(),
      previous: remember ? prior.field : null,
    };
    warn();
    clearResult();
    resetPrior();
    if (key === "history") {
      data.page = el("volume").value || null;
      if (!data.question.data.trim()) return warn("needQuestion");
    } else if (page.pending()) return warn("renderFirst");
    else if (!data.page.data.trim() || !data.question.data.trim())
      return warn("missing");
    flight = new AbortController();
    controls();
    work("read");
    try {
      const reply = await requestJSON("/answer", data, flight.signal);
      if (!reply.ok) throw Error((await reply.json()).error);
      const stream = reply.body.getReader(),
        decoder = new TextDecoder();
      let buf = "",
        seen = false;
      while (true) {
        const { value, done } = await stream.read();
        buf += decoder.decode(value || new Uint8Array(), { stream: !done });
        const lines = buf.split("\n");
        buf = lines.pop();
        for (const line of lines) {
          if (!line) continue;
          const msg = JSON.parse(line);
          if (msg.error) throw Error(msg.error);
          if (msg.partial && ver === epoch) work(msg.partial);
          if (msg.result) {
            if (seen) throw Error("digest");
            seen = msg.result;
          }
        }
        if (done) break;
      }
      if (!seen || buf) throw Error("network");
      await validate(seen, key);
      if (ver !== epoch || flight.signal.aborted) return;
      if (key !== "history" && page.src()?.pdf) seen.document = page.src().pdf;
      show(seen);
      if (props().previous) {
        const m = seen.strips.question;
        prior = {
          field: seen.bookmark
            ? { kind: "bookmark", data: seen.bookmark }
            : fieldBlob(seen.blobs[m.packet]),
          name: m.text === null ? m.marks + " " + t("mark") : m.text,
        };
      }
    } catch (e) {
      if (ver === epoch) {
        clearResult();
        resetPrior();
        if (!flight.signal.aborted)
          warn(words[e.message] ? e.message : "network");
      }
    } finally {
      flight = null;
      if (!answer) clearResult();
      controls();
    }
  }
  el("submit").onclick = submit;
  el("next").onclick = () => {
    const src = sampleFile(example);
    example = null;
    questionBox.set(src);
    questionBox.focus();
  };
  el("example").onclick = el("try").onclick = sample;
  el("clear").onclick = () => {
    clearAll();
    page.focus();
    win.scrollTop = 0;
  };
  el("volume").onchange = () => {
    clearResult();
    warn();
  };
  el("model").onchange = () => {
    resetPrior();
    clearResult();
    warn();
    controls();
  };
  el("lang").onclick = () => {
    cn = !cn;
    translate();
  };
  win.addEventListener("keydown", (e) => {
    e.stopPropagation();
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !flight) {
      e.preventDefault();
      submit();
    }
  });
  win.oncancel = (e) => {
    e.preventDefault();
    if (flight) stop();
    else if (companion) win.close();
  };
  function bring(src) {
    if (!companion || flight || active) return;
    win.close();
    accept({ ...src, mode: "ask" }, false);
  }
  el("talk").onclick = () => bring(reuse());
  el("carry").onclick = () =>
    bring(page.src() || { name: t("page"), field: page.data() });
  if (companion) {
    const open = () => {
      if (active || !d) return;
      mobileClose();
      cn = zh;
      translate();
      if (session?.source?.field) {
        const src = session.source,
          old = page.data();
        if (old.kind !== src.field.kind || old.data !== src.field.data) {
          leaveBooks();
          clearAll();
          page.set({
            ...src,
            picture: src.picture || (src.thumb ? imageURL(src.thumb) : null),
          });
        }
      }
      win.showModal();
      page.focus();
    };
    const buttons = [
      button("Read", open, "", "eye"),
      button("Read", open, "", "eye"),
    ];
    buttons[0].id = "see-ink";
    buttons[1].id = "read-ink";
    document.getElementById("starts").prepend(buttons[0]);
    document.getElementById("new").after(buttons[1]);
    const update = () => {
      for (const b of buttons) {
        b.querySelector("span").textContent = say(
          "Visual reader",
          "字形阅读器",
        );
        b.disabled =
          !!active || document.getElementById("upload").disabled || !d;
      }
    };
    update();
    new MutationObserver(update).observe(document.getElementById("upload"), {
      attributes: true,
      attributeFilter: ["disabled"],
    });
    new MutationObserver(update).observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["lang"],
    });
    el("back").onclick = () => win.close();
    document.getElementById("erase").addEventListener("click", clearAll);
    window.addEventListener("lens-ready", update);
  }
  window.addEventListener("pagehide", clearAll);
  async function boot() {
    controls();
    if (!companion) win.showModal();
    try {
      const res = await fetch("/about", {
        cache: "no-store",
        credentials: "omit",
      });
      const info = await res.json();
      d = info.lens;
      el("model").replaceChildren(
        ...Object.keys(d.readers).map((k) => new Option(k, k)),
      );
      el("model").value = d.default;
      translate();
      window.dispatchEvent(new Event("lens-ready"));
      if (!companion) {
        el("window").focus();
        win.scrollTop = 0;
      }
    } catch {
      warn("network");
    }
  }
  boot();
})();
