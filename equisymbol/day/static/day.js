"use strict";
const $ = (name) => document.getElementById(name);
const small = matchMedia("(max-width: 920px)");
let zh = navigator.language.startsWith("zh");
let active = null,
  about = null,
  sessions = [],
  session,
  question = null,
  asQuestion = false,
  changing = false;
const say = (en, cn) => (zh ? cn : en);
const words = {
  eye: [
    "No clear lines found. Try a single horizontal text block, or keep the photo for Chat.",
    "未能提取清晰的行。请尝试单栏横排文字，或保留原图用于对话。",
  ],
  replace: [
    "Clear the typed question to use a picture instead.",
    "使用图片提问前请清空文字。",
  ],
  hide: ["Close sidebar", "关闭侧栏"],
  menu: ["Conversations", "会话记录"],
  recent: ["This tab", "当前标签页"],
  fresh: ["New conversation", "新对话"],
  erase: ["Clear all conversations", "清空所有对话"],
  help: ["How it works", "使用说明"],
  save: ["Save conversation as text", "保存对话文本"],
  query: ["Message", "消息"],
  attach: [
    "Attach a page, image, glyphs or PDF",
    "添加页面、图片、字形流或 PDF",
  ],
  paste: ["Paste a source passage", "粘贴原文"],
  pictured: ["Picture question", "图片提问"],
  mode: ["Reader", "阅读方式"],
  ask: ["Chat", "对话"],
  read: ["Quick read", "快速查读"],
  native: ["Lines only", "只用 Lines"],
  send: ["Send", "发送"],
  upload: ["Open a page", "打开资料"],
  source: ["Paste text", "粘贴原文"],
  drop: ["Drop a page here", "在这里放下资料"],
  close: ["Close", "关闭"],
  cancel: ["Cancel", "取消"],
  use: ["Use this page", "用这一页"],
  answer: ["Answer", "回答"],
  original: ["Original marks", "原字形"],
  copy: ["Copy", "复制"],
  copied: ["Copied", "已复制"],
  pixels: ["Glyphs", "字形流"],
  region: ["See source", "看原文"],
  continue: ["Continue in chat", "继续对话"],
  stop: ["Stop", "停止"],
  running: ["Reading", "正在阅读"],
  waiting: ["Starting", "连接中"],
  local: ["Local", "本地运行"],
  remove: ["Remove", "移除"],
  link: ["Question", "提问"],
  working: ["Opening the document…", "正在打开文档…"],
  reopen: ["Open again", "重新打开"],
  attachAsk: ["Change to chat", "改为对话"],
  add: ["Add", "添加"],
  change: ["Change page", "选择页面"],
  page: ["Attach a source to use this reader.", "使用此模式前请先添加原文。"],
  input: [
    "Check the file type, image or message length. Use one JPG, PNG, WebP, text or glyph stream.",
    "请检查文件类型、图片和字数，使用单张 JPG、PNG、WebP、文本或字形流。",
  ],
  length: [
    "Try a shorter conversation or a smaller page. The current content exceeds the context window.",
    "内容较长，请缩短原文或开始新对话。",
  ],
  pictures: [
    "A chat can contain up to four pictures. Start a new conversation for another.",
    "一个会话最多使用四张图片。请新建对话。",
  ],
  size: [
    "Use a file up to 16 MiB and fewer or smaller attachments.",
    "单个文件最大 16 MiB，请减少附件或缩小图片。",
  ],
  pdf: [
    "Choose a readable, unlocked PDF and a page in range.",
    "请打开可读取的未加密 PDF，并选择有效页码。",
  ],
  busy: [
    "The local reader is finishing another request. Try again in a moment.",
    "模型正在处理另一条请求，请稍后再试。",
  ],
  offline: [
    "The reader is offline. Start ilm-daily on this workstation, then reload this tab.",
    "本地模型已离线。请在工作站运行 ilm-daily 后刷新。",
  ],
  writer: [
    "This session runs Lines only. To chat, start the desk with its local writer.",
    "当前仅启用 Lines。请打开带写作模型的版本再对话。",
  ],
  model: [
    "The model could not finish this turn. Try a shorter question or a smaller page.",
    "模型没有完成本轮回答，请缩短问题或减小图片。",
  ],
  history: [
    "A previous answer could not be reopened. Start a new conversation.",
    "无法载入之前的回答，请开始新对话。",
  ],
  stopped: [
    "Stopped. Your question is back in the input box.",
    "已停止。问题已放回输入框。",
  ],
  port: [
    "The local application changed. Reload the desk before continuing.",
    "本地应用已更改。请刷新后再继续。",
  ],
};
function t(key) {
  return (words[key] || words.model)[zh ? 1 : 0];
}
function elt(tag, cls = "", content = "") {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (content !== null) e.textContent = content;
  return e;
}
function icon(name) {
  const ns = "http://www.w3.org/2000/svg",
    e = document.createElementNS(ns, "svg"),
    u = document.createElementNS(ns, "use");
  e.setAttribute("aria-hidden", "true");
  u.setAttribute("href", "#" + name);
  e.append(u);
  return e;
}
function title(b, s) {
  b.title = s;
  b.setAttribute("aria-label", s);
}
function button(label, click, kind = "", glyph = "") {
  const b = elt("button", kind);
  b.type = "button";
  if (glyph) b.append(icon(glyph));
  if (label) b.append(elt("span", "", label));
  b.onclick = click;
  return b;
}
function photo(raw, alt, kind = "") {
  const im = elt("img", kind);
  im.alt = alt;
  im.src = "data:image/png;base64," + raw;
  return im;
}
function frame(pic, alt) {
  const div = elt("div", "frame"),
    im = photo(pic, alt);
  im.tabIndex = 0;
  im.setAttribute("role", "button");
  title(im, say("Change zoom", "缩放"));
  im.onclick = () => im.classList.toggle("big");
  im.onkeydown = (e) => {
    if (["Enter", " "].includes(e.key)) {
      e.preventDefault();
      im.click();
    }
  };
  div.append(im);
  return div;
}
function warn(code = "") {
  $("note").hidden = !code;
  $("note").textContent = code ? t(code) : "";
}
function mobileClose() {
  $("layout").classList.remove("expanded");
  $("veil").hidden = true;
}
$("veil").onclick = $("closebar").onclick = mobileClose;
$("toggle").onclick = () => {
  if (small.matches)
    $("veil").hidden = !$("layout").classList.toggle("expanded");
  else $("layout").classList.toggle("closed");
};
small.addEventListener("change", mobileClose);
function modal(label) {
  mobileClose();
  $("title").textContent = label;
  $("actions").replaceChildren();
  $("inside").replaceChildren();
  if (!$("modal").open) $("modal").showModal();
  $("modal").scrollTop = 0;
  return $("inside");
}
function closeModal() {
  $("modal").close();
}
$("close").onclick = closeModal;
function err(e) {
  return words[e?.message] ? e.message : "input";
}
function safeFile(text) {
  return (
    (text || "EquiSymbol").replace(/[^\p{L}\d_-]+/gu, "-").slice(0, 52) ||
    "EquiSymbol"
  );
}
function make(name, type, body) {
  const dl = elt("a");
  dl.download = name;
  dl.href = URL.createObjectURL(new Blob([body], { type }));
  document.body.append(dl);
  dl.click();
  dl.remove();
  setTimeout(() => URL.revokeObjectURL(dl.href), 8000);
}
function link(label, fn) {
  return button(label, fn, "", "download");
}
function blob(raw) {
  return Uint8Array.from(atob(raw), (ch) => ch.charCodeAt(0));
}
function gallery(data, key, head) {
  const m = modal(head);
  if (!data) return;
  for (const k of key === "page"
    ? ["page", "original", "question"]
    : ["answer", "original"]) {
    const doc = data.images[k];
    if (!doc) continue;
    const label =
      k === "question" ? t("link") : k === "page" ? t("region") : t(k);
    m.append(elt("h3", "", label));
    if (doc.png) m.append(frame(doc.png, label));
    const links = elt("div", "links");
    for (const format of ["eqg", "png"]) {
      if (!doc[format]) continue;
      const name = k + "." + format;
      links.append(
        link(name, () =>
          make(
            name,
            format === "png" ? "image/png" : "application/octet-stream",
            blob(doc[format]),
          ),
        ),
      );
    }
    m.append(links);
  }
  const r = data.reading.reply;
  const note = r.region.length
    ? say(
        "The highlight follows selected marks. Check their meaning against the whole page.",
        "高亮框标出模型选择的字形，请结合上下文核实。",
      )
    : r.span
      ? say(
          "The reader selected a span in the supplied glyph stream.",
          "模型从原字形流中选择了一段。",
        )
      : say(
          "This answer has no verified location on a page.",
          "此回答没有可核实的原文坐标。",
        );
  m.append(elt("p", "", note));
  const caption = say("Reading record", "阅读记录");
  $("actions").append(
    link(caption, () =>
      make(
        "reading.json",
        "application/json",
        JSON.stringify(
          {
            reading: data.reading,
            mode: data.mode,
            model: data.model,
            ms: data.duration_ms,
          },
          null,
          2,
        ),
      ),
    ),
  );
}
function blank() {
  return {
    source: null,
    items: [],
    mode: about?.writer === "native" ? "native" : "ask",
    name: "",
    draft: "",
    prompt: null,
  };
}
function chatTurns() {
  const h = [];
  for (const x of session.items) {
    if (x.mode === "ask" || x.continuing) {
      const r = x.record.reading.reply;
      if (
        r.text &&
        ["complete", "eos"].includes(r.stop) &&
        !r.text.includes("<|")
      )
        h.push({ question: x.query.field, answer: r.text });
    }
  }
  return h;
}
function remember() {
  if (session) {
    session.draft = $("ask").value;
    session.prompt = question;
  }
}
function visit(x) {
  if (active || changing) return;
  remember();
  session = x;
  question = x.prompt;
  $("ask").value = x.draft;
  mobileClose();
  warn();
  render();
  if (!small.matches && !question) $("ask").focus();
}
function fresh() {
  if (active || changing) return;
  if (
    session &&
    !session.items.length &&
    !session.source &&
    !$("ask").value &&
    !question
  ) {
    mobileClose();
    $("ask").focus();
    return;
  }
  const x = blank();
  sessions.unshift(x);
  visit(x);
}
function label(x) {
  return x.name || x.source?.name || t("fresh");
}
function list() {
  const items = $("sessions");
  items.replaceChildren();
  for (const x of sessions) {
    if (!x.items.length && !x.source && x !== session && !x.draft && !x.prompt)
      continue;
    const b = button(label(x), () => visit(x), "", "conversation");
    if (x === session) b.setAttribute("aria-current", "true");
    b.disabled = Boolean(active || changing);
    items.append(b);
  }
  $("caption").textContent = session?.items.length
    ? label(session)
    : "EquiSymbol";
}
function adapt() {
  $("ask").style.height = "auto";
  $("ask").style.height = Math.min(204, $("ask").scrollHeight + 1) + "px";
}
function controls() {
  if (!session) return;
  const busy = Boolean(changing || active),
    q = Boolean(question),
    page = Boolean(session.source),
    has = !!about;
  for (const item of [
    "save",
    "new",
    "erase",
    "language",
    "mode",
    "file",
    "paste",
    "visual",
    "marks",
    "upload",
    "text",
  ]) {
    $(item).disabled =
      busy || !has || (item === "save" && !session.items.length);
  }
  $("mode").value = session.mode;
  const only = about?.writer === "native";
  const writing = session.mode === "ask",
    reading = !writing;
  $("ask").disabled = q || busy || !has;
  $("ask").placeholder = q
    ? say("Your question is in the picture.", "问题已通过图片加入。")
    : writing
      ? session.items.length
        ? say("Ask a follow-up…", "继续提问…")
        : say(
            "Ask anything, draft a message or translate…",
            "提问、写消息、翻译…",
          )
      : say("Ask for one detail in the source…", "询问原文中的一个细节…");
  $("send").disabled = Boolean(
    !has ||
      changing ||
      (!active && ((!q && !$("ask").value.trim()) || (reading && !page))),
  );
  $("send").classList.toggle("abort", Boolean(active));
  $("send").replaceChildren(icon(active ? "end" : "up"));
  title($("send"), t(active ? "stop" : "send"));
  $("connection").textContent = active
    ? t("running")
    : has
      ? t("local")
      : t("waiting");
  $("status").classList.toggle("ready", has && !busy);
  $("guide").textContent = writing
    ? say(
        "Enter to send. Shift + Enter for a new line.",
        "回车发送，Shift + 回车换行。",
      )
    : !page
      ? t("page")
      : session.mode === "native"
        ? say(
            "Lines reads one English question at a time.",
            "Lines 仅根据当前英文问题摘录原文。",
          )
        : say(
            "One short answer. Switch to Chat to summarize or follow up.",
            "每次单独查读。总结或追问时请切换到对话。",
          );
  const guide = only
    ? say(
        "This desk runs our English reader. Attach a passage and ask for a short answer.",
        "当前使用自研英文阅读器。请添加英文原文并提问。",
      )
    : writing
      ? say(
          "Chat locally with " +
            writerName() +
            ". Add a source for visual reading with EquiSymbol.",
          "与本地 " +
            writerName() +
            " 对话。添加原文后可用 EquiSymbol 视觉查读。",
        )
      : say(
          "Read a document, a screenshot or a stream of glyphs.",
          "阅读文档、截图或字形流。",
        );
  $("hint").textContent = guide;
  $("greeting").textContent = reading
    ? say("Which detail do you need?", "想查找什么细节？")
    : say("What are you working on?", "今天想做点什么？");
  $("disclosure").textContent = say(
    "Runs on this computer. Chats stay in this tab. Check important answers against the source.",
    "仅在本机运行。会话保存在当前标签页内。重要信息请对照原文核实。",
  );
  chips();
  adapt();
}
function writerName(size = about?.writer) {
  return size === "native"
    ? "EquiSymbol Lines"
    : "Qwen3-VL-" + (size || "").toUpperCase();
}
function translate() {
  document.documentElement.lang = zh ? "zh" : "en";
  for (const e of document.querySelectorAll("[data-t]"))
    e.textContent = t(e.dataset.t);
  for (const e of document.querySelectorAll("[data-title]"))
    title(e, t(e.dataset.title));
  $("language").textContent = zh ? "EN" : "中文";
  if (about) {
    const only = about.writer === "native";
    $("resident").replaceChildren(elt("b", "", "EquiSymbol Lines"));
    if (!only)
      $("resident").append(
        elt("span", "", say("Writing · ", "写作 · ") + writerName()),
      );
    for (const o of $("mode").options)
      o.hidden = o.disabled = only && o.value !== "native";
  }
}
$("language").onclick = () => {
  zh = !zh;
  render();
};
$("new").onclick = fresh;
$("ask").oninput = () => {
  controls();
};
$("mode").onchange = () => {
  session.mode = $("mode").value;
  warn();
  controls();
};
$("erase").onclick = () => {
  modal(t("erase")).append(
    elt(
      "p",
      "",
      say(
        "All messages and source attachments in this tab will be removed.",
        "清空当前标签页中的消息和附件。",
      ),
    ),
  );
  $("actions").append(
    button(t("cancel"), closeModal),
    button(
      t("erase"),
      () => {
        closeModal();
        sessions = [];
        session = null;
        question = null;
        fresh();
      },
      "primary",
    ),
  );
};

function chips() {
  const root = $("attachments");
  root.replaceChildren();
  for (const [src, which] of [
    [session.source, false],
    [question, true],
  ]) {
    if (!src) continue;
    const box = elt("div", "chip"),
      b = button((which ? t("link") + " · " : "") + src.name, () =>
        review(src, which),
      );
    if (src.thumb) b.prepend(photo(src.thumb, src.name, "thumb"));
    else b.prepend(icon("paper"));
    b.disabled = !!(changing || active);
    box.append(b);
    if ((src.thumb || src.picture) && !src.photoSource) {
      const scan = button(
        say("To glyphs", "转字形"),
        () => inspectPrint(src, which),
        "intoInk",
      );
      scan.disabled = b.disabled;
      title(
        scan,
        say("Inspect and reuse the printed marks", "核对并复用图中文字"),
      );
      box.append(scan);
    }
    const clear = button(
      "",
      () => {
        if (which) question = null;
        else if (session.items.length) {
          const keep = $("ask").value;
          const q = question;
          fresh();
          $("ask").value = keep;
          question = q;
        } else session.source = null;
        warn();
        render();
      },
      "icon",
      "cross",
    );
    clear.disabled = b.disabled;
    title(clear, t("remove"));
    box.append(clear);
    root.append(box);
  }
}
function accept(src, which) {
  if (which) {
    question = src;
    $("ask").value = "";
  } else {
    const attach = session.items.length;
    if (attach) {
      const old = $("ask").value,
        q = question;
      session.draft = "";
      session.prompt = null;
      $("ask").value = "";
      question = null;
      fresh();
      $("ask").value = old;
      question = q;
    }
    session.source = src;
    session.mode = about.writer === "native" ? "native" : src.mode || "read";
  }
  closeModal();
  warn();
  render();
  if (!small.matches && !which) $("ask").focus();
}
function viewSource(src, which) {
  const m = modal(src.name);
  if (src.thumb) m.append(frame(src.thumb, src.name));
  else if (src.field.kind === "pixels") {
    if (src.picture) {
      const im = elt("img");
      im.alt = src.name;
      im.src = src.picture;
      m.append(im);
    } else
      m.append(
        elt(
          "p",
          "",
          say(
            "Saved glyphs are sent with their original cell boundaries.",
            "保留原始字形边界。",
          ),
        ),
      );
  } else m.append(elt("p", "", src.field.data));
  if (!which && src.file)
    $("actions").append(
      button(t("change"), () => pdfSource(src.file, src.number), "primary"),
    );
}
// All three choices keep their identity. Sending the proposed EQG stream
// preserves unknown marks, while a manual correction becomes new typed text.
async function inspectPrint(src, which) {
  if (changing || active) return;
  const slot = modal(say("Read the print", "提取印刷字形"));
  const status = elt(
    "p",
    "",
    say("Locating marks with Hands…", "正在用 Hands 定位字形…"),
  );
  slot.append(status);
  const controller = new AbortController();
  function cancel() {
    controller.abort();
  }
  $("modal").addEventListener("close", cancel, { once: true });
  try {
    const http = await request("/ink", src.field, controller.signal);
    const res = await http.json();
    if (!status.isConnected || !$("modal").open) return;
    if (res.error) throw new Error(res.error);
    const draft = res.draft;
    const n = draft.boxes.length,
      missing = draft.proposal.unidentified;
    status.className = "infoline";
    status.textContent =
      say(
        "Hands · " + n + " marks · " + missing + " without spelling",
        "Hands · " + n + " 个字形 · " + missing + " 个未编码",
      ) +
      " · " +
      Math.round(res.ms) +
      " ms";
    const original = photo(res.preview, src.name);
    await original.decode();
    if (!status.isConnected || !$("modal").open) return;
    const board = elt("canvas", "indexInk");
    board.width = original.naturalWidth;
    board.height = original.naturalHeight;
    title(
      board,
      say(
        "Select a printed character to find it below",
        "点击一个印刷字形，定位下方的识别结果",
      ),
    );
    const ctx = board.getContext("2d");
    const kx = board.width / res.width,
      ky = board.height / res.height;
    const editor = elt("textarea", "draftInk");
    editor.value = draft.text;
    editor.id = "proofread";
    editor.maxLength = 8192;
    editor.spellcheck = false;
    editor.autocomplete = "off";
    title(editor, say("Review the proposed reading", "核对识别文字"));
    const notes = elt(
      "p",
      "readTips",
      say(
        "Tap a mark above or select text below to compare. Check names and numbers. A square may stand for an unknown shape. Use glyphs to keep that shape.",
        "点击上图字形或选中下方文字来核对。请核实姓名和数字。方框可能代表未识别的字形。使用字形流可保留原形。",
      ),
    );
    const offsets = [0];
    for (const c of draft.text) offsets.push(offsets.at(-1) + c.length);
    function highlight(a = 0, b = 0) {
      ctx.drawImage(original, 0, 0);
      if (editor.value !== draft.text) return;
      ctx.fillStyle = "rgba(247,176,34,.32)";
      ctx.strokeStyle = "#d45712";
      ctx.lineWidth = Math.max(1.1, board.width / 680);
      for (let j = 0; j < n; j++) {
        if (offsets[j + 1] <= a || offsets[j] >= b) continue;
        const [x, y, r, s] = draft.boxes[j];
        const rect = [kx * x, ky * y, kx * (r - x), ky * (s - y)];
        ctx.fillRect(...rect);
        ctx.strokeRect(...rect);
      }
    }
    function select() {
      const a = editor.selectionStart;
      highlight(a, Math.max(a + 1, editor.selectionEnd));
    }
    board.onclick = (e) => {
      if (editor.value !== draft.text) return;
      const box = board.getBoundingClientRect();
      const x = (res.width * (e.clientX - box.left)) / box.width,
        y = (res.height * (e.clientY - box.top)) / box.height;
      let found = -1,
        best = Infinity;
      for (const [i, [l, t, r, b]] of draft.boxes.entries()) {
        const d = Math.hypot(
          Math.max(l - x, 0, x - r),
          Math.max(t - y, 0, y - b),
        );
        if (d < best) {
          best = d;
          found = i;
        }
      }
      if (found < 0) return;
      editor.focus({ preventScroll: true });
      editor.setSelectionRange(offsets[found], offsets[found + 1]);
      select();
    };
    editor.onselect = editor.onkeyup = editor.onclick = select;
    const actions = elt("div", "links");
    const stem = safeFile(src.name);
    actions.append(
      link(say("Original ink", "原始笔画"), () =>
        make(stem + "-ink.eqg", "application/octet-stream", blob(res.observed)),
      ),
      link(say("Proposed glyphs", "识别字形"), () =>
        make(
          stem + "-proposed.eqg",
          "application/octet-stream",
          blob(res.proposed),
        ),
      ),
      link(say("Text", "文字"), () =>
        make(stem + ".txt", "text/plain;charset=utf-8", editor.value),
      ),
    );
    slot.append(board, notes, editor, actions);
    const apply = button(
      "",
      () => {
        const changed = editor.value !== draft.text;
        if (changed && !editor.value.trim()) return;
        accept(
          {
            name:
              src.name +
              " · " +
              (changed ? say("edited", "已编辑") : say("glyphs", "字形")),
            mode: session.mode,
            photoSource: src,
            caption: editor.value,
            field: changed
              ? { kind: "text", data: editor.value }
              : { kind: "pixels", data: res.proposed },
          },
          which,
        );
      },
      "primary",
    );
    apply.id = "useReading";
    const revert = button(say("Reset edits", "还原识别结果"), () => {
      editor.value = draft.text;
      show();
    });
    function show() {
      const edited = editor.value !== draft.text;
      revert.hidden = !edited;
      apply.disabled = edited && !editor.value.trim();
      apply.textContent = edited
        ? say("Use edited text", "使用修改后的文字")
        : say("Use glyphs", "使用字形流");
      board.classList.toggle("changed", edited);
      highlight();
    }
    editor.oninput = show;
    $("actions").append(revert, button(t("cancel"), closeModal), apply);
    show();
  } catch (e) {
    if (status.isConnected && !controller.signal.aborted) {
      status.className = "warning";
      status.textContent = t(err(e));
    }
  } finally {
    $("modal").removeEventListener("close", cancel);
  }
}
function review(src, which) {
  if (src.photoSource) {
    const slot = modal(src.name);
    slot.append(elt("p", "", src.caption));
    const photo = src.photoSource;
    if (photo.thumb) slot.append(frame(photo.thumb, photo.name));
    $("actions").append(
      button(
        say("Use original picture", "换回原图"),
        () => accept(photo, which),
        "primary",
      ),
    );
    if (src.field.kind === "pixels")
      $("actions").append(
        link("EQG", () =>
          make(
            safeFile(src.name) + ".eqg",
            "application/octet-stream",
            blob(src.field.data),
          ),
        ),
      );
  } else if (src.field.kind === "text" && !which) pasteText(src.field.data);
  else viewSource(src, which);
}
function pasteText(initial = "") {
  const m = modal(t("paste"));
  const area = elt("textarea");
  area.id = "passage";
  area.maxLength = 8192;
  area.value = initial;
  title(area, t("source"));
  m.append(
    elt(
      "p",
      "",
      say(
        "Paste up to 8,192 characters. Replacing a source starts a new conversation.",
        "最多粘贴 8,192 个字符。更换原文会开启新对话。",
      ),
    ),
    area,
  );
  const b = button(
    t("use"),
    () => {
      const text = area.value;
      if (!text.trim()) return;
      accept(
        {
          mode: "ask",
          name: text.trim().split("\n")[0].slice(0, 42),
          field: { kind: "text", data: text },
        },
        false,
      );
    },
    "primary",
  );
  b.id = "acceptText";
  b.disabled = !initial.trim();
  area.oninput = () => {
    b.disabled = !area.value.trim();
  };
  $("actions").append(button(t("cancel"), closeModal), b);
  area.focus();
}
function selectFile(own) {
  if (own && $("ask").value.trim()) {
    warn("replace");
    return;
  }
  asQuestion = own;
  $("pick").value = "";
  $("pick").accept = own
    ? ".jpg,.jpeg,.png,.webp,.txt,.eqg,.eqw,.ids"
    : ".jpg,.jpeg,.png,.webp,.pdf,.txt,.md,.eqg,.eqw,.ids";
  $("pick").click();
}
function fileUrl(file) {
  return new Promise((good, bad) => {
    const reader = new FileReader();
    reader.onload = () => good(reader.result);
    reader.onerror = () => bad(new Error("input"));
    reader.readAsDataURL(file);
  });
}
async function pdfSource(file, n = 1) {
  const m = modal(file.name),
    status = elt("p"),
    holder = elt("div"),
    line = elt("div", "line");
  let pages = 0,
    preview = null,
    task = 0;
  const back = button("", () => go(n - 1), "icon", "back");
  title(back, say("Previous page", "上一页"));
  const next = button("", () => go(n + 1), "icon", "next");
  title(next, say("Next page", "下一页"));
  const num = elt("input");
  num.type = "number";
  num.id = "number";
  num.min = "1";
  title(num, say("Page", "页码"));
  const total = elt("span");
  num.onchange = () => go(Number(num.value));
  num.onkeydown = (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      num.blur();
    }
  };
  line.append(back, num, total, next);
  m.append(line, holder, status);
  const take = button(
    t("use"),
    () => {
      if (!preview || take.disabled) return;
      accept(
        {
          field: { kind: "pixels", data: preview },
          name: file.name + say(" · p. ", " · 第 ") + n + (zh ? " 页" : ""),
          thumb: preview,
          file,
          number: n,
        },
        false,
      );
    },
    "primary",
  );
  take.id = "take";
  $("actions").append(button(t("cancel"), closeModal), take);
  async function go(k) {
    const stamp = ++task;
    take.disabled = back.disabled = next.disabled = num.disabled = true;
    status.textContent = t("working");
    preview = null;
    k = Number.isSafeInteger(k) ? Math.max(1, Math.min(pages || k, k)) : n;
    num.value = String(k);
    try {
      const resp = await request("/page", {
        number: k,
        document: { kind: "pixels", data: (await fileUrl(file)).split(",")[1] },
      });
      const pic = await resp.json();
      if (stamp !== task || !m.contains(holder)) return;
      if (pic.error) throw new Error(pic.error);
      pages = pic.pages;
      n = pic.number;
      num.max = String(pages);
      total.textContent = "/ " + pages;
      preview = pic.image;
      holder.replaceChildren(frame(pic.image, file.name));
      status.textContent = say(
        "Only the selected page goes to the reader.",
        "模型只读取当前页。",
      );
      take.disabled = false;
    } catch (e) {
      status.textContent = t(err(e));
    } finally {
      back.disabled = n <= 1;
      next.disabled = n >= pages;
      num.disabled = !pages;
    }
  }
  await go(n);
}
async function importFile(file, own) {
  if (!file || active || changing || !about) return;
  if (file.size > about.bytes || !file.size) {
    warn("size");
    return;
  }
  warn();
  let src = null;
  try {
    if (file.type === "application/pdf" || /\.pdf$/i.test(file.name)) {
      if (own) throw new Error("pdf");
      await pdfSource(file);
      return;
    }
    changing = true;
    controls();
    list();
    const name = file.name || say("Clipboard image", "剪贴板图片");
    if (/\.(md|txt|ids)$/i.test(name) || file.type === "text/plain") {
      const data = new TextDecoder("utf-8", { fatal: true }).decode(
        await file.arrayBuffer(),
      );
      const kind = /\.ids$/i.test(name) ? "ids" : "text";
      if (!data.trim() || data.length > (kind === "ids" ? 150000 : 8192))
        throw new Error("length");
      if (kind === "ids") {
        const json = JSON.parse(data);
        if (
          !Array.isArray(json) ||
          !json.length ||
          json.length > 8192 ||
          json.some((x) => !Number.isSafeInteger(x) || x < 0)
        )
          throw new Error("input");
      }
      src = {
        name,
        mode: kind === "text" ? "ask" : "read",
        field: { kind, data },
      };
    } else {
      const raw = await fileUrl(file),
        data = raw.split(",")[1];
      if (
        !/\.(eqg|eqw)$/i.test(name) &&
        !/^image\/(png|webp|jpeg)$/.test(file.type) &&
        !/\.(png|webp|jpe?g)$/i.test(name)
      )
        throw new Error("input");
      const thumb = file.type === "image/png" ? data : null;
      src = {
        name,
        field: { kind: "pixels", data },
        thumb,
        picture: /^image\/(webp|jpeg)$/.test(file.type) ? raw : null,
      };
    }
  } catch (e) {
    warn(err(e));
  } finally {
    changing = false;
    if (src) accept(src, own);
    controls();
    list();
  }
}
$("upload").onclick = $("file").onclick = () => selectFile(false);
$("visual").onclick = $("marks").onclick = () => selectFile(true);
$("paste").onclick = $("text").onclick = () => pasteText();
$("pick").onchange = (e) => importFile(e.target.files[0], asQuestion);
document.addEventListener("paste", (e) => {
  if ($("modal").open || active || changing) return;
  const file = e.clipboardData?.files?.[0];
  if (file) {
    e.preventDefault();
    importFile(file, false);
  }
});
document.addEventListener("dragover", (e) => {
  if (!Array.from(e.dataTransfer.types).includes("Files")) return;
  e.preventDefault();
  if (!active && !changing && !$("modal").open) $("drop").hidden = false;
});
document.addEventListener("dragleave", (e) => {
  if (e.relatedTarget === null) $("drop").hidden = true;
});
document.addEventListener("drop", (e) => {
  if (!e.dataTransfer.files.length) return;
  e.preventDefault();
  $("drop").hidden = true;
  if (!$("modal").open) importFile(e.dataTransfer.files[0], false);
});

function message(x, isLive = false) {
  const box = elt("article", isLive ? "live" : "returned");
  const a = elt("div", "user");
  if (x.query.thumb) a.append(photo(x.query.thumb, x.query.name));
  else
    a.textContent =
      x.query.field.kind === "text" ? x.query.field.data : x.query.name;
  const stamp = elt("div", "stamp"),
    body = elt("div", "body");
  stamp.append(
    icon("logo"),
    elt("span", "", isLive ? t(x.mode) : writerName(x.record.model)),
  );
  box.append(a, stamp, body);
  if (isLive) return box;
  const r = x.record.reading.reply;
  const done = r.stop === "complete" || r.stop === "eos";
  const writing = x.mode === "ask";
  const time = (x.record.duration_ms / 1000).toLocaleString(
    zh ? "zh-CN" : "en-US",
    { maximumFractionDigits: 2 },
  );
  stamp.append(elt("small", "", t(x.mode) + " · " + time + " s"));
  const doc = x.record.images.answer;
  if (r.text) {
    format(body, r.text);
  } else if (doc?.png) {
    body.append(photo(doc.png, t("pixels"), "proof"));
  } else {
    body.textContent =
      r.stop === "rejected"
        ? say(
            "Lines couldn’t read that layout. Try a closer crop or switch to chat.",
            "Lines 无法识别此版面，请裁剪或切换为对话模式。",
          )
        : say(
            "The reader returned no text. Try a shorter question.",
            "没有返回文字，请尝试缩短问题。",
          );
  }
  if (!done && r.stop === "limit") {
    box.append(
      elt(
        "div",
        "warning",
        say(
          "The reply stopped at the length limit. This turn is left out of the next prompt.",
          "达到长度上限，本轮不进入后续上下文。",
        ),
      ),
    );
  }
  const actions = elt("div", "tools");
  if (r.text) {
    const copy = button(
      t("copy"),
      async () => {
        try {
          await navigator.clipboard.writeText(r.text);
          copy.replaceChildren(icon("check"), elt("span", "", t("copied")));
          setTimeout(() => {
            copy.replaceChildren(icon("copy"), elt("span", "", t("copy")));
          }, 1300);
        } catch {
          const s = window.getSelection(),
            range = new Range();
          range.selectNodeContents(body);
          s.removeAllRanges();
          s.addRange(range);
        }
      },
      "copy",
      "copy",
    );
    actions.append(copy);
  }
  if (doc)
    actions.append(
      button(
        t("pixels"),
        () => gallery(x.record, "answer", t("pixels")),
        "glyphs",
        "eye",
      ),
    );
  if (x.record.images.page)
    actions.append(
      button(
        t("region"),
        () => gallery(x.record, "page", t("region")),
        "spot",
        "paper",
      ),
    );
  if (
    !writing &&
    done &&
    r.text &&
    about.writer !== "native" &&
    session.items.at(-1) === x &&
    !x.continuing
  ) {
    const follow = button(
      t("continue"),
      () => {
        if (active || changing) return;
        x.continuing = true;
        session.mode = "ask";
        render();
        $("ask").focus();
      },
      "",
      "conversation",
    );
    actions.append(follow);
  }
  box.append(actions);
  return box;
}
// Only text and a few explicit typography nodes. Never insert model HTML.
function inline(dst, text) {
  const units = text.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/g);
  for (const [i, unit] of units.entries()) {
    if (i % 2 === 0) dst.append(document.createTextNode(unit));
    else
      dst.append(
        unit.startsWith("**")
          ? elt("strong", "", unit.slice(2, -2))
          : elt("code", "", unit.slice(1, -1)),
      );
  }
}
function format(dst, text) {
  for (const [i, chunk] of text.split("```").entries()) {
    if (i % 2) dst.append(elt("pre", "", chunk));
    else {
      const lines = chunk.split("\n");
      for (const [k, line] of lines.entries()) {
        if (/^#{1,4} /.test(line))
          dst.append(elt("h3", "", line.replace(/^#+ /, "")));
        else {
          inline(dst, line);
          if (k + 1 < lines.length) dst.append(document.createTextNode("\n"));
        }
      }
    }
  }
}
function bottom() {
  const scroll = $("scroll");
  scroll.scrollTop = scroll.scrollHeight;
}
function render() {
  translate();
  if (!session) return;
  $("stage").classList.toggle("empty", !session.items.length);
  $("chat").replaceChildren(...session.items.map((x) => message(x)));
  list();
  controls();
  bottom();
}
async function request(path, obj, signal) {
  let resp;
  try {
    resp = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(obj),
      signal,
      cache: "no-store",
    });
  } catch (e) {
    if (signal?.aborted) throw e;
    throw new Error("offline");
  }
  if (!resp.ok) {
    try {
      const p = await resp.json();
      throw new Error(p.error || "model");
    } catch (e) {
      if (e instanceof SyntaxError) throw new Error("port");
      throw e;
    }
  }
  return resp;
}
async function readStream(payload, signal, update) {
  const res = await request("/answer", payload, signal);
  if (!res.headers.get("content-type")?.startsWith("application/x-ndjson"))
    throw new Error("port");
  const input = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "",
    result;
  while (true) {
    const part = await input.read();
    if (part.done) break;
    rest += part.value;
    const list = rest.split("\n");
    rest = list.pop();
    for (const line of list) {
      if (!line) continue;
      const msg = JSON.parse(line);
      if (msg.error) throw new Error(msg.error);
      if (msg.partial !== undefined) update(msg.partial);
      if (msg.result) result = msg.result;
    }
  }
  if (rest.length || !result || !result.reading) throw new Error("model");
  return result;
}
function stop() {
  if (active) active.abort();
}
$("entry").onsubmit = async (e) => {
  e.preventDefault();
  if (active) {
    stop();
    return;
  }
  if (!about || changing || $("send").disabled) return;
  warn();
  const typed = $("ask").value,
    was = question;
  const query = was || {
    name: typed.trim().slice(0, 74),
    field: { kind: "text", data: typed },
  };
  const mode = session.mode,
    history = mode === "ask" ? chatTurns() : [];
  if (history.length >= about.turns - 1) {
    warn("length");
    return;
  }
  const payload = {
    mode,
    question: query.field,
    page: session.source?.field || null,
    history,
  };
  const x = { mode, query };
  const loading = message(x, true),
    text = loading.querySelector(".body");
  $("stage").classList.remove("empty");
  $("chat").append(loading);
  $("ask").value = "";
  question = null;
  active = new AbortController();
  controls();
  list();
  bottom();
  try {
    const record = await readStream(payload, active.signal, (val) => {
      const s = $("scroll"),
        follow = s.scrollHeight - s.scrollTop - s.clientHeight < 95;
      text.textContent = val;
      if (follow) bottom();
    });
    if (active.signal.aborted) throw new Error("stopped");
    session.items.push({ ...x, record });
    if (!session.name)
      session.name = query.name.replace(/\s+/g, " ").slice(0, 72);
    session.draft = "";
    session.prompt = null;
  } catch (e) {
    $("ask").value = typed;
    question = was;
    warn(active.signal.aborted ? "stopped" : err(e));
  } finally {
    active = null;
    const s = $("scroll"),
      top = s.scrollTop,
      near = s.scrollHeight - s.scrollTop - s.clientHeight < 95;
    render();
    if (!near) s.scrollTop = top;
    if (!small.matches && !question) $("ask").focus();
  }
};
$("ask").onkeydown = (e) => {
  if (
    e.key === "Enter" &&
    !e.isComposing &&
    e.keyCode !== 229 &&
    !e.shiftKey &&
    !e.altKey
  ) {
    e.preventDefault();
    if (!active && !$("send").disabled) $("entry").requestSubmit();
  }
};
document.addEventListener("keydown", (e) => {
  if ($("modal").open) return;
  if (e.key === "Escape") {
    if (active) stop();
    else mobileClose();
  }
  if (e.key === "k" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    fresh();
  }
});
$("save").onclick = () => {
  const items = [label(session)];
  if (session.source) items.push(t("source") + " · " + session.source.name);
  for (const x of session.items) {
    items.push(
      t("link") +
        "\n" +
        (x.query.field.kind === "text" ? x.query.field.data : x.query.name),
    );
    const r = x.record.reading.reply;
    items.push(
      writerName(x.record.model) +
        " · " +
        t(x.mode) +
        " · " +
        r.stop +
        "\n" +
        (r.text ?? say("[Glyphs only]", "[仅字形]")),
    );
  }
  make(
    safeFile(label(session)) + ".txt",
    "text/plain;charset=utf-8",
    items.join("\n\n") + "\n",
  );
};
$("help").onclick = () => {
  const inside = modal(t("help"));
  const row = (key, text) =>
    inside.append(elt("h3", "", key), elt("p", "", text));
  row(
    t("ask"),
    say(
      "Start typing. The named local Qwen writer can draft, translate and follow up. Recognized marks return to text. An unrecognized mark or photo is presented as an image. It has no web access.",
      "直接输入文字，即可使用标明的本地千问模型写作、翻译和追问。已识别的字形转回文字，陌生字形和照片以图像呈现。模型不联网。",
    ),
  );
  row(
    t("read"),
    say(
      "Attach a file or paste a screenshot. Ask one short question. Lines handles framed text. A trained selector picks Lines or the companion for a photograph. To inspect the region our reader chose, select See source.",
      "添加文件或粘贴截图，提出简短问题。带边界的文本由 Lines 处理。照片由训练好的选择器分配给 Lines 或千问。点击“看原文”核实提取范围。",
    ),
  );
  row(
    t("native"),
    say(
      "Ask one question about a short English passage. The trained reader can return a passage fragment or a learned short answer. It makes mistakes and sometimes guesses. Use Chat for longer replies and most Chinese passages.",
      "可针对较短的英文段落单独提问。自研阅读器摘取片段或返回学到的简短回答，可能出错。较长回答和中文问题建议用对话模式。",
    ),
  );
  row(
    t("source"),
    say(
      "Drop a file or paste a screenshot here. Use JPG, PNG, WebP, a trusted PDF, text, a JSON array of token IDs in an .ids file or an EQG/EQW stream. One source is shared across a conversation. Changing it opens a new thread. Up to 16 MiB per file.",
      "可拖放 JPG、PNG、WebP、可信 PDF、文本、内含 JSON 编号数组的 .ids 文件或 EQG/EQW 字形流。也能粘贴截图。同一会话共用一份原文，更换时开启新会话。每个文件限 16 MiB。",
    ),
  );
  row(
    say("To glyphs", "转字形"),
    say(
      "Select To glyphs on a photo to compare each proposed mark with its original cut. Keep unknown shapes in EQG, or edit the reading and use the corrected text. Select the attachment to return to the original picture.",
      "点击照片上的“转字形”逐字对照。直接使用 EQG 可以保留未识别的字形，也可编辑后使用修订文字。点击附件可换回原图。",
    ),
  );
  row(
    t("save"),
    say(
      "Conversations live in memory in this tab. Reloading clears them. Save the text before leaving. For an exact visual answer, use Glyphs to download the PNG and reusable EQG file.",
      "对话保存在当前标签页的内存中，刷新后清空。离开前可保存对话文本。点击“字形流”能下载 PNG 图片和可复用的 EQG 文件。",
    ),
  );
  if (about)
    row(
      say("Session limits", "本次会话限制"),
      say(
        "A conversation has up to 15 follow-ups, subject to the context limit. A long answer can stop after 768 generated tokens. There is no automatic verification of facts.",
        "在上下文长度允许的范围内，每次对话最多追问 15 次。单次回答最多生成 768 个词元。模型不会自动核实事实。",
      ),
    );
};
async function start() {
  translate();
  try {
    const r = await fetch("/about", { cache: "no-store" });
    if (!r.ok) throw new Error("offline");
    const a = await r.json();
    if (!a.native || !a.writer) throw new Error("port");
    about = a;
    fresh();
  } catch (e) {
    warn(e.message === "port" ? "port" : "offline");
    $("connection").textContent = say("Offline", "未连接");
  }
}
start();
