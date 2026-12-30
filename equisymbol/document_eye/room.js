"use strict";
const $ = (id) => document.getElementById(id);
let cn = (navigator.language || "").toLowerCase().startsWith("zh");
const t = (en, zh) => (cn ? zh : en);
const text = {
  talk: "对话",
  desk: "阅读台",
  papers: "阅论文",
  shelf: "书架",
  source: "阅读资料",
  reset: "新对话",
  book: "选择一本书",
  attach: "打开资料",
  formats: "PDF、图片、EQG 或 EQP，可选",
  remove: "移除",
  pasteTitle: "粘贴阅读资料",
  printHint: "模型将文字排成字形流。回答后可展开查看模型实际读到的图片。",
  cancel: "取消",
  apply: "使用这段文字",
  page: "页码",
  view: "查看",
  one: "单页",
  compare: "比较前五页",
  manual: "指定两页",
  and: "和",
  top: "前两页 · 实验",
  pair: "联合检索 · 实验",
  mode: "阅读方式",
  eyebrow: "视觉语言模型",
  welcome: "看图，读书，或直接提问。",
  askFile: "用图片提问",
  search: "搜索我的书",
  fresh: "独立提问",
  question: "问题",
  input: "输入方式",
  text: "文字",
  ids: "词元编号",
  file: "图片、EQG 或 EQP",
  choose: "选择文件",
  send: "提问",
  close: "关闭",
};
const state = {
  busy: false,
  cap: null,
  ticket: null,
  deadline: 0,
  page: null,
  question: null,
  urls: [],
  view: null,
  flight: 0,
};
const el = (tag, word, className) => {
  const node = document.createElement(tag);
  if (word != null) node.textContent = word;
  if (className) node.className = className;
  return node;
};
const show = (id, b = true) => ($(id).hidden = !b);
function opt(group, v, w) {
  const it = el("option", w);
  it.value = v;
  $(group).append(it);
}
const modes = () => ({
  discuss: [
    t("Visual chat", "视觉对话"),
    t(
      "Read the question and any page as pictures. Follow up without attaching the page again.",
      "以图像方式阅读问题和资料。可直接追问，无需再次添加资料。",
    ),
  ],
  short: [
    t("Short answer","简短回答"),
    t("Ask by typing or sending a glyph packet. A fresh question with no attached source. Verify facts independently.", "请输入问题或发送字形流。单独提问，不附加资料。请另行核实事实。"),
  ],
  auto: [
    t("Choose a reader", "自动选择"),
    t(
      "With no attachment, the model can choose the illustrated dictionary. A wrong choice can give an unrelated answer.",
      "未添加资料时，模型可以选择图解字典。选择不当会答非所问。",
    ),
  ],
  wide: [
    t("Read a page", "整页问答"),
    t(
      "Qwen3-VL-8B gives a short answer from the whole image, book page or PDF. Check small print against the source.",
      "Qwen3-VL-8B 查看整张图片、书页或 PDF 页面并简短回答。细小文字请对照原图核实。",
    ),
  ],
  screenshot: [
    t("Chinese screenshot", "中文截图问答"),
    t(
      "A research model for Chinese webpages. The reader enlarges selected lines. Check the answer in the original screenshot.",
      "针对中文网页训练的研究模型。阅读器放大选中的行，请对照原图核实回答。",
    ),
  ],
  guided: [
    t("Read selected regions", "选区问答"),
    t(
      "Our reader selects regions for Qwen3-VL-8B. Check the selection for missing details.",
      "自研阅读模型选区后由 Qwen3-VL-8B 简答。请核对选区有无遗漏。",
    ),
  ],
  receipt: state.cap?.about?.total_only ? [
    t("Read the total","读取总额"),
    t("Open a receipt photo or positioned EQP page. Check the returned total against the selected line. This reader only returns a total.", "打开小票照片或保留排版的 EQP 页面。这个模型只读取总额，请对照选中的原文核验。"),
  ] : [
    t("Read receipt amounts", "读取小票金额"),
    t("Open a clear receipt photo or a positioned EQP page. Inspect the proposed subtotal, tax, total, cash and change against their source lines.",
      "请打开清晰的小票照片或保留排版的 EQP 页面。对照原图核对小计、税额、总额、现金和找零。"),
  ],
  study: [
    t("Follow a passage", "连续追问"),
    t("Ask short questions in order about a passage of up to 4,096 marks. The local reader can reuse the previous question. Check its reading against the highlighted strokes.",
      "阅读一段不超过 4,096 个字形的材料，依次输入简短问题。本地模型能参考上一问，请对照高亮的原文核实答案。"),
  ],
  passage: [
    t("Read a whole passage", "整段查读"),
    t("Paste English or Chinese text, choose a picture or reopen a glyph stream. The native reader marks its best quotation even if support is weak. Allow up to 4,096 marks in the passage and 256 in the question.",
      "粘贴中英文、选择图片或复用字形流。自研模型会标出它认为最相关的原文，依据薄弱时也会摘录。正文限 4,096 个字形，问题限 256 个。"),
  ],
  screen: [
    t("Check a short passage", "中英文短文核答"),
    t("Quote an English or Chinese passage only if the learned score clears its threshold. This experimental check can miss answers and accept mistakes. Keep the question and passage within 960 marks in total.",
      "在中英文短文中查找答案。模型只在评分达到阈值时摘录，可能漏答或误答。问题和短文合计限 960 个字形。"),
  ],
  quote: [
    t("Quote a short passage", "中英文短文摘录"),
    t("Paste English or Chinese text, choose an image or use a glyph stream. Keep the question and passage within 960 marks. This reader always picks an extract, even if the answer is missing.",
      "粘贴中英文、打开图片或复用字形流。问题和短文合计限 960 个字形。即使文中没有答案也会摘录，请核对原文。"),
  ],
  highlight: [
    t("Quote a Chinese passage", "中文短文摘录"),
    t(
      "Use one passage and a short question. Paste text, choose a picture or reuse a glyph stream. Check the highlighted marks. An answer is always selected.",
      "提供一段短文和一个简短问题。可粘贴文字、打开图片或复用字形流。即使文中没有答案也会摘录，请核对高亮原文。",
    ),
  ],
  navigate: [
    t("Search a long Chinese passage", "从长文摘录"),
    t(
      "Paste up to 8,192 Chinese characters or open a glyph stream. Use a short question of up to 80 marks. For images, use one clear page. Check the highlighted source.",
      "粘贴最多 8,192 个汉字，或打开字形流。问题限 80 个字形。图片请使用清晰的单页。请核对高亮原文。",
    ),
  ],
  compose: [
    t("Write from a Chinese passage", "中文原生字形作答"),
    t(
      "Research model. Paste a short passage or add a picture or glyph strip. Keep passage and question within 509 marks, question within 128. The output is a picture. Check every answer.",
      "实验模型。粘贴短文或添加图片、字形流。原文与问题共限 509 字，问题限 128 字。输出是字形图像，请核对答案。",
    ),
  ],
  extract: [
    t("Select a quote", "摘录原文"),
    t(
      "The native reader picks marks on the page. Check the selection before using it.",
      "自研模型选取页面上的字形。请对照原文确认。",
    ),
  ],
  illustrate: [
    t("Illustrated entry", "图解字典"),
    t(
      "Search the illustrated collection for a character. Drawings are from recorded sources.",
      "在图解资料中查找单字，图形来自已收录的来源。",
    ),
  ],
  entry: [
    t("Find a headword", "查英文词条"),
    t(
      "Choose a dictionary and enter one English word. Inspect the heading as printed, then open the page to read the entry.",
      "选择词典，输入一个英文单词。核对词头原图后，打开对应页查看释义。",
    ),
  ],
  date: [
    t("Read a date code", "查词源年代标记"),
    t(
      "Ask a short question in English about the date printed beside a headword. The code is the dictionary’s label for the word.",
      "使用英文简短询问某个词旁的年代标记。结果是本书标注的代码，请核对原图。",
    ),
  ],
  inquiry: [
    t("Drawings and a fact", "查字形与释文"),
    t(
      "Choose one volume. Ask about one character in Chinese or English. Check the drawing sequence and the short answer on the cited sheet.",
      "请选择一卷。用中文或英文询问一个字的细节，再对照原页核实图列与简答。",
    ),
  ],
  plates: [
    t("Historical forms", "字形演变"),
    t(
      "Look for a column of original drawings in a local volume. Check the heading.",
      "在本地书籍中寻找原始演变图列。请核实页首字形。",
    ),
  ],
});
// Arrange the available readers by use. Selecting a task never sends a request.
function organizeReaders() {
  const menu=$("action"), selected=menu.value, options=Array.from(menu.options);
  const shortcuts=$("tasklist");
  if (!shortcuts) return;
  shortcuts.replaceChildren();
  shortcuts.hidden=options.length<2;
  if (shortcuts.hidden) return;
  const groups=[
    [t("Conversation","对话"), ["discuss","short","auto"]],
    [t("Read a passage","阅读文章"), ["study","screen","passage","quote","highlight","navigate","compose"]],
    [t("Page and document","阅读页面与文档"), ["wide","guided","screenshot","extract"]],
    [t("Character and word origins","字形与词源"), ["inquiry","plates","entry","date","illustrate"]],
    [t("Amounts","金额"), ["receipt"]],
  ];
  const byName=new Map(options.map(o=>[o.value,o]));
  const parts=[];
  for (const [name,list] of groups) {
    const section=document.createElement("optgroup");section.label=name;
    for (const value of list) if (byName.has(value)) {
      section.append(byName.get(value));
      byName.delete(value);
    }
    if (section.children.length) parts.push(section);
  }
  menu.replaceChildren(...parts,...byName.values());
  menu.value=selected;
  const choices=[
    ["discuss",t("Chat","对话")],
    ["study",t("Ask about a passage","阅读追问")],
    ["wide",t("Read an image or PDF","阅读图片或 PDF")],
    ["inquiry",t("Trace a character","汉字演变")],
    ["entry",t("Look up a word","查英文词源")],
    ["receipt",t("Check a receipt","小票核对")],
  ];
  let count=0;
  for(let [code,title] of choices) {
    if (code==="inquiry" && !state.cap.inquiry?.length) code="plates";
    if (!options.some(o=>o.value===code)) continue;
    const b=el("button",title,"task");
    b.type="button";b.dataset.for=code;b.setAttribute("aria-controls","action intro");
    b.addEventListener("click",()=>{
      if(state.busy || menu.value===code)return;
      menu.value=code;
      menu.dispatchEvent(new Event("change",{bubbles:true}));
    });
    shortcuts.append(b);count++;
  }
  shortcuts.hidden=count<2;
}
function pictureChoices(m) {
  const group = $("pictureChoices");
  const menu = $("action");
  const hasPhoto = state.page && !state.reference &&
    !/\.(txt|eqg|eqp|pdf)$/i.test(state.page.name);
  const modes = ["discuss", "wide", "guided"];
  group.hidden = !hasPhoto || state.ticket != null ||
    !(m === "auto" || modes.includes(m)) ||
    !modes.every(k => [...menu.options].some(o => o.value === k));
  if (group.hidden) return;
  if (!group.childElementCount) {
    for (const key of modes) {
      const button = el("button", "");
      button.type = "button";
      button.dataset.route = key;
      button.setAttribute("aria-controls", "action help intro");
      button.onclick = () => {
        if (state.busy || menu.value === key) return;
        menu.value = key;
        menu.dispatchEvent(new Event("change", {bubbles: true}));
      };
      group.append(button);
    }
  }
  group.setAttribute("aria-label", t("Read the attached image with Qwen3-VL-8B", "使用 Qwen3-VL-8B 阅读附图"));
  const labels = {
    discuss: t("Chat", "对话"),
    wide: t("Whole image", "整图简答"),
    guided: t("Selected areas", "选区简答"),
  };
  for (const button of group.children) {
    const key = button.dataset.route;
    button.disabled = state.busy;
    button.setAttribute("aria-pressed", String(key === (m === "auto" ? "discuss" : m)));
    button.textContent = labels[key];
  }
}
function readerStatus(m) {
  pictureChoices(m);
  const tasks=$("tasklist");
  if(tasks) {
    tasks.setAttribute("aria-label",t("Choose a task","选择任务"));
    for (const button of tasks.children) button.setAttribute("aria-pressed",String(button.dataset.for===m));
  }
  let choose=$("lineCamera");
  if(!choose && state.cap?.line_camera) {
    choose=el("button","","link");
    choose.type="button";
    choose.id="lineCamera";
    choose.setAttribute("aria-pressed","false");
    choose.setAttribute("aria-controls","help intro notice");
    choose.addEventListener("click",()=>{
      if(state.busy)return;
      choose.setAttribute("aria-pressed",String(choose.getAttribute("aria-pressed")!=="true"));
      start(!!state.ticket);
    });
    $("write").insertBefore(choose,$("compose"));
  }
  if(choose)choose.hidden=(m!=="study"||!state.cap?.line_camera);
  if (!state.cap?.study || m!=="study") return;
  const tag=choose?.getAttribute("aria-pressed")==="true" ? "printed" : state.cap.study;
  if (choose) {
    const selected=tag==="printed";
    choose.textContent=selected ? t("✓ English screenshot reader","✓ 英文截图阅读") : t("Use English screenshot reader","启用英文截图阅读");
    choose.title=selected ? t("Switch back to general reading and start a new conversation","切回通用阅读，并开始新对话") : t("Read printed English lines. Changing readers starts a new conversation.","逐行读取印刷英文。切换阅读方式将开始新对话。");
    choose.style.margin="0 4px 10px";
  }
  const device=state.cap.about.device==="cuda:0" ? "GPU" : "CPU";
  $("notice").textContent = t(
    "EquiSymbol · Local "+device+" · Check the marked passage. A short learned answer may have no quotation.",
    "EquiSymbol · 本地 "+device+" · 请复核高亮原文。模型生成的简短回答可能没有直接引文。");
  const phase = tag==="printed" ? t("Read a clear screenshot of English text or paste a passage. Open the answer to compare the original marks with the model’s reading.", "选用清晰的英文截图，或粘贴文章。展开回答，可对照原始笔画与模型辨认的字形。")
    : tag==="motion" ? t("Use an English story. Type a question or show its picture, then follow up on the same page. Check quoted answers against the highlighted marks.","使用英文短文。可以输入问题或上传问题图片，然后在同一页追问。请对照高亮原文核对摘录。")
    : tag==="english" ? t("Use an English passage. Each question can refer to the last one.","请使用英文材料。可以联系前一问继续追问。")
    : tag==="adaptive" ? t("The reader chooses between a conversation and an independent quotation. It can decline to quote.","模型可选择连续问答或独立摘录，也可拒绝摘录。")
    : t("Paste English or Chinese text or open saved marks. Check the proposed supporting lines.","请粘贴英文或中文文章，或打开保存的字形。请核对模型标出的依据。");
  $("intro").textContent=phase+" "+t("Use up to 4,096 marks and ask one short question at a time.","长度上限为 4,096 个字形。每次请提一个简短问题。");
}
function describe() {
  const c = state.cap;
  if (!c) return;
  document.documentElement.lang = cn ? "zh" : "en";
  document.title = t("Reading room · EquiSymbol", "阅览室 · EquiSymbol");
  document.querySelectorAll("[data-word]").forEach((n) => {
    n.dataset.en ||= n.textContent;
    n.textContent = cn ? text[n.dataset.word] : n.dataset.en;
  });
  $("locale").textContent = t("中文", "English");
  $("state").textContent = c.about.writer
    ? t("Local · visual", "本地视觉模型")
    : t("Local · CPU", "本地 CPU");
  $("state").dataset.ready = "yes";
  $("number").placeholder = t("Auto", "自动");
  const papersLink=document.querySelector('[data-word="papers"]');
  if(papersLink)papersLink.hidden=!c.papers;
  const only = c.about.only;
  if (only === "study") {
    document.querySelector('[data-word="desk"]').hidden = true;
    document.querySelector('[data-word="talk"]').textContent = t("Read a passage","阅读短文");
    document.title=t("Read a passage · EquiSymbol","阅读短文 · EquiSymbol");
    $("state").textContent=c.about.device==="cuda:0" ? t("Native · GPU","自研模型 · GPU") : t("Native · CPU","自研模型 · CPU");
  }
  if (only === "receipt") {
    document.querySelector('[data-word="desk"]').hidden = true;
    document.querySelector('[data-word="talk"]').textContent = t("Receipts", "小票");
  }
  const old = $("action").value,
    cover = $("volume").value;
  $("action").replaceChildren();
  for (const [k, [name]] of Object.entries(modes())) {
    if (only && only !== k) continue;
    if (["compose", "highlight", "navigate", "quote", "screen", "passage", "study", "receipt"].includes(k)) {
      if (c[k]) opt("action", k, name);
      continue;
    }
    if (k === "short") { if (c.short) opt("action", k, name); continue; }
    if (k === "inquiry") {
      if (c.inquiry?.length) opt("action", k, name);
      continue;
    }
    if (k === "screenshot") {
      if (c.about.modes?.includes(k)) opt("action", k, name);
      continue;
    }
    if (
      ["entry", "date"].includes(k)
        ? (c.fields || []).some((volume) => volume.tasks.includes(k))
        : k === "plates"
          ? c.plates
          : k === "extract" ||
            (c.about.writer && (["discuss", "wide", "guided"].includes(k) || c.about.shelf))
    )
      opt("action", k, name);
  }
  if (only || old) $("action").value = only || old;
  organizeReaders();
  show("volume", c.books.length);
  show("shelf", c.books.length);
  show("bookpick", c.books.length);
  $("volume").replaceChildren();
  opt("volume", "", t("No book selected", "不选书"));
  opt("volume", "*", t("Search all books", "搜索全部书籍"));
  c.books.forEach((b, n) => opt("volume", String(n), b.name));
  $("volume").value = cover;
  const edition = $("edition").value;
  $("edition").replaceChildren();
  $("editionLabel").textContent = t("History volume", "演变字典");
  opt("edition", "", t("Search both volumes", "搜索两卷"));
  (c.editions || []).forEach((b) => opt("edition", b.id, b.name));
  $("edition").value = edition;
  state.intro = c.about.writer
    ? t(
        "Start with a question, add a document, or paste a screenshot. Open the glyphs behind an answer to see what the model actually wrote.",
        "直接提问，也可以添加文档或粘贴截图。点开答案字形，查看模型实际写出的内容。",
      )
    : t(
        "Open a document and ask a short question. The native reader will select marks from the original page.",
        "请添加资料，提出一个简短的问题。自研模型会从页面中选取原始字形。",
      );
  state.notice = only === "receipt"
    ? t("Local reading · Check every amount and currency against the original.", "本地读取 · 请对照原件逐项核实金额和币种。")
    : c.about.writer
    ? t(
        "Local processing · EquiSymbol with Qwen3-VL · Check important details against the source.",
        "本地处理 · EquiSymbol 与 Qwen3-VL · 重要信息请核对原文。",
      )
    : t(
        "Local processing · Native extraction only · Optical readings can be wrong.",
        "本地处理 · 仅提取原文字形 · 图像识别可能出错。",
      );
  update();
}
function note(msg = "", bad = false) {
  $("note").textContent = msg;
  $("note").classList.toggle("bad", bad);
}
function busy(value) {
  state.busy = value;
  document
    .querySelectorAll("main button:not(.proof),main select,main input,main textarea")
    .forEach((n) => (n.disabled = value));
  $("locale").disabled = value;
}
function followText() {
  if (state.ticket) {
    const seconds = Math.max(0, Math.ceil((state.deadline - Date.now()) / 1000));
    if (seconds > 0) {
      note(t("Conversation active · ", "可继续追问 · ") + seconds + t(" s left", " 秒后过期"));
    } else {
      state.ticket = null;
      update();
      note(
        t(
          "Conversation expired. Your next question starts fresh.",
          "对话状态已过期。下一次提问将独立进行。",
        ),
      );
    }
  }
}
function update() {
  const m = $("action").value;
  const v = ["compose", "highlight", "navigate", "quote", "screen", "passage", "study", "receipt"].includes(m) ? "" : $("volume").value,
    isPDF = !["compose", "highlight", "navigate", "quote", "screen", "passage", "study", "receipt"].includes(m) && !!state.page?.name.toLowerCase().endsWith(".pdf");
  if (!state.cap || !m) return;
  const book = v !== "" && v !== "*" ? state.cap.books[Number(v)] : null;
  const automatic = isPDF && state.cap.search_pdf;
  const compare = !!book && m === "wide" && state.cap.compare_pages;
  const review = $("spread").querySelector('[value="compare"]');
  review.hidden = review.disabled = !compare;
  if (!compare && $("spread").value === "compare") $("spread").value = "single";
  for (const option of $("spread").options) {
    if (["pair", "two"].includes(option.value)) option.hidden = option.disabled = !automatic;
  }
  if (!automatic && ["pair", "two"].includes($("spread").value)) $("spread").value = "single";
  const spread = $("spread").value, manual = spread === "manual";
  $("help").textContent = m === "highlight" && state.cap.camera === "crop1"
    ? t("Use a short passage or a clear, single column of dark Chinese print. The camera returns original strokes. A border or line break can change the answer. The reader always quotes a passage, so check the highlight.",
        "可粘贴一段短文，或打开浅底深字、横排单栏的中文图片。模型会摘录原始笔画。边框和换行可能改变结果，即使答案缺失也会选择一段，请核对高亮原文。")
    : modes()[m][1];
  $("attach").classList.toggle("filled", !!v);
  show("attached", !!state.page);
  show("attach", !state.page);
  const editing = !!state.page && !state.reference && isText(state.page);
  const money = m === "receipt";
  show("paste", !money && (!state.page || editing));
  $("compose").classList.toggle("money",money);
  show("format", !money);
  show("choose", !money);
  const photoAction=document.querySelector("#photo [data-word]");
  photoAction.textContent=money ? t("Open a receipt","打开小票") : t(photoAction.dataset.en,text.askFile);
  const hint=document.querySelector("#attach small");
  hint.textContent = money ? t("PNG, JPEG, WebP or EQP", "PNG、JPEG、WebP 或 EQP") : t(hint.dataset.en,text.formats);
  $("page").accept=money ? ".eqp,image/png,image/jpeg,image/webp" : ".pdf,.txt,.eqp,image/png,image/jpeg,image/webp,.eqg";
  document.querySelector("#send span").textContent=money ? (state.cap.about.total_only ? t("Read total","读取总额") : t("Read amounts","读取金额")) : t("Ask",text.send);
  $("pasteLabel").textContent = editing ? t("Edit text", "编辑文字") : t("Paste text", "粘贴文字");
  const printed = ["entry", "date"].includes(m);
  show("picker", m!=="short" && !printed && !["illustrate", "plates", "inquiry"].includes(m));
  show("printed", printed);
  if (printed) {
    const old = $("dictionary").value;
    $("fieldLabel").textContent = t("English dictionary", "英语词典");
    $("dictionary").replaceChildren();
    state.cap.fields
      .filter((b) => b.tasks.includes(m))
      .forEach((b) => opt("dictionary", b.id, b.name));
    if ([...$("dictionary").options].some((o) => o.value === old)) $("dictionary").value = old;
    const d = state.cap.fields.find((b) => b.id === $("dictionary").value);
    show("matching", Array.isArray(d?.unique));
    $("matchLabel").textContent = t("Show approximate matches", "允许近似匹配");
    $("matchRule").textContent = $("suggest").checked
      ? t("A similar spelling can lead to the wrong word. Check the scan.", "近似拼写可能指向别的词，请核对原书。")
      : d?.unique?.includes(m)
        ? t("Only a single matching optical spelling can return a page.", "只返回识别拼写唯一匹配的页面。")
        : t("This search offers approximate matches only. Enable them to continue.", "此项搜索只提供近似匹配。请勾选后再查询。");
  }
  show("archive", m === "plates" || m === "inquiry");
  const edition = $("edition");
  edition.required = m === "inquiry";
  for (const o of edition.options) {
    if (!o.value) o.textContent = edition.required ? t("Choose a volume", "请选择一卷") : t("Search both volumes", "搜索两卷");
    o.disabled = edition.required && !state.cap.inquiry?.includes(o.value);
  }
  if (edition.selectedOptions[0]?.disabled) edition.value = "";
  if (m === "plates") {
    $("help").textContent =
      (state.cap.history.preview ? t("Research preview. ", "研究预览。") : "") +
      (state.cap.history.role
        ? t(
            "Ask about one character. Verify the original column.",
            "可用自然语言询问一个字。请核对原书图列。",
          )
        : t(
            "Enter just one character, or a short question about it. Avoid naming two characters.",
            "请输入单个汉字或关于它的简短问题，避免同时提及两个字。",
          ));
  }
  if (
    v &&
    !printed &&
    state.cap.semantic &&
    spread === "single" &&
    !["short", "plates", "inquiry", "illustrate"].includes(m) &&
    !$("number").value
  )
    $("help").textContent += t(
      " Book search uses the 2B page encoder.",
      " 书籍检索启用 2B 页面编码器。",
    );
  if (spread === "compare" && compare) {
    $("help").textContent += t(
      " The writer checks up to five candidate pages against your question before reading one. Allow several extra seconds.",
      " 模型会对照问题逐页检查最多五张候选页，再选一页阅读。需要多等几秒。");
  } else if (spread !== "single" && (isPDF || book) && !$("picker").hidden) {
    $("help").textContent += manual
      ? t(" Both pages share one view. Check small print at full size.",
          " 两页合成一个视图。请放大核对小字。")
      : t(" Experimental search. The document is read in full to find a pair of pages.",
          " 实验性检索。读取整份文档以寻找两页资料。");
  } else if (isPDF && !$("picker").hidden && !v) {
    $("help").textContent += $("number").value
      ? t(" Only your chosen page will be rendered.", " 仅读取指定页。")
      : state.cap.search_pdf
        ? t(
            " Experimental picture search reads the PDF once. Enter a page number to skip the search.",
            " 实验性图像检索会读取整份文档。指定页码可跳过检索。",
          )
        : t(
            " The first search reads the whole PDF. Enter a page number to skip it.",
            " 首次检索需读取整份文档。指定页码可跳过检索。",
          );
  }
  const paged = !$("picker").hidden && (isPDF || !!book);
  show("spreadRow", paged && !!state.cap.spread);
  show("pageRow", paged && (manual || spread === "single"));
  for (const id of ["join", "second"]) show(id, manual);
  $("number").placeholder = manual ? t("First", "首页") : t("Auto", "自动");
  $("second").placeholder = t("Second", "次页");
  $("total").textContent = book ? "/ " + book.count : "";
  for (const id of ["number", "second"]) {
    if (book) $(id).max = book.count;
    else $(id).removeAttribute("max");
  }
  const lookup = m==="short" || printed || ["illustrate", "plates", "inquiry", "compose", "highlight", "navigate", "quote", "screen", "passage", "study", "receipt"].includes(m);
  const short = {
    wide: t("Ask about the whole page.", "查看整页，简短作答。"),
    guided: t("Read selected areas.", "查看选区，简短作答。"),
    short: t("Ask for a short answer.", "请简短作答。"),
    entry: t("Look up an English word.", "查找英文词条。"),
    date: t("When was the word recorded?", "这个词见于哪个年代？"),
    illustrate: t("Open the illustrated dictionary.", "查阅图解字典。"),
    plates: t("Trace a Chinese character.", "查看汉字的历史字形。"),
    inquiry: t("Read an illustrated entry.", "查阅图文词条。"),
    screen: t("Does this passage answer the question?", "这段文字能回答问题吗？"),
    receipt: t("Read a receipt from its printed lines.", "对照小票原文读取金额。"),
    study: t("Ask about this passage.", "就这段文字提问。"),
    passage: t("Ask about the passage.", "向这段材料提问。"),
    quote: t("Which passage answers the question?", "答案在短文中的哪一处？"),
    highlight: t("Find the answer in this passage.", "从短文中摘录答案。"),
    navigate: t("Find a quote in the original.", "在原文中寻找答案。"),
    compose: t("Write one mark at a time.", "逐个字形书写答案。"),
    extract: t("Find a passage on the page.", "从页面中摘录原文。"),
  };
  document.querySelector("#hello h1").textContent = short[m] || t("Ask in words or pictures.", text.welcome);
  $("intro").textContent = short[m] ? $("help").textContent : state.intro;
  $("notice").textContent=state.notice;
  readerStatus(m);
  show("bookpick", !lookup && state.cap.books.length > 0);
  const code = $("format").value;
  show("picked", !money && !!state.question);
  show("words", !money && code !== "file");
  $("words").required = !money && code !== "file";
  $("words").placeholder =
    code === "ids"
      ? t("Native numeric IDs, separated by spaces", "输入以空格分隔的自研词元编号")
      : state.ticket
        ? t("Ask a follow-up", "继续追问")
        : m === "entry"
          ? t("Enter one English word", "请输入一个英文单词")
          : m === "date"
            ? t("Ask about one word in English", "请用英语询问单个词的年代")
            : m === "plates" || m === "illustrate"
              ? t("Enter one Chinese character", "请输入一个汉字")
              : t("Ask a question", "请输入问题");
  $("choose").textContent =
    code === "file" ? t("Choose file", "选择文件") : t("Picture or glyphs", "图片或字形");
  show("fresh", !!state.ticket);
  $("scope").textContent =
    paged && spread === "compare"
      ? t("Check the chosen sheet. The answer may be on another page.", "请核对选中页，答案也可能在别处。")
      : paged && spread !== "single"
      ? t("The two sheets appear in document order with a white gap.", "两页按原书顺序排列，中间留白。")
      : v && !$("picker").hidden
      ? t(
          "Page ranking can miss. Open the selected page or give its number.",
          "检索可能出错。请查看原页，或指定页码。",
        )
      : isPDF && !$("picker").hidden
        ? t(
            "One page is read per answer. Blank page number selects automatically.",
            "每次阅读一页。页码留空时自动选择。",
          )
        : "";
}
function clearOrigin() {
  show("origin", false);
  $("sample").removeAttribute("src");
  $("ranked").replaceChildren();
  $("where").textContent = "";
}
function start(over = false) {
  const previous = state.ticket;
  state.ticket = null;
  state.deadline = 0;
  clearOrigin();
  if (previous && !state.busy) state.pending = send("/forget", {}).catch(() => null);
  if (over) note(t("This question will start a new conversation.", "下一次提问将独立进行。"));
  else note();
  update();
}
function noPage() {
  state.page = null;
  state.reference = null;
  $("spread").value = "single";
  $("second").value = "";
  $("page").value = "";
  $("filename").textContent = "";
  $("number").value = "";
}
function noQuestion() {
  state.question = null;
  $("qname").textContent = "";
  $("qfile").value = "";
  $("format").value = "text";
}
function removeAll() {
  $("suggest").checked = false;
  start();
  noPage();
  noQuestion();
  $("volume").value = "";
  $("words").value = "";
  $("thread").replaceChildren();
  $("large").removeAttribute("src");
  state.urls.forEach((url) => URL.revokeObjectURL(url));
  state.urls = [];
  state.cards = 0;
  show("hello");
  update();
  $("words").focus();
}
function pick(file, asPage, reference = null) {
  if (!file || state.busy || !state.cap) return;
  if ($("action").value === "receipt") asPage = true;
  const pdf = file.name.toLowerCase().endsWith(".pdf");
  if (
    !file.size ||
    file.size > (pdf ? state.cap.bytes_pdf : state.cap.bytes_page) ||
    (pdf && !asPage)
  ) {
    note(
      t(
        "Check the file size. Only the source accepts PDFs.",
        "请检查文件大小。PDF 只能作为阅读资料。",
      ),
      true,
    );
    return;
  }
  if (asPage) {
    state.page = file;
    state.reference = reference;
    $("spread").value = "single";
    $("second").value = "";
    $("filename").textContent = file.name;
    $("number").value = "";
    $("volume").value = "";
    if (["short","illustrate", "plates", "inquiry", "entry", "date"].includes($("action").value))
      $("action").value = state.cap.about.writer ? "discuss" : "extract";
    start();
    $("words").focus();
  } else {
    state.question = file;
    $("qname").textContent = file.name;
    $("format").value = "file";
    update();
  }
}
function drag(node, asPage) {
  node.ondragover = (e) => {
    e.preventDefault();
    node.classList.add("active");
  };
  node.ondragleave = () => node.classList.remove("active");
  node.ondrop = (e) => {
    node.classList.remove("active");
    e.preventDefault();
    if (e.dataTransfer.files.length === 1) pick(e.dataTransfer.files[0], asPage);
  };
}
function isText(file) {
  return file.name.toLowerCase().endsWith(".txt");
}
async function textOf(file) {
  if (file.size > 8192 * 4 + 3) throw Error("input");
  let value;
  try {
    value = new TextDecoder("utf-8", {fatal: true}).decode(await file.arrayBuffer());
  } catch { throw Error("input"); }
  if (!value.trim() || value.includes("\0") || Array.from(value).length > 8192) throw Error("input");
  return value;
}
async function fileBody(file) {
  if (isText(file)) return {kind: "text", value: await textOf(file)};
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () =>
      resolve({
        kind: file.name.toLowerCase().endsWith(".eqp")
          ? "eqp"
          : file.name.toLowerCase().endsWith(".eqg")
            ? "eqg"
            : "photo",
        value: r.result.split(",")[1],
      });
    r.onerror = () => reject(new Error("input"));
    r.readAsDataURL(file);
  });
}
function packet(key, body) {
  const data = atob(body),
    bytes = Uint8Array.from(data, (s) => s.charCodeAt(0));
  const file = new Blob([bytes], {
    type: key.endsWith(".png") ? "image/png" : "application/octet-stream",
  });
  const ref = URL.createObjectURL(file);
  state.urls.push(ref);
  return { file, ref };
}
function view(src, title) {
  $("viewname").textContent = title;
  $("large").src = src;
  $("large").alt = title;
  $("viewer").showModal();
}
function proof(root, file, title) {
  if (!file) return;
  const button = el("button", null, "proof"),
    image = el("img");
  button.type = "button";
  image.src = file.ref;
  image.alt = title;
  button.title = title;
  button.append(image);
  button.onclick = () => view(file.ref, title);
  root.append(button);
}
function links(root, assets, keys) {
  const box = el("div", null, "actions");
  for (const [key, label] of Object.entries(keys)) {
    const data = assets[key];
    if (!data) continue;
    const a = el("a", label);
    a.download = key;
    a.href = data.ref;
    box.append(a);
  }
  if (box.childElementCount) root.append(box);
  return box;
}
function shapeTrace(section, r, assets) {
  const trace = r.trace.slice(0, -1);
  section.append(el("p", t(
    "Native writer · inspect each mark below. The strongest route can share its vote with other routes. Its weight measures a writing choice, not factual accuracy.",
    "自研模型 · 可逐字查看下方标记。同一字形可能来自多条路径，这里显示最强的一条。概率描述模型如何书写，不能判断答案是否属实。",
  ), "caption"));
  if (!trace.length) return;
  const deck = el("div", null, "shape-deck");
  const heading = el("div", null, "shape-title");
  const thumb = el("canvas");
  thumb.width = thumb.height = 60;
  thumb.setAttribute("aria-hidden", "true");
  const line = el("div");
  const readout = el("strong");
  const weights = el("div", null, "caption");
  readout.setAttribute("aria-live", "polite");
  line.append(readout, weights);
  const sheet = el("canvas");
  sheet.className = "shape-source";
  const bar = el("input");
  bar.type = "range";
  bar.min = 1;
  bar.max = trace.length;
  bar.step = 1;
  bar.value = 1;
  bar.setAttribute("aria-label", t("Choose an output glyph", "选择输出字形"));
  function move(dx) {
    const index = Math.max(1, Math.min(trace.length, Number(bar.value) + dx));
    bar.value = index;
    paint();
  }
  function button(glyph, label, offset) {
    const b = el("button", glyph);
    b.type = "button";
    b.setAttribute("aria-label", label);
    b.onclick = () => move(offset);
    return b;
  }
  const prev = button("‹", t("Previous glyph", "上一个字形"), -1);
  const next = button("›", t("Next glyph", "下一个字形"), 1);
  heading.append(thumb, line, prev, next);
  bar.oninput = () => move(0);
  deck.append(heading, bar, sheet);
  section.append(deck);
  const pics = {};
  for (const name of ["source", "question", "answer"]) {
    const im = new Image();
    pics[name] = im;
    im.onload = paint;
    im.src = assets[name + ".png"].ref;
  }
  function paint() {
    const i = Number(bar.value) - 1;
    const a = trace[i], code = a.op;
    const label = code === "draw" ? t("Drawn from the bank", "从字形库写出")
      : code === "continue" ? t("Follow the next mark", "沿原文续写")
      : t("Copy from a position", "从所选位置复制");
    const name = a.field === "question" ? t("question", "问题") : t("passage", "原文");
    readout.textContent = (i + 1) + " / " + trace.length + " · " + label +
      (a.field ? " · " + name + " " + (a.index + 1) : "");
    weights.textContent = t("Mark probability ", "字形概率 ") + (100*a.mass).toFixed(1) +
      t("% · this route’s share ", "% · 该路径占比 ") + (100*a.component/a.mass).toFixed(1) + "%";
    prev.disabled = !i;
    next.disabled = i + 1 === trace.length;
    const art = pics.answer;
    if (art?.naturalWidth) {
      const ctx = thumb.getContext("2d");
      const [x,y,u,v] = a.rect, w = u-x, h = v-y;
      const s = 52/Math.max(w,h);
      ctx.clearRect(0,0,60,60);
      ctx.drawImage(art,x,y,w,h,(60-s*w)/2,(60-s*h)/2,s*w,s*h);
    }
    const src = pics[a.field];
    sheet.hidden = !src?.naturalWidth;
    if (sheet.hidden) return;
    const [x,y,u,v] = a.box;
    const vw=Math.min(src.width,Math.max(480,8*(u-x)));
    const vh=Math.min(src.height,Math.max(116,3*(v-y)));
    const x0=Math.max(0,Math.min(src.width-vw, Math.round((x+u-vw)/2)));
    const y0=Math.max(0,Math.min(src.height-vh, Math.round((y+v-vh)/2)));
    sheet.width = vw;
    sheet.height = vh;
    sheet.setAttribute("aria-label", t("Original in ", "字形所在位置 · ") + name + " " + (a.index+1));
    const ctx = sheet.getContext("2d");
    ctx.drawImage(src,x0,y0,vw,vh,0,0,vw,vh);
    ctx.strokeStyle="#b04b14";
    ctx.lineWidth=2;
    ctx.strokeRect(x-x0+1,y-y0+1,u-x-2,v-y-2);
  }
  paint();
}
function amounts(section, r, assets) {
  const names = {
    subtotal:t("Subtotal","小计"), tax:t("Tax","税额"), total:t("Total","总额"),
    cash:t("Cash","现金"), change:t("Change","找零"),
  };
  section.append(el("p", t("Compare each crop with the transcription. The model can choose the wrong line or miss a number. No currency or arithmetic check.",
    "请对照左侧原图和辨认结果。模型可能读错行或漏读金额。币种和加总关系未经核验。"), "warning"));
  const sheet=el("div",null,"money-table");
  for (const f of r.fields) {
    const line=el("div",null,"money-row");
    const name=names[f.name];
    const slot=el("div");
    slot.append(el("strong",name));
    const value=f.status==="complete" ? f.value : f.status==="absent" ? t("Not detected","未检出") : t("Incomplete","未读全");
    slot.append(el("div",value,"amount"));
    line.append(slot);
    if (f.witness) proof(line,assets[f.name+"-source.png"],t("Source","原图")+" · "+name);
    else line.append(el("span","–","caption"));
    if (f.answer) proof(line,assets[f.name+".png"],t("Glyph reading","辨认字形")+" · "+name);
    else line.append(el("span","–","caption"));
    sheet.append(line);
  }
  section.append(sheet);
  section.append(el("p", t("Each row shows the original crop and the glyphs read from it. A question mark means no location was selected. It never means zero. Open a picture to enlarge it.",
    "每行依次显示原图和模型输出的字形。问号表示模型没有选中位置，不等于零。点击图片可放大。"),"caption"));
}
function identity(r) {
  if (r.mode === "study") return ["answer", r.reading.answer.text, r.stop, r.complete];
  if (r.mode==="receipt") return ["answer", null, r.stop, r.complete];
  if (["navigate", "highlight", "quote", "screen", "passage"].includes(r.mode)) return ["answer", r.copy, r.stop, r.complete];
  if (r.mode === "compose") return ["answer", null, r.stop, r.complete];
  if (r.format === "EquiSymbol/PrintedField/1")
    return ["answer", null, r.stop, r.status === "ready"];
  if (r.mode === "short" || r.mode === "discuss") return ["written", r.answer.text, r.answer.stop, r.answer.valid];
  if (r.written?.[r.mode]) {
    const a = r.written[r.mode].answer;
    return [r.mode + "-written", a.text, a.stop, a.valid];
  }
  if (r.mode === "extract")
    return ["answer", r.evidence.readback, r.evidence.stop, r.evidence.complete];
  if (r.reply)
    return ["answer", r.reply.text, r.reply.stop, r.reply.present && r.reply.stop !== "cap"];
  if (r.format === "EquiSymbol/BookHistory/1")
    return ["history", null, r.selection.status, r.selection.status === "ready"];
  throw Error("response");
}
function origin(r, assets) {
  const p = r.citation,
    doc =
      (["compose", "highlight", "navigate", "quote", "screen", "passage", "receipt"].includes(r.mode) && assets["source.png"]) ||
      (r.mode === "inquiry" && assets["original.png"]) ||
      assets["page.png"] ||
      assets["selection.png"] ||
      assets["original.png"] ||
      assets["reference.png"];
  if (!r.follow) clearOrigin();
  if (doc) {
    $("sample").src = doc.ref;
    $("sample").alt = t("Original page", "原始页面");
    $("sourceView").onclick = () => view(doc.ref, $("sample").alt);
    show("sourceView");
    show("origin");
  }
  if (p) {
    show("origin");
    const selected =
      (p.book ? p.book + " · " : "") +
      (p.numbers ? t("Pages ", "第 ") : t("Page ", "第 ")) +
      (p.numbers ? p.numbers.join(t(" and ", "、")) : p.number) +
      (cn ? " 页" : "") +
      " / " +
      p.count +
      (p.rank?.method === "compare"
        ? t(" · compared ", " · 已比较 ") + p.rank.compared + t(" pages", " 页")
        : p.rank?.method === "joint_typed"
        ? t(" · print and text search", " · 视觉与文字联合检索")
        : p.rank?.method === "picture_pair"
          ? t(" · joint search", " · 联合检索")
          : p.rank?.method === "picture_two"
            ? t(" · top two", " · 排名前两页")
            : p.rank?.method === "picture"
          ? t(" · picture search", " · 图像检索")
          : "");
    $("where").textContent =
      selected +
      (p.origin === "printed" ? t(" · same sheet", " · 同一原页") : "") +
      (p.rank ? t(" · auto", " · 自动") : "") +
      (p.rank?.ties > 1 ? t(" · tied", " · 并列") : "") +
      (p.rank?.reused ? t(" · index reused", " · 使用缓存索引") : "");
    $("ranked").replaceChildren();
    const choices = p.rank?.results?.slice(1, p.rank?.method === "compare" ? 5 : 4) || [];
    for (const alt of choices) {
      const name = alt.book && alt.book !== p.book ? alt.book + " · " : "";
      const b = el("button", name + t("p. ", "第 ") + alt.page + (cn ? " 页" : ""));
      b.type = "button";
      b.onclick = () => {
        if (alt.book) {
          const i = state.cap.books.findIndex((v) => v.name === alt.book);
          if (i < 0) return;
          $("volume").value = String(i);
        }
        $("spread").value = "single";
        $("number").value = alt.page;
        start(true);
      };
      $("ranked").append(b);
    }
    return selected;
  }
  return "";
}
function inspectPage(line, assets, r) {
  if (!state.cap.about.writer || !assets["original.png"]) return;
  const next = el("button", t("Ask about this page", "就本页提问"), "link discuss-page");
  next.type = "button";
  next.onclick = () => {
    if (state.busy) return;
    $("action").value = "discuss";
    const p = r.citation;
    const name = p ? p.book + " · " + p.number : "original.png";
    const ref = p
      ? { id: p.id || r.edition, number: p.number, pdf: p.pdf || p.original, raster: p.rgb }
      : null;
    pick(new File([assets["original.png"].file], name, { type: "image/png" }), true, ref);
    $("words").focus();
  };
  line.append(next);
}
function printedReply(section, r, assets) {
  if (r.status === "suggestions_only") {
    section.append(el("p", t(
      "No entry was selected. To see a possible match, enable “Show approximate matches” and ask again.",
      "未选取词条。如需查看候选词，请勾选“允许近似匹配”后重新提问。",
    ), "warning"));
    return;
  }
  if (r.suggestion) {
    section.append(el("p", t(
      "Approximate search. A match may be for a different word. Check the heading in the scan.",
      "近似搜索。匹配的可能是别的词，请核对原书词头。",
    ), "warning approximation"));
  }
  const line = el("div", null, "history-line");
  const tag = r.output?.tag?.text;
  if (r.reading) line.append(el("span", t("Read as ", "识别为 ") + r.reading, "history-tag"));
  if (tag) line.append(el("span", t("Printed code ", "标记读作 ") + tag, "history-tag"));
  inspectPage(line, assets, r);
  section.append(line);
  if (r.reading && r.request?.reading !== r.reading) {
    section.append(
      el(
        "p",
        t(
          "The question and heading readings differ. Check the original before relying on this match.",
          "问题中识别到的单词与词头不同，使用前请核对原图。",
        ),
        "warning",
      ),
    );
  }
  if (r.status !== "ready") {
    section.append(
      el(
        "p",
        r.status === "no_label"
          ? t("A heading was selected but no date was located.", "已定位到词头，未找到年代标记。")
          : r.condition === "ambiguous"
            ? t("More than one heading has this spelling.", "这组拼写对应多个词头。")
            : r.condition === "length"
              ? t("An exact lookup needs 5–16 letters.", "精确查找需要 5 至 16 个字母。")
              : t("No heading was selected.", "未定位到词头。"),
        "warning",
      ),
    );
  }
  if (assets["heading.png"]) {
    section.append(
      el(
        "p",
        t(
          "Original scan below. Optical readings can be wrong.",
          "下方为原始扫描，请核对识别结果。",
        ),
        "caption",
      ),
    );
    const row = el("div", null, "history-line");
    proof(row, assets["heading.png"], t("Heading", "词头"));
    proof(row, assets["label.png"], t("Date label", "年代标记"));
    section.append(row);
  }
}
function historyReply(section, r, assets) {
  const tag = r.request.nominated;
  const line = el("div", null, "history-line");
  if (tag) line.append(el("span", t("Reader saw ", "模型读作 ") + tag, "history-tag"));
  if (r.selection.status !== "ready") {
    const hint = {
      unclear_question: t(
        "I couldn't isolate one character. Try the character alone, in clear print.",
        "无法确定问题指的是哪个字。请单独输入一个字，或提供它的清晰图片。",
      ),
      no_column: t(
        "No column had enough support in this volume. Check the character or try the other volume.",
        "本卷中没有足够可信的图列。请检查所问字形或更换卷册。",
      ),
      ambiguous: t(
        "Several pages are plausible. Try one volume at a time.",
        "有多个可能的页码。请尝试指定一卷。",
      ),
    };
    line.append(el("p", hint[r.selection.status] || t("No selection", "未选中"), "warning"));
    section.append(line);
    return;
  }
  inspectPage(line, assets, r);
  section.append(line);
  section.append(
    el(
      "p",
      t(
        "From the selected column, in print order. Check the heading and labels on the original page. These drawings alone cannot establish a historical sequence.",
        "按所选图列的印刷顺序显示。请核对原页的字头和标注。仅凭本图列无法确定历史先后。",
      ),
      "caption",
    ),
  );
  const drawings = el("ol", null, "history-cells");
  r.source.items.forEach((item, i) => {
    const cell = el("li");
    proof(cell, assets["drawing-" + i + ".png"], t("Drawing ", "字形 ") + (i + 1));
    proof(cell, assets["label-" + i + ".png"], t("Printed label ", "印刷标注 ") + (i + 1));
    drawings.append(cell);
  });
  section.append(drawings);
}
const NOTEBOOK_SHEET="*{box-sizing:border-box}html{background:#f4f3ef;color:#143830;font:16px/1.55 system-ui,sans-serif}\nbody{max-width:58rem;margin:auto;padding:clamp(12px,4vw,42px);overflow-wrap:anywhere}\nheader{border-top:4px solid #174a3f;padding-top:20px;margin-bottom:25px}\n.brand{font-weight:750;letter-spacing:.04em}h1,h2{font-family:Georgia,\"Noto Serif CJK SC\",serif;line-height:1.22;text-wrap:pretty}\nh1{font-weight:500;font-size:clamp(2.2rem,6vw,3.3rem);letter-spacing:-.025em;margin:.25em 0}\nh2{font-weight:600;font-size:clamp(1.45rem,4vw,2rem);margin:.65em 0;white-space:pre-wrap}\np{margin:.45rem 0;max-width:70ch;color:#455e56}.meta,figcaption{font-size:.87rem;letter-spacing:.01em}\nnav{margin-bottom:1.25rem}nav a{display:flex;padding:10px 4px;gap:20px;text-decoration:none;border-top:1px solid #c8d2cb;color:#164d40}\nnav a:hover span{text-decoration:underline}\narticle{background:white;border:1px solid #d6dcd6;border-radius:12px;padding:clamp(14px,4vw,30px);margin-bottom:24px}\narticle:target{outline:2px solid #18765b;outline-offset:3px}\n.byline{display:flex;align-items:baseline;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:.9rem}\n.byline b{white-space:pre-wrap}.warn{font-weight:650;color:#983416}.good{color:#096651}\n.words{white-space:pre-wrap;font-size:1.125rem;line-height:1.65}.context{font-size:.94rem}\nsection{margin:1.4rem 0 .8rem;display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,20rem),1fr))}\nfigure{min-width:0;margin:0;padding:12px;border-radius:6px;border:1px solid #dee4de}\nfigure.answer,figure:only-child{grid-column:1/-1}figure.answer{border-left:4px solid #16634b}\nfigcaption{color:#426359;margin-bottom:9px;font-weight:600}img{display:block;height:auto;max-width:100%}\n.files{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0}a{color:#115440}\n.files a{display:block;max-width:100%;text-decoration:none;background:#e9f2ed;padding:8px 12px;border-radius:6px;font-size:.9rem}\n.files a:hover{background:#d9e9df;text-decoration:underline}\nsummary{cursor:pointer;padding:8px 0;color:#165c4b;font-weight:500}\ndetails{border-top:1px solid #e5eae6;margin-top:15px}dl{font-size:.81rem}dt{font-weight:650;margin-top:.7rem}dd{font-family:monospace;margin:0}\n@media print{html{background:white}body{padding:0}article,figure{break-inside:avoid}nav,details,.files{display:none}}\n";
// Only hold file handles that belong to visible turns. New chat releases the nodes.
const savedReadings = new WeakMap();
const maxNotebookBytes = 48 * 1024 * 1024;

async function readingFile(file) {
  const bytes = await file.arrayBuffer();
  if (!bytes.byteLength) throw Error("integrity");
  const sum = await crypto.subtle.digest("SHA-256", bytes);
  const digest = Array.from(new Uint8Array(sum), n => n.toString(16).padStart(2,"0")).join("");
  return { digest, bytes };
}
function notebookData(bytes, mime) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(Error("unreadable"));
    reader.onload = () => resolve(reader.result);
    reader.readAsDataURL(new Blob([bytes], {type: mime}));
  });
}

// Produce an inert document from plain strings and local binary data. Do not
// serialize the application's DOM, API envelope, ticket, paths or HTML labels.
async function notebook(turns, chinese) {
  if (!turns.length || turns.some(x => !x)) throw Error("empty");
  const size = turns.reduce((n,x)=>n+x.files.reduce((a,y)=>a+y.file.size,0),0);
  if (size > maxNotebookBytes) throw Error("size");
  const tr=(a,b)=>chinese?b:a;
  const doc = document.implementation.createHTMLDocument(tr("Reading notebook","阅读笔记"));
  doc.documentElement.lang = chinese ? "zh-Hans" : "en";
  doc.head.querySelector("title").before(Object.assign(doc.createElement("meta"),{charset:"UTF-8"}));
  doc.head.querySelector("meta").setAttribute("charset","utf-8");
  const add=(p,key,line,cls)=>{
    const node=doc.createElement(key);
    if (line != null) node.textContent=String(line);
    if (cls) node.className=cls;
    p.append(node);
    return node;
  };
  const policy=add(doc.head,"meta");
  policy.httpEquiv="Content-Security-Policy";
  policy.content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'";
  const viewport=add(doc.head,"meta");
  viewport.name="viewport";
  viewport.content="width=device-width,initial-scale=1";
  add(doc.head,"style",NOTEBOOK_SHEET);
  const top=add(doc.body,"header");
  add(top,"div","EquiSymbol","brand");
  add(top,"h1",doc.title);
  add(top,"p",tr("These are model readings. Check the words against the saved images. A finished answer can still be wrong.",
    "以下为模型输出。请对照保存的图像核实，生成完整的答案也可能有误。"));
  if(turns.length>1) {
    const index=add(doc.body,"nav");
    turns.forEach((value,i)=>{
      const row=add(index,"a");
      row.href="#reading-"+(i+1);
      add(row,"b",String(i+1).padStart(2,"0"));
      add(row,"span",value.label);
    });
  }
  const main=add(doc.body,"main");
  for (const [i,value] of turns.entries()) {
    const card=add(main,"article");
    card.id="reading-"+(i+1);
    card.dataset.mode=value.mode;
    const line=add(card,"div",null,"byline");
    add(line,"b",[String(i+1).padStart(2,"0"),value.title].join("   /   "));
    const outcome=add(line,"span",value.ok ? tr("Finished","已完成") : tr("Incomplete or withheld","未完成或未作答"),value.ok?"good":"warn");
    outcome.dataset.complete=String(value.ok);
    add(card,"h2",value.label);
    const text=add(card,"div",value.answer==null ? tr("No text rendition. Inspect the marks below.","无文字转写，请查看下方字形。") : value.answer,"words");
    text.dataset.available=String(value.answer!=null);
    const status=add(card,"p",[value.mode,value.stop,value.seconds.toFixed(2)+" s"].join("  ·  "),"meta");
    status.dataset.stop=String(value.stop);
    for(const note of value.notes) add(card,"p",note,"context");
    const body=add(card,"section");
    const files=add(card,"div",null,"files");
    const detail=add(card,"details");
    add(detail,"summary",tr("More images and file checks","其他图像与文件校验"));
    const other=add(detail,"section");
    const table=add(detail,"dl");
    const seen=new Set();
    const names=new Map([
      [value.base+".png",tr("Original model output","原始模型输出")],
      ["page-marked.png",tr("Location selected on the page","模型定位的证据")],
      ["page-support.png",tr("Supporting passage","参考段落")],
      ["source.png",tr("Source marks","原文字形")],
      ["query-capture.png",tr("Question as supplied","提问图像")],
      ["question.png",tr("Question read by the model","模型读取的问题")],
      ["history.png",tr("Forms in printed order","按印刷顺序排列的字形")],
      ["original.png",tr("Original page","页面原图")],
    ]);
    const priority=key=>names.has(key)?Array.from(names.keys()).indexOf(key):names.size;
    for(const {key,file,expected} of [...value.files].sort((a,b)=>priority(a.key)-priority(b.key))) {
      if (seen.has(key) || !/^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,156}\.(?:png|eqg|eqp)$/.test(key)) throw Error("integrity");
      const {digest,bytes}=await readingFile(file);
      if(digest!==expected)throw Error("integrity");
      seen.add(key);
      let member;
      if(key.endsWith(".png")) {
        if(new DataView(bytes).getUint32(0)!==0x89504e47)throw Error("integrity");
        const figure=add(names.has(key)?body:other,"figure");
        if (key===value.base+".png")figure.className="answer";
        const caption=names.get(key)||key;
        add(figure,"figcaption",caption);
        member=add(figure,"img");
        member.alt=caption;
        member.src=await notebookData(bytes,"image/png");
      } else {
        member=add(files,"a",key);
        member.download=key;
        member.href=await notebookData(bytes,"application/octet-stream");
      }
      member.dataset.file=key;
      member.dataset.sha256=digest;
      add(table,"dt",key+"  ·  "+bytes.byteLength+" B");
      add(table,"dd",digest);
    }
    if (!body.childElementCount) body.remove();
    if (!files.childElementCount) files.remove();
    if (!seen.size) detail.remove();
    else add(detail,"p",tr("SHA-256 of each saved file. Save a glyph stream below the images to read it again.",
      "以上为各文件的 SHA-256 校验值。可保存图像下方的字形流再次阅读。"),"meta");
  }
  return new Blob(["<!doctype html>\n",doc.documentElement.outerHTML],{type:"text/html;charset=utf-8"});
}

function attachNotebook(section, r, assets, item) {
  const files=Object.entries(assets).filter(([k,x])=>x.file && /\.(png|eqg|eqp)$/.test(k))
    .map(([key,x])=>({key,file:x.file,expected:r.sha256?.[key]}));
  const notes=Array.from(new Set(Array.from(section.querySelectorAll(":scope > .caption,:scope > .warning"),
    n=>n.textContent.trim()).filter(Boolean)));
  savedReadings.set(section,{...item,notes,files});
  const row=el("div",null,"save-sheet");
  const info=el("span");
  info.setAttribute("role","status");
  const buttons=[];
  function button(whole) {
    const btn=el("button",whole?t("Save notebook so far","保存至此的笔记"):t("Save this reading","保存本条笔记"),"link");
    btn.type="button";
    btn.dataset.save=whole?"notebook":"reading";
    btn.title=t("Local HTML with the displayed question, response and returned images. Keep private.",
      "在本机保存含提问、回复和原图的 HTML 文件。请妥善保管。");
    btn.onclick=async()=>{
      const rows=Array.from($("thread").querySelectorAll("article"));
      const turns=whole?rows.slice(0,rows.indexOf(section)+1):[section];
      buttons.forEach(x=>x.disabled=true);
      info.textContent=t("Checking files…","正在校验文件…");
      try {
        const payload=await notebook(turns.map(x=>savedReadings.get(x)),cn);
        if(!section.isConnected)return;
        const link=document.createElement("a"),url=URL.createObjectURL(payload);
        link.download="EquiSymbol-"+(whole?"notes":"reading")+"-"+String(rows.indexOf(section)+1).padStart(2,"0")+".html";
        link.href=url;
        document.body.append(link);
        link.click();
        link.remove();
        setTimeout(()=>URL.revokeObjectURL(url),30000);
        info.textContent=t("Includes page images. Keep private.","含页面图像，请妥善保管。");
      } catch(error) {
        info.textContent=error.message==="size"?t("Over 48 MiB. Save fewer readings or individual files.","超过 48 MiB。请分条或分文件保存。"):
          t("Could not verify every file. No notebook saved.","文件校验未通过，未保存笔记。");
      } finally {
        buttons.forEach(x=>x.disabled=false);
      }
    };
    buttons.push(btn);row.append(btn);
  }
  button(false);
  if($("thread").querySelector("article"))button(true);
  row.append(info);
  section.append(row);
}
function addResult(parsed, label) {
  const { record: r, files } = parsed;
  const assets = Object.fromEntries(Object.entries(files).map(([key, x]) => [key, packet(key, x)]));
  const [base, answer, stop, ok] = identity(r);
  const mode = r.mode || "plates";
  const section = el("article");
  section.append(el("div", label, "question"));
  const header = el("div", null, "line");
  const title = mode === "discuss" ? t("Visual reply", "视觉回复") : modes()[mode][0];
  header.append(
    el("strong", title),
    el(
      "span",
      parsed.seconds.toFixed(2) +
        " s" +
        (r.number ? t(" · turn ", " · 第 ") + r.number + (cn ? " 次" : "") : ""),
    ),
  );
  section.append(header);
  const selected = origin(r, assets);
  if (selected) section.append(el("p", selected, "caption"));
  const written = assets[base + ".png"];
  const isField = r.format === "EquiSymbol/PrintedField/1";
  if (mode === "study") {
    const view = r.reading, loc = view.evidence;
    const history = !r.follow ? t("First question", "第一问")
      : view.previous ? t("Read with the preceding question", "参考上一问")
      : t("The previous question did not fit", "上一问过长，本次未纳入");
    section.append(el("p", history, "caption"));
    if (loc) {
      section.append(el("strong", t("Original marks", "原文笔画")));
      proof(section, assets["context.png"], t("Selected marks on the page", "选中的原文字形"));
      section.append(el("p", t("Proposed reading of marks ", "辨认原文字形 ")+(loc.start+1)+"–"+loc.stop, "caption"));
    } else if (r.stop === "declined") {
      section.append(el("p", t("The reader declined this question. Try a more specific wording.", "本次未能定位答案，请尝试更具体的问题。"), "warning"));
    } else {
      section.append(el("p", t("Learned reply without a quotation. Check it against the page.", "模型回答未引用原文，请对照原页确认。"), "caption"));
    }
    proof(section, written, t("Returned marks", "回答字形"));
    if (view.support) {
      const region=view.support;
      section.append(el("strong", t("Suggested passage", "建议核对的段落")));
      proof(section, assets["support.png"], t("Proposed support in original marks", "模型选中的原文字形"));
      section.append(el("p",t("Marks ","第 ")+(region.start+1)+"–"+region.stop+t(". This is a separate prediction. Check whether the passage supports the answer."," 个字形。段落和答案由模型分别预测，请核对原文。"),"caption"));
      links(section,assets,{"page-support.png":t("See on page","查看原页标注"),"support.eqg":t("Save passage","保存段落字形")});
    }
  }
  else if (mode === "receipt") amounts(section,r,assets);
  else if (isField) printedReply(section, r, assets);
  else if (base === "history") historyReply(section, r, assets);
  else if (mode === "quote" || mode === "screen" || mode === "passage") {
    if (ok) {
      const [a,b] = r.location.answer;
      proof(section, written, t("Original marks", "原文字形"));
      section.append(el("p", t(`Marks ${a+1}–${b} of ${r.marks}. Check the picture before using the reading. The pale lines preserve the cuts when you reopen the PNG.`,
        `原文共 ${r.marks} 个字形，摘录第 ${a+1} 至 ${b} 个。请对照图片核实。保存图片后，浅色标尺保留每个字形的边界。`), "caption"));
      proof(section, assets["excerpt.png"], t("Quotation in context", "摘录所在段落"));
    } else {
      section.append(el("p",t("I couldn’t find enough support to quote an answer. Check the passage or rephrase the question.",
        "依据不足，模型没有摘录答案。请检查原文，或换个问法。"),"warning"));
    }
    if (r.attention) {
      const a = r.attention, range = a.context;
      const status = a.above
        ? t("The score clears the cutoff. Check that the quotation actually answers your question.", "评分达到阈值。请核对摘录是否真的回答了你的问题。")
        : t("Weak support. The highlighted passage may not answer this question.", "依据较弱。高亮内容可能没有回答问题。");
      section.append(el("p",status,a.above ? "caption" : "warning"));
      if (a.windows > 1) section.append(el("p",t(
        `The reader compared ${a.windows} sections. The chosen section spans marks ${range[0]+1}–${range[1]}.`,
        `模型比较了 ${a.windows} 个片段，选中的片段覆盖第 ${range[0]+1} 至 ${range[1]} 个字形。`), "caption"));
      if (r.forms.source === "image") {
        proof(section, assets["reading.png"], t("Model’s reading", "模型辨认的字形"));
      }
    }
    if (r.decision) {
      const score=r.decision.score.toFixed(3), threshold=r.decision.cutoff.toFixed(3);
      section.append(el("p",t(`Model score ${score} · cutoff ${threshold}. The score measures support on the model’s own scale.`,
        `模型评分 ${score} · 阈值 ${threshold}。评分不代表正确概率。`), "caption"));
    }
  }
  else if (mode === "navigate" || mode === "highlight") {
    proof(section, written, t("Quoted marks", "原文字形"));
    const [a,b] = r.location.answer;
    section.append(el("p", t(`Marks ${a+1}–${b} of ${r.marks}. Check the highlighted text. The reader always selects a quote.`,`第 ${a+1} 至 ${b} 个字形，共 ${r.marks} 个。即使原文没有答案，模型也会摘录。请核对高亮原文。`), "caption"));
    proof(section, assets["excerpt.png"], t("Quotation in context", "摘录所在段落"));
  }
  else proof(section, written, t("Written glyphs", "输出字形"));
  if ((!ok || !written) && base !== "history" && mode !== "screen" && mode !== "receipt" && mode !== "study" && !isField) {
    section.append(
      el(
        "p",
        stop === "cap"
          ? t(
              "The answer reached its limit and may be incomplete.",
              "达到书写上限，回答可能不完整。",
            )
          : t(
              "No complete answer. Check the source or ask independently.",
              "未获得完整答案。请检查资料或独立提问。",
            ),
        "warning",
      ),
    );
  }
  if (mode === "extract") {
    section.append(
      el(
        "p",
        t(
          "Source marks with an optical reading. Verify both against the page.",
          "下方为光学识别结果，请与原始字形对照。",
        ),
        "caption",
      ),
    );
  }
  if (mode === "illustrate" && assets["reference.png"]) {
    section.append(
      el(
        "p",
        t("Dictionary source · open to verify the forms", "图解字典原图 · 点击查看字形"),
        "caption",
      ),
    );
    proof(section, assets["reference.png"], t("Illustrated source", "字典原图"));
  }
  if (r.evidence?.source?.clipped) {
    section.append(
      el(
        "p",
        t(
          "The native reader reached its mark limit. Check omitted regions.",
          "原文超出可提取字形数，请核对未读区域。",
        ),
        "warning",
      ),
    );
  }
  if (mode === "compose") shapeTrace(section, r, assets);
  if (answer) section.append(el("div", answer, "excerpt"));
  if (mode === "inquiry") {
    if (r.illustrations) {
      historyReply(section, { ...r.illustrations, citation: r.citation }, assets);
    } else {
      section.append(el("p", t(
        "This page had no readable column of historical forms. Inspect the original sheet.",
        "所选页未识别出完整的演变图列，请查看原页。",
      ), "warning"));
      inspectPage(section, assets, r);
    }
  }
  const key = base + ".eqg";
  const buttons = links(section, assets, {
    [key]: mode === "passage" ? t("Save original glyphs", "保存原文字形") : t("Save glyphs", "保存字形"),
    [base + ".png"]: t("Save PNG", "保存图片"),
    ...(mode === "inquiry" ? { "history.eqg": t("Save historical glyphs", "保存历史字形流"), "history.png": t("Save drawings", "保存字形图片") } : {}),
    ...(mode === "study" && r.reading.evidence ? { "source.eqg": t("Save original marks", "保存原笔画"), "page-marked.png": t("Marked page", "查看高亮页") } : {}),
    ...(mode === "passage" ? { "reading.eqg": t("Save proposed glyphs", "保存辨认字形") } : {}),
    "drawings.eqg": t("Historical forms", "历史字形"),
    "page.eqp": t("Save page marks", "保存整页字形"),
  });
  if (assets[key] && mode !== "receipt") {
    const keep = el("button", t("Use as question", "用作问题"), "link");
    keep.type = "button";
    keep.onclick = () => {
      pick(new File([assets[key].file], key), false);
      $("send").focus();
    };
    buttons.append(keep);
  }
  if (r.links) {
    const n = r.trace?.sites.length || 0,
      total = r.trace?.offsets.length || 0;
    const msg =
      r.links.status === "available" && total
        ? t(
            n + " of " + total + " marks linked to this page. A match cannot confirm meaning.",
            "本页匹配 " + n + " / " + total + " 个字形。字形相符不代表语义正确。",
          )
        : t("No link to individual page marks was available.", "未能定位到原页字形。");
    section.append(el("p", msg, "caption"));
    if (assets["marks.png"]) {
      const showMarks = el("button", t("Locate on page", "查看原页位置"), "link");
      showMarks.onclick = () =>
        view(assets["matches.png"].ref, t("Optical matches", "视觉匹配位置"));
      section.append(showMarks);
      proof(section, assets["marks.png"], t("Original matching marks", "匹配到的原始字形"));
    }
  }
  const detail = el("details");
  detail.append(el("summary", t("Inspect input and output", "查看输入与输出")));
  if (r.mode === "short") {
    const path = r.route === "symbols" ? t("Exact spelling recovered from glyphs", "由字形还原文字")
      : r.route==="combined" ? t("Picture and proposed reading", "图片和辨认结果") : t("Read as a picture","读图提问");
    detail.append(el("p", path+" · "+r.answer.size+t(" output marks"," 个输出字形"),"caption"));
    detail.append(el("p",r.instruction,"caption"));
    if(r.proposal) proof(detail,assets["proposal.png"],t("Proposed question","辨认的提问"));
  }
  if (r.mode === "discuss") {
    const material = [
      r.question.glyphs + t(" question marks", " 个问题字形"),
      r.answer.size + t(" output marks", " 个输出字形"),
      r.positions + t(" input positions", " 个输入位置"),
      r.reused + t(" reused", " 个复用位置"),
    ];
    detail.append(el("p", material.join(" · "), "caption"));
  }
  if (r.answer?.feedback) detail.append(el("p", t("Stopped by ", "结束方式 ") + stop, "caption"));
  if (mode === "receipt") proof(detail, assets["source.png"], t("Locations on receipt", "小票选区"));
  proof(detail, assets["question.png"], t("Pictured question", "图像化问题"));
  if (mode === "navigate" || mode === "highlight" || ((mode === "quote" || mode === "screen" || mode === "passage") && ok)) {
    proof(detail, assets["source.png"], t("Original passage", "原文"));
    proof(detail, assets["source-marked.png"], t("Quotation on original", "摘录位置"));
    const [start,end] = r.location.evidence || r.location.quotation;
    const [a,b] = r.location.quotation;
    if (start !== a || end !== b) {
      proof(detail, assets["evidence.png"], t("Highest ranked passage, a different window", "相关性最高的另一段原文"));
    }
  }
  if (mode === "compose") {
    proof(detail, assets["source.png"], t("Pictured passage", "原文字形"));
    proof(detail, assets["source-marked.png"], t("Marks copied from the passage", "从原文复制的字形"));
    proof(detail, assets["question-marked.png"], t("Marks copied from the question", "从问题复制的字形"));
  }
  if (mode === "inquiry") {
    proof(detail, assets["history.png"], t("Drawing stream", "字形流"));
    proof(detail, assets["original.png"], t("Full original page", "完整原页"));
  }
  if (base === "history" || isField) {
    proof(detail, written, t("Output glyph stream", "输出字形流"));
    proof(detail, assets["original.png"], t("Full original page", "完整原页"));
  }
  if (mode === "study") {
    proof(detail, assets["page-marked.png"], t("Evidence on the original", "证据在原文中的位置"));
    const view = r.reading;
    if (view.capture) {
      proof(detail,assets["query-capture.png"],t("Question as supplied","提问原图"));
      proof(detail,assets["question.png"],t("Question read by the model","提问图像的识别结果"));
      links(detail,assets,{"query-capture.eqg":t("Original question marks","提问的原始字形"),
           "question.eqg":t("Question reading","识别后的提问字形")});
    }
    if (r.reading.evidence) proof(detail, assets["source.png"], t("Original cut", "原文字形"));
    const altered=r.reading.changed.length;
    const useLayer=(key,title)=>{
      if(!assets[key])return;
      const use=el("button",title,"link");
      use.dataset.register=key.split(".")[0];
      use.type="button";
      use.onclick=()=>{
        if(state.busy)return;
        $("action").value="study";
        noQuestion();
        $("format").value="text";
        $("words").value="";
        pick(new File([assets[key].file],key,{type:"application/octet-stream"}),true);
        note(t("A new reading starts with this strip. The original stays in the previous answer.","已采用这条字形流重新阅读。原图仍保留在上一条回复中。"));
      };
      detail.append(use);
    };
    if(altered){
      detail.append(el("p",t("The model changed the appearance of "+altered+" out of "+r.page.marks+" marks. Compare both strips before reusing them.",
      "全页共 "+r.page.marks+" 个字形，其中 "+altered+" 个与模型的辨认结果外形不同。请对照原图后再使用。"),"caption"));
      proof(detail,assets["view.png"],t("Page through the reader","模型辨认的整页字形"));
    }
    links(detail,assets,{"page.eqg":t("Save original glyphs","保存原始字形"),
      ...(altered?{"view.eqg":t("Save reading","保存辨认字形"),"view.png":t("Save reading image","保存辨认图片")}:{})});
    useLayer("page.eqg",t("Read the original marks again","用原始字形重新提问"));
    if(altered)useLayer("view.eqg",t("Use the proposed reading","用辨认字形重新提问"));
  }
  if (r.page) proof(detail, assets["page.png"], t("Selected source", "已选资料"));
  if (r.transport) {
    const ok = Object.values(r.transport).every((s) => s.available);
    detail.append(
      el(
        "p",
        ok
          ? t(
              "EQP keeps the page layout and every mark. Open the file as a page or question. EQG keeps a strip.",
              "EQP 保留布局与全部笔画，可作为资料或问题重新打开。EQG 只保留一列字形。",
            )
          : t(
              "One positioned file exceeds 32 MiB. Use the PNG to reopen that picture.",
              "有一份带位置的文件超过 32 MiB。请用 PNG 重新打开该图片。",
            ),
        "caption",
      ),
    );
  }
  if (r.written?.[mode]) {
    proof(
      detail,
      assets[mode + "-view.png"],
      t("The page as seen by the writer", "模型看到的页面"),
    );
    proof(detail, assets["selection.png"], t("Native reader selection", "自研模型选取区域"));
  }
  if (mode === "extract") proof(detail, assets["selection.png"], t("Selected area", "提取区域"));
  const more = Object.fromEntries(
    Object.keys(assets)
      .filter((k) => !k.startsWith(base + "."))
      .map((k) => [k, k]),
  );
  const info = URL.createObjectURL(
    new Blob([JSON.stringify(r, null, 2)], { type: "application/json" }),
  );
  state.urls.push(info);
  assets["reading.json"] = { ref: info };
  links(detail, assets, { ...more, "reading.json": t("Reading record", "阅读记录") });
  section.append(detail);
  attachNotebook(section,r,assets,{base,answer,stop,ok,label,mode,title,seconds:parsed.seconds});
  show("hello", false);
  $("thread").append(section);
  state.cards = (state.cards || 0) + 1;
  $("scroll").scrollTop = Math.max(
    0,
    $("scroll").scrollHeight - $("scroll").clientHeight - section.offsetHeight + 150,
  );
  requestAnimationFrame(() => section.scrollIntoView({ block: "start" }));
}
async function send(endpoint, payload, pdf = null) {
  const raw = JSON.stringify(payload);
  let body = raw;
  if (pdf) {
    const message = new TextEncoder().encode(raw);
    const count = new DataView(new ArrayBuffer(4));
    count.setUint32(0, message.byteLength);
    body = new Blob([count, message, pdf]);
  }
  const reply = await fetch(endpoint, {
    method: "POST",
    body,
    headers: { "Content-Type": pdf ? "application/octet-stream" : "application/json" },
    cache: "no-store",
  });
  const values = await reply.json();
  if (values.error || !reply.ok) throw Error(values.error || "response");
  return values;
}
function warn(error) {
  const msgs = {
    expired: t(
      "The conversation expired or another tab took over. Send again to start fresh.",
      "对话已过期或被其他页面切换。可重新发送以开始新对话。",
    ),
    full: t(
      "This conversation is full. Send again to start fresh.",
      "本次对话已满。可重新发送以开始新对话。",
    ),
    busy: t(
      "Another request is running. Wait for it to finish.",
      "另一个请求正在处理，请稍后再试。",
    ),
    size: t("The source is too large. Try one page.", "文件过大。请尝试单页。"),
    reader: t(
      "Reading failed. Try a smaller image or start a new conversation.",
      "阅读失败。请尝试较小的图片或开始新对话。",
    ),
    input: t(
      "Check the file, question, token IDs or page number. Try a shorter input.",
      "请检查文件、问题、词元编号或页码，也可以尝试缩短输入。",
    ),
    source: t("Open a document before asking for an exact selection.", "提取原文需要先选择资料。"),
    photo: t("Ask with a picture, EQG or EQP file.", "请用图片、EQG 或 EQP 提问。"),
    verify: t(
      "The reader could not verify an output. No answer was shown.",
      "输出校验未通过，未显示答案。",
    ),
  };
  if (!["busy", "photo", "source"].includes(error.message)) {
    state.ticket = null;
    update();
  }
  note(
    msgs[error.message] ||
      t(
        "No response. Check that the local reader is still running.",
        "未收到回复。请确认本地模型仍在运行。",
      ),
    true,
  );
}
async function submit(event) {
  event.preventDefault();
  if (state.busy || !state.cap) return;
  busy(true);
  note(t("Reading…", "阅读中…"));
  const box = $("words");
  try {
    if (state.pending) {
      await state.pending;
      state.pending = null;
    }
    const mode = $("action").value;
    if(mode==="receipt") {
      if(!state.page) throw Error("source");
      const page = await fileBody(state.page);
      if(!["photo","eqp"].includes(page.kind)||state.page.name.toLowerCase().endsWith(".pdf")) throw Error("input");
      const reply = await send("/read",{room:"receipt",page});
      if(reply.record?.format!=="EquiSymbol/Amounts/1") throw Error("verify");
      addResult(reply,state.page.name);
      note(t("Check each reading against its line.", "请逐项对照原图核实。"));
      return;
    }
    const kind = $("format").value;
    let value = box.value;
    let label = value.trim(),
      q;
    if (kind === "file") {
      if (!state.question) throw Error("photo");
      q = await fileBody(state.question);
      label = state.question.name;
    } else {
      if (!label) throw Error("input");
      if (kind === "ids") {
        if (!/^\d+(?:[\s,]+\d+)*$/.test(label)) throw Error("input");
        value = label.split(/[\s,]+/).map(Number);
        if (!value.every((n) => Number.isSafeInteger(n) && n < 2147483648)) throw Error("input");
      }
      q = { kind, value };
    }
    const scope = {},
      obj = { question: q },
      v = ["compose", "highlight", "navigate", "quote", "screen", "passage", "study"].includes(mode) ? "" : $("volume").value;
    let pdf = null;
    if (state.ticket) {
      obj.room = "follow";
      obj.continuation = state.ticket;
    } else {
      obj.room = "new";
      obj.mode = mode;
      if (["plates", "inquiry"].includes(mode) && $("edition").value) obj.scope = { edition: $("edition").value };
      if (["entry", "date"].includes(mode)) {
        obj.scope = { edition: $("dictionary").value };
        if (!$("matching").hidden && $("suggest").checked) obj.scope.suggest = true;
      }
      if (!["short","illustrate", "plates", "inquiry", "entry", "date"].includes(mode)) {
        if (!v && !state.page && ["wide", "guided", "screenshot", "compose", "highlight", "navigate", "quote", "screen", "passage", "study", "extract"].includes(mode))
          throw Error("source");
        if (v !== "") scope.book = v === "*" ? null : state.cap.books[Number(v)].name;
        if (!$("spreadRow").hidden && $("spread").value === "manual") {
          const ids = ["number", "second"];
          if (!ids.every((k) => $(k).value && $(k).checkValidity())) throw Error("input");
          scope.spread = ids.map((k) => Number($(k).value));
          if (scope.spread[0] === scope.spread[1]) throw Error("input");
        } else if (!$("spreadRow").hidden && $("spread").value !== "single") {
          if ($("spread").value === "compare") scope.compare = true;
          else scope.spread = $("spread").value;
        } else if (!$("pageRow").hidden && $("number").value) {
          if (!$("number").checkValidity()) throw Error("input");
          scope.page = Number($("number").value);
        }
        if(mode==="study" && $("lineCamera")?.getAttribute("aria-pressed")==="true") scope.camera="lines";
        obj.scope = scope;
        if (state.page) {
          if (["compose","highlight","navigate","quote","screen","passage","study"].includes(mode) && state.page.name.toLowerCase().endsWith(".pdf")) throw Error("input");
          if (state.reference && !["compose","highlight","navigate","quote","screen","passage","study"].includes(mode)) scope.reference = state.reference;
          else if (state.page.name.toLowerCase().endsWith(".pdf")) pdf = state.page;
          else obj.page = await fileBody(state.page);
        }
        if (!state.page && !v && state.question?.name.toLowerCase().endsWith(".pdf"))
          throw Error("input");
      }
    }
    const parsed = await send(pdf ? "/book" : "/read", obj, pdf);
    state.ticket = parsed.continuation || null;
    state.deadline = Date.now() + 1000 * parsed.ttl;
    addResult(parsed, label);
    if (parsed.record.status === "suggestions_only") {
      note(t("Your question is still here.", "已保留问题。"));
      update();
      return;
    }
    noQuestion();
    box.value = "";
    update();
    if (state.ticket) followText();
    else note(t("Your next question starts fresh.", "下一次提问将独立进行。"));
  } catch (err) {
    warn(err);
  } finally {
    busy(false);
    if (!$("words").hidden && window.innerWidth > 680) $("words").focus({ preventScroll: true });
  }
}
$("write").onsubmit = submit;
$("words").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    $("write").requestSubmit();
  }
};
$("locale").onclick = () => {
  cn = !cn;
  describe();
  followText();
};
$("reset").onclick = removeAll;
$("fresh").onclick = () => {
  start(true);
  $("words").focus();
};
$("attach").onclick = () => $("page").click();
function countPassage() {
  const text = $("passage").value;
  const n = Array.from(text).length;
  const ok = n <= 8192 && !!text.trim() && !text.includes("\0");
  $("textLimit").textContent = n + t(" / 8,192 characters · shorter passages work best", " / 8,192 字 · 建议使用短文");
  $("textLimit").classList.toggle("warning", !ok && n > 0);
  $("applyPassage").disabled = !ok;
}
$("paste").onclick = async () => {
  if (state.busy) return;
  const original = state.page;
  try {
    $("passage").value = original && isText(original) ? await textOf(original) : "";
  } catch (e) { warn(e); return; }
  if (state.busy || state.page !== original) return;
  countPassage();
  $("editor").showModal();
  $("passage").focus();
};
$("passage").oninput = countPassage;
$("editor").onclose = () => {
  if (!$("editor").open) $("passage").value = "";
};
$("cancelPassage").onclick = () => $("editor").close();
$("passageForm").onsubmit = (event) => {
  event.preventDefault();
  countPassage();
  if ($("applyPassage").disabled || state.busy) return;
  const file = new File([$("passage").value], "passage.txt", {type:"text/plain;charset=utf-8"});
  $("editor").close();
  pick(file, true);
};
$("page").onchange = (e) => {
  pick(e.target.files[0], true);
  e.target.value = "";
};
$("volume").onchange = () => {
  noPage();
  start();
};
$("bookpick").onclick = () => {
  $("volume").value = "*";
  noPage();
  if ($("picker").hidden) $("action").value = state.cap.about.writer ? "discuss" : "extract";
  start();
  $("words").focus();
};
$("spread").onchange = () => start();
$("second").oninput = () => start();
$("number").oninput = () => start();
$("remove").onclick = () => {
  noPage();
  start();
};
$("action").onchange = $("dictionary").onchange = () => {
  $("suggest").checked = false;
  start();
};
$("edition").onchange = $("suggest").onchange = () => start();
$("format").onchange = () => {
  if ($("format").value !== "file") {
    state.question = null;
    $("qfile").value = "";
    update();
    $("words").focus();
  } else {
    update();
    $("qfile").click();
  }
};
$("choose").onclick = $("photo").onclick = () => $($("action").value==="receipt"?"page":"qfile").click();
$("qfile").onchange = (e) => {
  pick(e.target.files[0], false);
  e.target.value = "";
};
$("unpick").onclick = () => {
  noQuestion();
  update();
  $("words").focus();
};
$("close").onclick = () => $("viewer").close();
drag($("attach"), true);
drag($("compose"), false);
window.addEventListener("paste", (e) => {
  const f = e.clipboardData?.files[0];
  if (f && !state.busy && !$("editor").open) {
    e.preventDefault();
    const asPage =
      !state.page &&
      !state.ticket &&
      !$("volume").value &&
      !$("picker").hidden &&
      $("format").value !== "file";
    pick(f, asPage);
  }
});
setInterval(() => {
  if (state.ticket && !state.busy) followText();
}, 1000);
async function init() {
  busy(true);
  note(t("Opening model…", "正在打开模型…"));
  try {
    const c = await fetch("/room", { cache: "no-store" });
    if (!c.ok) throw Error("response");
    state.cap = await c.json();
    describe();
    note();
    busy(false);
    if (window.innerWidth > 680) $("words").focus();
  } catch (error) {
    warn(error);
  }
}
init();
