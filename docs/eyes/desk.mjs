import { rgba } from "./retina.mjs";

const id = (name) => document.getElementById(name);
const params = new URLSearchParams(location.search);
let zh = params.has("lang")
  ? params.get("lang") === "zh"
  : navigator.language.toLowerCase().startsWith("zh");
const say = (en, cn) => (zh ? cn : en);
const labels = {
  viewer: ["Glyph editor", "字形编辑器"],
  study: ["Results", "实验记录"],
  language: ["中文", "English"],
  eyebrow: ["Character atlas", "汉字图录"],
  heading: ["One character, different hands.", "一个字，几种写法。"],
  lead: [
    "Ask for historical forms in any order. A small visual model reads your question on this device and returns the original drawings.",
    "写下你想看的汉字和字形。视觉模型在本机阅读问题，按你指定的顺序取出图录中的原图。",
  ],
  question: ["Your question", "你的问题"],
  remove: ["Remove", "移除"],
  attach: ["Photo or EQG", "问题图片或 EQG"],
  submit: ["Read", "读图"],
  tip: [
    "Ask about one Chinese character. Choose oracle bone, bronze or seal script. Some forms are missing. For photos, use a clear printed question.",
    "一次只问一个汉字，可选甲骨文、金文和篆文。每个字收录的字形不同。也可以拍下排印的问题。",
  ],
  try: ["Try a question", "换个问题"],
  how: ["What the model saw", "模型看到的字形"],
  downloadQuestion: ["Save question image", "保存问题图"],
  receipt: ["Original forms", "图录原形"],
  savePng: ["Save PNG ↓", "保存图片 ↓"],
  saveStream: ["Save EQG ↓", "保存 EQG ↓"],
  caution: [
    "Check the source under each drawing. The reader can misread a character or its requested order. A script label alone cannot date a drawing.",
    "请对照图下的原始出处。模型可能认错字、看错次序。图录标签不足以确定字形的年代。",
  ],
  inside: ["How the model read this", "查看识别过程"],
  ribbon: ["Lines joined in reading order", "按阅读顺序拼成的长行"],
  look: ["Where the reader looked", "模型的视线落点"],
  method: [
    "The printer turns your question into pixels. A visual network points at a character while reading the requested script names. Its reading of the character opens a page. The model matches the pictured captions on that page and returns the original marks. An EQG file preserves those marks for the glyph editor and the local language model.",
    "输入的文字先印成图片。视觉网络一边定位要查的汉字，一边辨认所需字形的名称和次序。模型用识别出的汉字打开图录，逐一核对图中的标签后交回原图。保存的 EQG 可在字形编辑器或本地语言模型中继续使用。",
  ],
  about: ["Source code ↗", "源代码 ↗"],
  licenses: ["Font credits ↗", "字体许可 ↗"],
  privacy: [
    "Runs locally after a 14 MB download. Your questions and pictures stay on this device.",
    "首次下载约 14 MB，之后在本机运行。问题和图片只在你的设备上处理。",
  ],
};
const presets = [
  [
    "Show the oracle bone and bronze forms of 馬 in that order.",
    "请依次展示“馬”的甲骨文和金文原图。",
  ],
  [
    "For 山, show me the seal script first and then the bronze form.",
    "请先给我山的篆文，再给我它的金文。",
  ],
  [
    "I want two pictures of 水. First bronze, then oracle bone.",
    "请把水的金文和甲骨文依次列出来。",
  ],
  [
    "Could you show 日 in oracle bone and seal script?",
    "能展示一下日的甲骨文和篆文吗？",
  ],
];
let file = null,
  seq = 0,
  display = null,
  ready = null,
  busy = false,
  failure = false;
const input = id("text");
function set(name, value) {
  id(name).textContent = value;
}
function available() {
  id("read").disabled = busy || !ready || (!file && !input.value.trim());
  id("dot").dataset.state = failure
    ? "error"
    : ready && !busy
      ? "ready"
      : "wait";
  set(
    "status",
    failure
      ? say("Unavailable", "启动失败")
      : busy
        ? say("Reading", "正在阅读")
        : ready
          ? say("On device", "本机就绪")
          : say("Loading", "载入中"),
  );
}
function renderLanguage() {
  document.documentElement.lang = zh ? "zh-Hans" : "en";
  document.title = say("Character atlas", "字形图录") + " · EquiSymbol";
  for (const [name, pair] of Object.entries(labels)) set(name, say(...pair));
  input.placeholder = say(
    "Type a question about one character",
    "输入一个关于字形的问题",
  );
  id("file").setAttribute("aria-label", say(...labels.attach));
  available();
  if (display) show(display);
  else if (!failure) empty();
}
function empty() {
  id("marks").replaceChildren();
  for (const k of [
    "subject",
    "time",
    "focus",
    "positions",
    "sequence",
    "caption",
    "confidence",
  ])
    set(k, "");
  id("exports").hidden = true;
  id("image").hidden = true;
  id("strip").hidden = true;
  id("downloadQuestion").hidden = true;
  set(
    "preview",
    say(
      "A picture of the question will appear here.",
      "问题的图像会显示在这里。",
    ),
  );
  set("folio", ready ? "1,628 " + say("entries", "字") : "");
  set(
    "message",
    busy
      ? say("Looking for the requested forms…", "正在查找字形…")
      : ready
        ? say("Ask for a drawing to begin.", "写下或打开一个问题，查看原图。")
        : say("Opening the reader and the atlas…", "正在打开模型和图录…"),
  );
}
function edit() {
  seq++;
  display = null;
  if (!failure) empty();
  available();
}
function paint(canvas, image) {
  canvas.width = image.w;
  canvas.height = image.h;
  const ctx = canvas.getContext("2d");
  ctx.putImageData(
    new ImageData(new Uint8ClampedArray(rgba(image).rgba), image.w, image.h),
    0,
    0,
  );
  return ctx;
}
function figure(mark) {
  const block = document.createElement("figure");
  const well = document.createElement("div"),
    canvas = document.createElement("canvas"),
    label = document.createElement("figcaption");
  well.className = "plate";
  paint(canvas, mark.image);
  canvas.setAttribute("aria-label", mark.label);
  canvas.setAttribute("role", "img");
  const main = document.createElement("b"),
    second = document.createElement("small");
  const [cn] = mark.label.split(" ").slice(-1),
    en = mark.label.slice(0, -cn.length).trim();
  main.textContent = say(en, cn);
  second.textContent = say(cn, en);
  label.append(main, second);
  for (const x of mark.credit) {
    const ref = document.createElement("a");
    ref.href = x.page;
    ref.target = "_blank";
    ref.rel = "noopener noreferrer";
    ref.title = x.creator;
    ref.textContent =
      say("Source", "出处") +
      " · " +
      (x.license === "Public domain"
        ? say("Public domain", "公有领域")
        : "CC0") +
      " ↗";
    label.append(ref);
  }
  well.append(canvas);
  block.append(well, label);
  return block;
}
const pct = (x) => (100 * x).toFixed(1) + "%";
const problems = {
  unavailable: [
    "At least one requested drawing is missing from this entry. Try another script.",
    "图录中缺少你要的某一种字形。可换一种书体再试。",
  ],
  title_absent: [
    "The character the reader found has no entry here.",
    "模型读到的字没有对应图录。",
  ],
  empty: [
    "The reader found no script names. Specify one or two.",
    "模型没有读出书体名称，试着写清楚要哪种字形。",
  ],
  uncertain: [
    "The reader is unsure. Try one character and a shorter question in clear print.",
    "汉字或字形次序还不能确定。试试只问一个字，使用较短的句子和清楚的印刷体。",
  ],
};
function show(d) {
  empty();
  set("preview", "");
  if (d.error) {
    set(
      "message",
      say("Could not read the input. ", "无法读取输入。") + d.error,
    );
    return;
  }
  const canvas = id("image"),
    ctx = paint(canvas, d.image);
  canvas.hidden = false;
  canvas.setAttribute(
    "aria-label",
    say(
      "Visible input and location of the recognized character",
      "输入图和所定位的汉字",
    ),
  );
  if (d.focus) {
    ctx.strokeStyle = "#b2311c";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(d.focus.x - 16, d.focus.y - 19, 32, 38);
  }
  id("downloadQuestion").hidden = false;
  set(
    "focus",
    (d.focus
      ? say("The box shows the reader’s choice.", "方框标出模型定位的字。")
      : say("No character was selected.", "没有可靠的汉字落点。")) +
      (d.fallback
        ? say(
            " Some letters use your system font.",
            " 部分字符用设备字体显示。",
          )
        : ""),
  );
  set("subject", d.title || "");
  set(
    "caption",
    (d.status === "uncertain" ? [] : d.captions)
      .map((v) =>
        zh ? v.split(" ").at(-1) : v.split(" ").slice(0, -1).join(" "),
      )
      .join("  →  "),
  );
  set("time", Math.round(d.ms) + " ms");
  set(
    "folio",
    ready.entries.toLocaleString("en-US") + " " + say("entries", "字"),
  );
  const complete = d.status === "complete";
  id("marks").replaceChildren(...d.marks.map(figure));
  set(
    "message",
    complete ? "" : say(...(problems[d.status] || problems.uncertain)),
  );
  id("exports").hidden = !complete;
  const density = Uint8Array.from(d.input, (p) => 255 - p);
  paint(id("strip"), { pixels: density, w: 2048, h: 32 });
  id("strip").hidden = false;
  set(
    "sequence",
    say("Caption sequence", "书体顺序") +
      " · " +
      (d.captions.join(" → ") || "∅") +
      "  ·  " +
      pct(d.order.mass),
  );
  set(
    "positions",
    d.points
      .map(
        (p, i) =>
          i + 1 + ".  " + (p.location?.title || "—") + "  ·  " + pct(p.mass),
      )
      .join("\n"),
  );
  set(
    "confidence",
    say(
      "The lower bound on joint model mass is ",
      "模型给出的联合概率下界为 ",
    ) +
      pct(d.lower) +
      say(
        ". A drawing requires more than 50% and every caption must be present. This number is an internal score. It can still be wrong.",
        "。须高于 50% 且图录包含所需的全部标签才能交回图片。这是模型内部的估计值，判断仍可能出错。",
      ),
  );
  id("mechanism").dataset.reply = String(d.id);
}
function choose(value) {
  file = value || null;
  input.hidden = !!file;
  id("filename").parentElement.hidden = !file;
  set("filename", file?.name || "");
  if (!file) id("file").value = "";
  edit();
}
function example(k) {
  choose(null);
  input.value = say(...presets[k]);
  edit();
}
function error() {
  failure = true;
  ready = null;
  busy = false;
  available();
  set(
    "message",
    say(
      "Could not load the model. Use a current browser with WebAssembly SIMD, and reload.",
      "载入失败。请使用支持 WebAssembly SIMD 的新版浏览器并刷新。",
    ),
  );
}
function ask() {
  if (!ready || busy || (!file && !input.value.trim())) return;
  busy = true;
  edit();
  worker.postMessage(
    file
      ? {
          id: seq,
          kind: file.name.toLowerCase().endsWith(".eqg") ? "marks" : "photo",
          file,
        }
      : { id: seq, kind: "typed", text: input.value },
  );
}
const presetOf = () => presets.findIndex((pair) => pair.includes(input.value));
example(0);
const firstSequence = seq;
renderLanguage();
let worker;
try {
  worker = new Worker(new URL("./run.mjs", import.meta.url), {
    type: "module",
  });
  worker.onerror = error;
  worker.onmessage = ({ data }) => {
    if (data.failed) {
      error();
      return;
    }
    if (data.ready) {
      ready = data;
      available();
      if (seq === firstSequence) ask();
      else empty();
      return;
    }
    busy = false;
    available();
    if (data.id === seq) {
      display = data;
      show(display);
    } else if (!failure) empty();
  };
} catch {
  error();
}
id("language").onclick = () => {
  const k = presetOf();
  zh = !zh;
  if (k >= 0 && !file && !busy && !display) input.value = say(...presets[k]);
  renderLanguage();
};
input.oninput = edit;
id("form").onsubmit = (e) => {
  e.preventDefault();
  ask();
};
input.onkeydown = (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    ask();
  }
};
id("pick").onclick = () => id("file").click();
id("file").onchange = (e) => choose(e.target.files[0]);
id("remove").onclick = () => {
  choose(null);
  input.focus();
};
for (const button of document.querySelectorAll("[data-example]"))
  button.onclick = () => {
    example(Number(button.dataset.example));
    ask();
  };
function download(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.download = name;
  a.href = url;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
id("saveStream").onclick = () => {
  if (display?.packet)
    download(
      new Blob([display.packet], { type: "application/octet-stream" }),
      "forms.eqg",
    );
};
id("downloadQuestion").onclick = () => {
  if (!display?.image) return;
  const canvas = document.createElement("canvas");
  paint(canvas, display.image);
  canvas.toBlob((b) => download(b, "question.png"));
};
id("savePng").onclick = () => {
  if (!display?.marks?.length) return;
  const dst = document.createElement("canvas");
  dst.width = display.marks.length * 128;
  dst.height = 128;
  const ctx = dst.getContext("2d");
  display.marks.forEach((m, i) =>
    ctx.putImageData(
      new ImageData(new Uint8ClampedArray(rgba(m.image).rgba), 128, 128),
      128 * i,
      0,
    ),
  );
  dst.toBlob((b) => download(b, "forms.png"));
};
