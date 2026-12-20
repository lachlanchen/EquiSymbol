"use strict";
const $ = (id) => document.getElementById(id);
const options = new URLSearchParams(location.search);
let zh = (options.get("lang") || navigator.language).startsWith("zh");
const tr = (s) => s.split("|")[zh ? 1 : 0];
const names = [...document.querySelectorAll("[data-try]")];
const show = (id, v) => {
  $(id).hidden = !v;
};
let choice = "train",
  variant = 0,
  issue = 0,
  reply,
  working = false,
  spell = options.get("ink") !== "1",
  status = "",
  error = "";
let inputs = { page: null, q: null };
const fields = { q: "question", page: "pageText" };
function lang() {
  document.documentElement.lang = zh ? "zh" : "en";
  document
    .querySelectorAll("[data-t]")
    .forEach((el) => (el.textContent = tr(el.dataset.t)));
  document
    .querySelectorAll("[data-p]")
    .forEach((el) => (el.placeholder = tr(el.dataset.p)));
  $("lang").textContent = zh ? "EN" : "中文";
  $("label").parentElement.classList.toggle("error", !!error);
  $("label").textContent = error || tr(status || "|");
  $("meta").textContent = reply
    ? Math.round(reply.seconds * 1000) + " ms · " + tr("Local CPU|本机 CPU")
    : "";
  $("count").textContent = reply ? reply.marks + tr(" marks| 个字形") : "";
  if (!reply?.streams?.answer) return;
  $("where").textContent =
    tr("Marks|第 ") +
    (zh ? "" : " ") +
    (reply.start + 1) +
    "–" +
    reply.end +
    tr(" of | 个字形，共 ") +
    reply.marks +
    tr("| 个");
  $("letters").textContent = spell
    ? (reply.streams.answer.text ?? tr("Image only|仅有图形"))
    : "—";
  $("show").textContent = spell
    ? tr("Hide text|隐藏转写")
    : tr("Show text|显示转写");
}
function controls(value) {
  working = value;
  for (const el of document.querySelectorAll("button,textarea,input")) {
    if (el.id !== "lang") el.disabled = working;
  }
  $("flip").hidden = !inputs.page?.example;
  $("other").hidden = !inputs.q?.example;
  for (const el of names)
    el.setAttribute(
      "aria-pressed",
      String(
        !!(
          choice === el.dataset.try &&
          inputs.page?.example &&
          inputs.q?.example
        ),
      ),
    );
}
function clean() {
  error = "";
  reply = null;
  status = "Ready to read|就绪";
  ["result", "more"].forEach((k) => show(k, false));
  if (inputs.page?.im) drawPage();
  lang();
}
async function action(job) {
  if (working) return;
  controls(true);
  clean();
  try {
    await job();
  } catch (e) {
    clean();
    error = e.message || String(e);
    lang();
  } finally {
    controls(false);
  }
}
function image(url) {
  const im = new Image();
  im.src = url;
  return im.decode().then(() => im);
}
function drawPage() {
  const im = inputs.page.im;
  const el = $("page");
  const ratio = Math.min(1, 2100 / Math.max(im.width, im.height));
  el.width = Math.round(im.width * ratio);
  el.height = Math.round(im.height * ratio);
  const ctx = el.getContext("2d");
  ctx.scale(el.width / im.width, el.height / im.height);
  ctx.drawImage(im, 0, 0);
  if (!reply?.locations) return;
  ctx.fillStyle = "rgba(250,174,49,.42)";
  ctx.strokeStyle = "#b44c0c";
  ctx.lineWidth = 2 / ratio;
  for (const [left, top, right, bottom] of reply.locations) {
    ctx.fillRect(left, top - 2, right - left, bottom - top + 4);
    ctx.beginPath();
    ctx.moveTo(left, bottom + 3);
    ctx.lineTo(right, bottom + 3);
    ctx.stroke();
  }
}
async function strip(id, stream) {
  const ids = stream.order;
  if (!ids.length) throw Error(tr("No picture was returned.|未返回图形。"));
  const tiles = new Map(
    await Promise.all(
      [...new Set(ids)].map(async (k) => [
        k,
        await image("data:image/png;base64," + reply.shapes[k].png),
      ]),
    ),
  );
  const list = ids.map((k) => tiles.get(k)),
    widths = list.map((im) =>
      Math.max(1, Math.round((52 * im.width) / im.height)),
    );
  const total = widths.reduce((a, b) => a + b, 0);
  const el = $(id);
  el.height = 52;
  el.width = Math.min(total, 16384);
  const ctx = el.getContext("2d");
  ctx.scale(el.width / total, 1);
  let x = 0;
  for (let i = 0; i < list.length; i++) {
    ctx.drawImage(list[i], x, 0, widths[i], 52);
    x += widths[i];
  }
}
function read64(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result.split(",")[1]);
    r.onerror = () => reject(r.error);
    r.readAsDataURL(file);
  });
}
async function openFile(which, file, example = false) {
  if (!file || !file.size || file.size > 24 * 1024 * 1024)
    throw Error(
      tr(
        "Open a nonempty file under 24 MB.|文件不能为空，请使用小于 24 MB 的文件。",
      ),
    );
  const data = await read64(file);
  const sheet = file.name?.toLowerCase().endsWith(".eqg");
  if (!sheet && !["image/jpeg", "image/png", "image/webp"].includes(file.type))
    throw Error(
      tr(
        "Use a PNG, JPEG, WebP or .eqg file.|请选择 PNG、JPEG、WebP 或 .eqg 文件。",
      ),
    );
  const url = sheet ? null : "data:" + file.type + ";base64," + data;
  const im = sheet ? null : await image(url);
  inputs[which] = {
    example,
    im,
    value: sheet ? { packet: data } : { image: data },
  };
  show(fields[which], false);
  show(which + "File", sheet);
  show(which, !sheet);
  if (sheet) $(which + "File").textContent = file.name;
  else if (which === "page") drawPage();
  else $("q").src = url;
}
function typing(k) {
  inputs[k] = { typed: true };
  show(k, false);
  show(k + "File", false);
  show(fields[k], true);
  $(fields[k]).value = "";
  requestAnimationFrame(() => $(fields[k]).focus());
}
function send(k) {
  if (!inputs[k])
    throw Error(tr("Add a page and a question first.|请提供页面和问题。"));
  if (inputs[k].value) return inputs[k].value;
  const text = $(fields[k]).value;
  if (!text.trim())
    throw Error(tr("Complete the text boxes before reading.|请先填写文字。"));
  return { text };
}
async function run() {
  const message = JSON.stringify({
    op: "see",
    source: send("page"),
    question: send("q"),
  });
  if (message.length > 34 * 1024 * 1024)
    throw Error(tr("Reduce the size of these files.|请压缩文件。"));
  status = "Reading both inputs…|正在阅读…";
  lang();
  const answer = await fetch("/page", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: message,
  });
  const data = await answer.json();
  if (!answer.ok) throw Error(data.error || answer.statusText);
  reply = data;
  if (reply.status !== "ok" || !reply.streams?.answer) {
    status =
      "No answer recovered. Check the page orientation.|未能提取答案，请检查页面方向。";
    lang();
    return;
  }
  await Promise.all(
    ["answer", "evidence", "queryInk"].map((k) =>
      strip(k, reply.streams[k === "queryInk" ? "question" : k]),
    ),
  );
  if (inputs.page.im) drawPage();
  status = "The reader selected a passage.|模型已选出片段。";
  lang();
  show("result", true);
  show("more", true);
}
async function sample(which) {
  const url =
    "/see/" +
    choice +
    (which === "q"
      ? "-question-" + issue + ".jpg"
      : "-page-" + variant + ".png");
  const response = await fetch(url);
  if (!response.ok) throw Error(tr("Missing example file.|未找到样例。"));
  await openFile(which, await response.blob(), true);
}
function start(id, v = 0, q = 0) {
  action(async () => {
    choice = id;
    variant = v;
    issue = q;
    await Promise.all([sample("page"), sample("q")]);
    await run();
  });
}
function download(k) {
  const a = document.createElement("a");
  a.href = "data:application/octet-stream;base64," + reply.streams[k].packet;
  a.download = k + ".eqg";
  a.click();
}
for (const el of names) el.onclick = () => start(el.dataset.try);
$("lang").onclick = () => {
  zh = !zh;
  lang();
};
$("show").onclick = () => {
  spell = !spell;
  lang();
};
$("save").onclick = () => download("answer");
$("saveOriginal").onclick = () => download("evidence");
$("reuse").onclick = () => {
  const s = reply.streams.answer;
  action(async () => {
    const b = Uint8Array.from(atob(s.packet), (c) => c.charCodeAt(0));
    await openFile("page", new File([b], "answer.eqg"));
    typing("q");
  });
};
$("flip").onclick = () =>
  action(async () => {
    variant ^= 1;
    await sample("page");
    await run();
  });
$("other").onclick = () =>
  action(async () => {
    issue ^= 1;
    await sample("q");
    await run();
  });
$("ask").onclick = () => action(run);
for (const k of ["page", "q"]) {
  const pick = $(k === "q" ? "openQ" : "openPage"),
    box = $(k + "Box");
  $(k + "Pick").onclick = () => pick.click();
  pick.onchange = () => {
    const file = pick.files[0];
    pick.value = "";
    if (file) action(() => openFile(k, file));
  };
  $(k === "q" ? "typeQ" : "typePage").onclick = () => action(() => typing(k));
  box.ondragover = (e) => {
    e.preventDefault();
    if (!working) box.classList.add("active");
  };
  box.ondragleave = () => box.classList.remove("active");
  box.ondrop = (e) => {
    e.preventDefault();
    box.classList.remove("active");
    const file = e.dataTransfer.files[0];
    if (file) action(() => openFile(k, file));
  };
  $(fields[k]).oninput = clean;
}
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());
window.addEventListener("paste", (e) => {
  const file = e.clipboardData?.files[0];
  if (!file) return;
  e.preventDefault();
  const k =
    $("qBox").contains(e.target) || $("qPick") === e.target ? "q" : "page";
  action(() => openFile(k, file));
});
$("question").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    action(run);
  }
};
lang();
const key = options.get("sample");
start(
  names.some((el) => el.dataset.try === key) ? key : "train",
  Number(options.get("swap") === "1"),
  Number(options.get("next") === "1"),
);
