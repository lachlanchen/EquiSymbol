"use strict";
const $ = (id) => document.getElementById(id);
const put = (id, value) => {
  $(id).textContent = value;
};
const show = (id, visible) => {
  $(id).hidden = !visible;
};
let english = localStorage.getItem("eq-language") === "en";
const t = (a, b) => (english ? b : a);
const words = [...document.querySelectorAll("[data-en]")].map((e) => [e, e.textContent]);
let model = null,
  busy = false,
  raster = null,
  page = null,
  cue = null,
  response = null;
const downloads = [];
function save(id, blob) {
  const url = URL.createObjectURL(blob);
  downloads.push(url);
  $(id).href = url;
}
function error(e) {
  put("error", e?.message || "");
  show("error", !!e);
}
function localize() {
  document.documentElement.lang = english ? "en" : "zh-Hans";
  document.title = "EquiSymbol · " + t("词典原页", "Dictionary");
  put("lang", t("English", "中文"));
  for (const [e, zh] of words) e.textContent = english ? e.dataset.en : zh;
  $("word").placeholder = cue
    ? t("改为输入英文词头", "Type instead")
    : t("输入 3 至 18 个英文字母", "Type 3 to 18 letters");
  const ext = model?.desk.extensions.dictionary;
  put(
    "device",
    ext
      ? t("本地模型", "Local reader") +
          " · " +
          ext.parameters.toLocaleString("en-US") +
          " " +
          t("参数", "parameters")
      : "",
  );
  put("picked", cue ? cue.name : "");
  show("clear", !!cue);
  put("go", busy ? t("查找中…", "Reading…") : t("查找", "Find"));
  const r = response?.record;
  put(
    "message",
    busy
      ? t("正在定位与核对词条…", "Locating and matching entries…")
      : !r
        ? t(
            "输入词头或上传词头图片。这里会显示模型从书页中选出的原文。",
            "Type a heading or choose a word image. The selected passage appears here.",
          )
        : r.status === "no_rows"
          ? t("没有定位到可用的词条。", "No usable row was found.")
          : !response.image
            ? t(
                "匹配分数未达到阈值，未返回释义。",
                "The reader declined. The closest match was below the cutoff.",
              )
            : t("已从原页截取词头和释义。", "The heading and explanation come directly from the page."),
  );
  put(
    "extent",
    r?.box ? r.glyph_boxes.length + " " + t("个图块 · 坐标 ", "tiles · box ") + r.box.join(" · ") : "",
  );
  put("seconds", r ? response.seconds.toFixed(3) + " s" : "");
  put(
    "quality",
    r
      ? r.proposals +
          " " +
          t("个候选", "candidates") +
          (r.similarity == null
            ? ""
            : "  ·  " +
              t("相似度 ", "similarity ") +
              r.similarity.toFixed(3) +
              "  ·  " +
              t("阈值 ", "cutoff ") +
              r.threshold.toFixed(3))
      : "",
  );
  $("go").disabled = busy || !model || !page || !(cue || $("word").value.trim());
  for (const id of ["use", "open", "word", "clear", "blank", "pageFile", "wordFile"])
    $(id).disabled = busy;
}
function paint() {
  if (!raster) return;
  const c = $("scan");
  const g = c.getContext("2d");
  if (c.width !== raster.width || c.height !== raster.height) {
    c.width = raster.width;
    c.height = raster.height;
  }
  g.drawImage(raster, 0, 0);
  const r = response?.record;
  if (!r?.box || !$("highlight").checked) return;
  g.lineWidth = Math.max(3, c.width / 380);
  for (const [box, color] of [
    [r.heading, "#b8401d"],
    [r.box, "#13745a"],
  ]) {
    const [x, y, a, b] = box;
    g.fillStyle = color + "1f";
    g.strokeStyle = color;
    g.fillRect(x, y, a - x, b - y);
    g.strokeRect(x, y, a - x, b - y);
  }
}
function reset() {
  response = null;
  show("result", false);
  show("marks", false);
  while (downloads.length) URL.revokeObjectURL(downloads.pop());
  for (const id of ["heading", "strip"]) $(id).removeAttribute("src");
  paint();
  localize();
}
function encode(file) {
  return new Promise((done, reject) => {
    if (file.size > 14 * 1024 * 1024) return reject(Error(t("请选较小的文件。", "Use a smaller file.")));
    const io = new FileReader();
    io.onload = () => done(io.result.split(",")[1]);
    io.onerror = () => reject(io.error);
    io.readAsDataURL(file);
  });
}
function blob(base64, type) {
  const bytes = Uint8Array.from(atob(base64), (s) => s.charCodeAt(0));
  return new Blob([bytes], { type });
}
async function loadPage(file) {
  if (!file || busy) return;
  busy = true;
  error(null);
  if (raster) raster.close();
  raster = page = null;
  show("blank", true);
  show("viewer", false);
  put("pageInfo", "");
  reset();
  try {
    const bytes = await encode(file);
    raster = await createImageBitmap(file, { imageOrientation: "from-image" });
    if (raster.width * raster.height > 16000000 || Math.min(raster.width, raster.height) < 192)
      throw Error(
        t(
          "请使用边长至少 192 像素、总计不超过 1600 万像素的书页。",
          "Use a page at least 192 pixels on each edge, up to 16 megapixels.",
        ),
      );
    page = bytes;
    paint();
    put("pageInfo", raster.width + " × " + raster.height);
    show("blank", false);
    show("viewer", true);
  } catch (e) {
    if (raster) raster.close();
    raster = null;
    error(e);
  } finally {
    busy = false;
    localize();
  }
}
$("lang").onclick = () => {
  english = !english;
  localStorage.setItem("eq-language", english ? "en" : "zh");
  localize();
};
$("open").onclick = $("blank").onclick = () => $("pageFile").click();
$("pageFile").onchange = (e) => {
  loadPage(e.target.files[0]);
  e.target.value = "";
};
const drop = $("viewer").parentNode;
drop.ondragover = (e) => e.preventDefault();
drop.ondrop = (e) => {
  e.preventDefault();
  loadPage(e.dataTransfer.files[0]);
};
$("use").onclick = () => $("wordFile").click();
function selectCue(file) {
  if (!file || busy) return;
  cue = file;
  $("word").value = "";
  error(null);
  reset();
}
$("wordFile").onchange = (e) => {
  selectCue(e.target.files[0]);
  e.target.value = "";
};
$("form").ondragover = (e) => e.preventDefault();
$("form").ondrop = (e) => {
  e.preventDefault();
  selectCue(e.dataTransfer.files[0]);
};
document.addEventListener("paste", (e) => {
  const file = e.clipboardData?.files[0];
  if (!file || !file.type.startsWith("image/") || busy) return;
  e.preventDefault();
  if (page && e.target === $("word")) selectCue(file);
  else loadPage(file);
});
$("clear").onclick = () => {
  cue = null;
  reset();
  $("word").focus();
};
$("word").oninput = () => {
  cue = null;
  reset();
};
$("highlight").onchange = paint;
$("form").onsubmit = async (event) => {
  event.preventDefault();
  if ($("go").disabled) return;
  error(null);
  busy = true;
  reset();
  try {
    const query = cue
      ? { [/\.eqg$/i.test(cue.name) ? "eqg" : "image"]: await encode(cue) }
      : { text: $("word").value.trim() };
    if (query.text && !/^[a-zA-Z]{3,18}$/.test(query.text))
      throw Error(t("请输入 3 至 18 个英文字母。", "Type 3 to 18 English letters."));
    const body = JSON.stringify({ bundle: model.bundle, op: "dictionary", query, page });
    const res = await fetch("/api/glyph", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    });
    const item = await res.json();
    if (!res.ok || item.error || item.event !== "entry") throw Error(item.error || res.statusText);
    if (item.record.size[0] !== raster.width || item.record.size[1] !== raster.height)
      throw Error(
        t("图像方向不一致，请先导出正向图片。", "Export an upright image. The orientations disagree."),
      );
    response = item;
    if (item.image) {
      $("heading").src = "data:image/png;base64," + item.heading;
      $("strip").src = "data:image/png;base64," + item.image;
      save("download", blob(item.image, "image/png"));
      $("inspect").href = $("download").href;
      save("eqg", blob(item.eqg, "application/octet-stream"));
      save(
        "receipt",
        new Blob(
          [
            JSON.stringify(
              { bundle: model.bundle, reader: model.desk.extensions.dictionary, record: item.record },
              null,
              2,
            ),
          ],
          { type: "application/json" },
        ),
      );
      $("highlight").checked = true;
      paint();
      show("result", true);
      show("marks", true);
      if (matchMedia("(max-width:830px)").matches) $("result").scrollIntoView({ block: "nearest" });
    }
  } catch (e) {
    error(e);
  } finally {
    busy = false;
    localize();
  }
};
async function start() {
  localize();
  try {
    const r = await fetch("/api/model");
    const info = await r.json();
    if (!r.ok || !info.desk?.extensions?.dictionary)
      throw Error(t("本机未加载词典定位模型。", "The local dictionary model is unavailable."));
    model = info;
    localize();
  } catch (e) {
    error(e);
  }
}
start();
