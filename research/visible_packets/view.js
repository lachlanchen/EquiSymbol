const $ = (name) => document.getElementById(name);
const { config, samples } = JSON.parse($("assets").textContent);
const bilingual = new Map(
  Array.from(document.querySelectorAll("[data-zh]"), (x) => [x, x.textContent]),
);
const titles = {
  water: ["水 · First and last forms", "水 · 首尾两种字形"],
  reentered: ["水 · Read the answer again", "水 · 重读模型的答案"],
  parcel: ["Which seal?", "包裹上的印记"],
  location: ["Where was it sent?", "收货地点"],
  origin: ["Where did “library” come from?", "library 的词源"],
  image: ["A page in Chinese", "一页中文"],
  typed: ["Typed question", "直接输入"],
  follow: ["Follow-up", "追问"],
  glyphs: ["Question as glyphs", "字形问题"],
  tokens: ["Question as token IDs", "词元问题"],
  restored: ["Original after switching", "切换回原模型"],
};
for (const a of ["ink", "gain", "plane", "tile"]) {
  let name = a[0].toUpperCase() + a.slice(1);
  titles[a] = [name + " · Question", name + " · 提问"];
  titles[a + "-follow"] = [name + " · Follow-up", name + " · 追问"];
}
let zh = navigator.language.toLowerCase().startsWith("zh");
let cur,
  packet,
  source,
  index = 0,
  room = [],
  mode = "recording",
  square = false,
  busy = false;
let engine;
const msg = (en, cn) => (zh ? cn : en);
const write = (k, s) => {
  $(k).textContent = s;
};
function error(err) {
  $("error").hidden = !err;
  write(
    "error",
    err
      ? msg("Could not open this stream. ", "无法打开字形流。") + err.message
      : "",
  );
}
function run(fn) {
  if (busy) return;
  busy = true;
  error(null);
  Promise.resolve()
    .then(fn)
    .catch(error)
    .finally(() => {
      busy = false;
    });
}
function draw(canvas, c, trim = false) {
  const full = c.rgba;
  let x = 0,
    w = c.w;
  if (trim && c.letter && c.w === 32) {
    let first = 32,
      last = -1;
    for (let i = 0; i < 1024; i++)
      if (full[4 * i] !== 255) {
        first = Math.min(first, i % 32);
        last = Math.max(last, i % 32);
      }
    if (last >= first) {
      x = Math.max(0, first - 1);
      w = Math.min(32, last + 2) - x;
    } else {
      w = 10;
    }
  }
  canvas.width = w;
  canvas.height = c.h;
  const ctx = canvas.getContext("2d");
  ctx.putImageData(
    new ImageData(
      new Uint8ClampedArray(full.buffer, full.byteOffset, full.byteLength),
      c.w,
      c.h,
    ),
    -x,
    0,
  );
}
function tile(cell, letter, name) {
  const b = document.createElement("button"),
    canvas = document.createElement("canvas");
  b.setAttribute("aria-label", name);
  b.className = "mark" + (cell.letter ? "" : " image");
  b.append(canvas);
  draw(canvas, cell, letter);
  const scale = cell.letter ? 0.83 : Math.min(1, 109 / cell.w, 111 / cell.h);
  canvas.style.width = scale * canvas.width + "px";
  canvas.style.height = scale * canvas.height + "px";
  return b;
}
function addLink(elem, url, label) {
  if (!url || !url.startsWith("https://commons.wikimedia.org/wiki/File:"))
    return;
  const l = document.createElement("a");
  l.href = url;
  l.textContent = label + " ↗";
  l.target = "_blank";
  l.rel = "noopener noreferrer";
  elem.append(l);
}
function select(i, focus = false) {
  if (!cur) return;
  index = Math.max(0, Math.min(cur.cells.length - 1, i));
  const v = $("viewer"),
    old = v.querySelector(".selected");
  if (old) {
    old.classList.remove("selected");
    old.tabIndex = -1;
  }
  const b = v.querySelector('[data-pos="' + index + '"]');
  b.classList.add("selected");
  b.tabIndex = 0;
  if (!focus) {
    const a = b.getBoundingClientRect(),
      r = v.getBoundingClientRect();
    if (a.top < r.top || a.bottom > r.bottom)
      v.scrollTop += a.top - r.top - r.height / 3;
  }
  if (focus) {
    b.focus({ preventScroll: true });
    b.scrollIntoView({ block: "nearest", inline: "nearest" });
  }
  const c = cur.cells[index];
  const detail = $("lens");
  draw(detail, c);
  detail.style.width = Math.min(252, (c.w * 183) / c.h) + "px";
  write("position", index + 1 + " / " + cur.cells.length);
  $("slider").value = index + 1;
  $("prev").disabled = index === 0;
  $("next").disabled = index + 1 === cur.cells.length;
  const ref = source?.references.find((r) => r.ordinal === index);
  const code = c.letter
    ? "U+" + c.letter.codePointAt(0).toString(16).toUpperCase().padStart(4, "0")
    : msg("Drawing", "原图");
  const f = $("facts");
  f.replaceChildren();
  const label = document.createElement("b");
  label.textContent = ref ? "[" + ref.address + "] " + ref.field : code;
  f.append(label, " · " + c.w + " × " + c.h + " px");
  if (ref?.source) {
    f.append(" · ");
    addLink(f, ref.source, msg("Original", "来源"));
  }
  const line = document.createElement("div");
  const small = document.createElement("small");
  small.textContent = "SHA-256 · " + c.sha.slice(0, 16) + "…";
  small.title = c.sha;
  line.append(small);
  f.append(line);
}
function recording() {
  if (!cur) return;
  const n = cur.cells.length,
    b = cur.bank.length;
  write(
    "type",
    source
      ? msg("Recorded reply", "模型记录") +
          " · " +
          source.arm +
          " · " +
          source.mode
      : mode === "file"
        ? msg("Opened file", "本地文件")
        : msg("Your stream", "自制字形流"),
  );
  write(
    "source",
    source?.question ||
      (source
        ? msg("A photographed question in Chinese", "中文问题图片")
        : msg("Local glyph stream", "本地字形流")),
  );
  write(
    "meter",
    source ? source.seconds.toFixed(2) + " s · " + source.stop : "EQG · 1",
  );
  write(
    "stamp",
    zh
      ? n + " 格 · " + b + " 张原图"
      : n +
          (n === 1 ? " cell" : " cells") +
          " · " +
          b +
          (b === 1 ? " drawing" : " drawings"),
  );
  write(
    "spacing",
    square ? msg("Compact", "紧凑排列") : msg("Full cells", "显示原格"),
  );
  write("code", "SHA-256 · " + cur.sha);
  write("caption", cur.cells.map((c) => c.letter ?? "\uFFFC").join(""));
  $("again").hidden = source !== samples.water;
  $("jump").hidden = b === 0;
  const div = $("viewer");
  div.replaceChildren();
  div.classList.toggle("square", square);
  let group;
  cur.cells.forEach((c, i) => {
    const word =
      c.letter && /[\p{Script=Latin}\p{Number}\p{Mark}'’-]/u.test(c.letter);
    if (!word || !group || group.childElementCount >= 14) {
      group = document.createElement("span");
      group.className = "word";
      div.append(group);
    }
    const b = tile(
      c,
      !square,
      msg("Cell ", "第 ") +
        (i + 1) +
        " · " +
        (c.letter || msg("drawing", "图形")),
    );
    b.tabIndex = -1;
    b.dataset.pos = i;
    b.onclick = () => select(i);
    b.onkeydown = (e) => {
      if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
        e.preventDefault();
        select(i + (e.key === "ArrowLeft" ? -1 : 1), true);
      }
    };
    group.append(b);
    if (!word) group = null;
    if (c.letter === "\n") {
      const br = document.createElement("i");
      br.className = "newline";
      div.append(br);
    }
  });
  const refs = $("refs");
  refs.replaceChildren();
  for (const r of source?.references || []) {
    const line = document.createElement("div");
    line.append(
      "[" + r.address + "] " + r.field + " · " + r.shape.slice(0, 12) + " ",
    );
    addLink(line, r.source, msg("Public domain drawing", "公有领域图片"));
    refs.append(line);
  }
  const note =
    source === samples.water
      ? msg(
          "These are the earliest and latest drawings on this three-form atlas sheet. The reader chose both correctly. Its phrase “three wavy lines” overlooks the shorter marks beside the central stroke.",
          "本页图谱收录三种字形。模型选对了其中最早与最晚的两幅图。它把甲骨文说成三条波浪线，忽略了主笔两旁的短点。",
        )
      : source === samples.reentered
        ? msg(
            "This time the illustrated answer itself served as the page. The second reply repeats some of its claims.",
            "本次输入的页面就是上一次的图文回答。第二次回答沿用了一些说法。",
          )
        : source
          ? msg(
              "A recorded response from one session. Select any cell to see its original pixels.",
              "来自一次真实会话。选择任意一格即可查看原始像素。",
            )
          : msg(
              "Only local encoding and decoding are active. Your stream is ready for the reader.",
              "本页只在本机编解码。可将字形流交给模型阅读。",
            );
  write("note", note);
  $("slider").max = n;
  select(index);
}
async function show(bytes, kind, info = null) {
  const data = await engine.open(bytes);
  if (!data.cells.length)
    throw Error(msg("The stream is empty.", "字形流为空。"));
  if (
    info &&
    (info.hash !== data.sha ||
      info.references.some((r) => data.cells[r.ordinal]?.sha !== r.shape))
  )
    throw Error(
      msg("The recording does not agree with the file.", "记录与文件不同。"),
    );
  packet = bytes;
  cur = data;
  source = info;
  mode = kind;
  index = info?.references[0]?.ordinal ?? 0;
  if (!info) $("demo").value = "";
  recording();
}
async function demo(k) {
  const r = samples[k];
  if (!r) return;
  await show(engine.b64(r.data), "recording", r);
  $("demo").value = k;
}
function exportFile(bytes, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([bytes], { type: "application/octet-stream" }),
  );
  a.download = name + ".eqg";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 20000);
}
function rack() {
  const t = $("tray");
  t.replaceChildren();
  for (const id of ["open", "empty", "export"]) $(id).disabled = !room.length;
  room.forEach((c, i) => {
    const b = tile(c, false, msg("Remove cell ", "移除 ") + (i + 1));
    b.onclick = () => {
      room.splice(i, 1);
      rack();
    };
    b.title = b.ariaLabel;
    t.append(b);
  });
}
function collected() {
  return room.map((c) => c.letter ?? c);
}
function translate() {
  document.documentElement.lang = zh ? "zh-Hans" : "en";
  for (const [element, text] of bilingual)
    element.textContent = zh ? element.dataset.zh : text;
  write("lang", zh ? "English" : "中文");
  const d = $("demo"),
    last = d.value;
  d.replaceChildren();
  const local = new Option(msg("Local stream", "本地字形流"), "");
  local.disabled = true;
  d.append(local);
  for (const [k, t] of Object.entries(titles))
    d.append(new Option(t[Number(zh)], k));
  d.value = last;
  rack();
  recording();
}
async function start() {
  $("licences").textContent = config.license;
  translate();
  if (
    !window.isSecureContext ||
    !window.DecompressionStream ||
    !window.CompressionStream
  )
    throw new Error(
      msg(
        "Open the downloaded file in a recent browser or use HTTPS.",
        "请使用新版浏览器打开下载的文件，或通过 HTTPS 访问。",
      ),
    );
  engine = await loadCarrier(config);
  $("demo").onchange = (e) => run(() => demo(e.target.value));
  $("lang").onclick = () => {
    zh = !zh;
    translate();
  };
  $("spacing").onclick = () => {
    square = !square;
    recording();
  };
  $("slider").oninput = (e) => select(Number(e.target.value) - 1);
  $("next").onclick = () => select(index + 1);
  $("prev").onclick = () => select(index - 1);
  $("again").onclick = () => run(() => demo("reentered"));
  $("jump").onclick = () => {
    const ids = cur.cells
      .map((c, i) => (c.letter ? -1 : i))
      .filter((i) => i >= 0);
    select(ids.find((i) => i > index) ?? ids[0], true);
  };
  $("file").onchange = (e) => {
    const f = e.target.files[0];
    e.target.value = "";
    if (f)
      run(async () => {
        if (f.size > 24 * 1024 * 1024) throw Error("24 MiB");
        await show(new Uint8Array(await f.arrayBuffer()), "file");
      });
  };
  $("save").onclick = () =>
    exportFile(packet, source ? $("demo").value : "stream");
  $("clip").onclick = () =>
    run(() => {
      const c = cur.cells[index];
      if (
        room.length === 256 ||
        room.reduce((n, e) => n + e.w * e.h, 0) + c.w * c.h > 32000000
      )
        throw Error(
          msg(
            "Export your collection before adding more.",
            "请先导出已有的图形。",
          ),
        );
      room.push(c);
      rack();
    });
  $("empty").onclick = () => {
    room = [];
    rack();
  };
  $("open").onclick = () =>
    run(async () => show(await engine.pack(collected()), "new"));
  $("export").onclick = () =>
    run(async () => {
      const out = await engine.pack(collected());
      await engine.open(out);
      exportFile(out, "collection");
    });
  $("typeset").onclick = () =>
    run(async () =>
      show(await engine.pack(Array.from($("entry").value)), "new"),
    );
  $("prepend").onclick = () =>
    run(async () =>
      show(await engine.pack([...$("entry").value, ...collected()]), "new"),
    );
  await demo("water");
  document.body.dataset.ready = "true";
}
run(start);
