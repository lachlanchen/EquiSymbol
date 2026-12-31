// Build one self-contained reading only when the user asks for it.
// No application DOM, network address, storage, transcript or script is copied.
(() => {
  "use strict";
  const styles = `*{box-sizing:border-box}
:root{--ink:#172e32;--soft:#53676a;--line:#d0dedc;--lake:#00685f;--cover:#e6f3ef;--wash:#f6f5f1}
body{margin:0;color:var(--ink);background:var(--wash);font:16px/1.55 system-ui,-apple-system,BlinkMacSystemFont,"Noto Sans CJK SC",sans-serif}
main{max-width:940px;padding:22px clamp(14px,4vw,40px) 60px;margin:auto;overflow-wrap:anywhere}
header,.line,nav{display:flex;align-items:center;justify-content:space-between;gap:9px 15px;flex-wrap:wrap}
header{border-bottom:2px solid;padding:6px 0 14px;color:var(--lake)}
header b{font-size:20px;letter-spacing:-.5px}
header span,.tag,.key,summary,nav a,label{font-size:13px;font-weight:650}
header span,.tag{color:var(--soft)}
h1,h2,p{margin:0}
h1,h2{line-height:1.22}
h1{font:500 clamp(28px,4.5vw,42px)/1.2 Georgia,"Noto Serif CJK SC",serif;letter-spacing:-.5px}
h2{font-size:17px}
p{color:var(--soft);font-size:14px;line-height:1.6}
small{font-size:13px;color:var(--soft)}
.band{padding:22px 2px 14px;display:grid;gap:6px}
.band .tag{color:var(--lake)}
.panel,details{margin:14px 0;border:1px solid var(--line);background:white;border-radius:12px;padding:clamp(14px,2.2vw,22px)}
.panel>*+*,details>*+*{margin-top:14px}
.primary{border-top:4px solid var(--lake)}
.spelling{color:var(--ink);font-size:18px;line-height:1.4;white-space:pre-wrap;unicode-bidi:plaintext}
.summary{margin-top:6px}
.scroll{max-width:100%;overflow:auto;overscroll-behavior-x:contain;padding:2px}
.plane{position:relative;max-width:100%;margin:0 auto}
.plane img{display:block;width:100%;height:auto}#size:checked~.panel .plane{max-width:none}
.box{position:absolute;outline:1px solid #00746d9c;outline-offset:0;background:#037e762e;pointer-events:none}
.box.operand{background:#e97d0b42;outline-color:#a45508db}
.box.support{outline:1px dashed #685da49c;background:#5844920e}
input:checked~.scroll .box{display:none}
input{margin:0 7px 0 0;vertical-align:middle;accent-color:var(--lake)}
label,input,summary{cursor:pointer}
label{display:inline-block;margin:10px 0 0;color:var(--soft)}
.tags{display:flex;gap:8px;flex-wrap:wrap}
.key{color:#005c56;background:#e0f3ef;padding:4px 8px;border-radius:4px}
.key.operand{color:#743a00;background:#ffeed8}
.key.support{color:#514584;background:#f0edfd}
nav{justify-content:flex-start;gap:8px}
a{color:var(--lake);text-decoration:none}
nav a{padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:#fbfdfc}
a:hover{background:var(--cover)}
summary{color:var(--lake)}
pre{font-size:12px;line-height:1.6;white-space:pre-wrap;word-break:break-word;background:var(--wash);padding:12px;border-radius:4px}
:focus-visible{outline:3px solid #c7811b;outline-offset:3px}
footer{margin:26px 2px 0;font-size:13px;color:var(--soft)}
@media print{body{background:white}main{padding:0}.panel{break-inside:avoid}nav,input,label,details{display:none}.box{print-color-adjust:exact}.scroll{overflow:visible}}`;
  const MAX = 48 * 1024 * 1024;
  const png = "image/png";
  const binary = "application/octet-stream";
  const asData = (mime, value) => "data:" + mime + ";base64," + value;
  function textBytes(text) {
    let value = "";
    const bytes = new TextEncoder().encode(text);
    for (let i = 0; i < bytes.length; i += 16384)
      value += String.fromCharCode(...bytes.subarray(i, i + 16384));
    return btoa(value);
  }
  function dimensions(b64) {
    const header = Uint8Array.from(atob(b64.slice(0, 32)), (v) =>
      v.charCodeAt(0),
    );
    const v = new DataView(header.buffer);
    if (v.getUint32(0) !== 0x89504e47 || v.getUint32(12) !== 0x49484452)
      throw Error("digest");
    const w = v.getUint32(16),
      h = v.getUint32(20);
    if (!w || !h) throw Error("digest");
    return [w, h];
  }
  function makeReading(reading, labels) {
    const { blobs, ...record } = reading;
    const { L, t, cn, reader, displayName, info, summary } = labels;
    const { strips, book, locations, action } = record;
    const reject = action === "declined";
    const doc = document.implementation.createHTMLDocument(
      L("EquiSymbol · Saved reading", "EquiSymbol · 阅读记录"),
    );
    doc.documentElement.lang = cn ? "zh-Hans" : "en";
    function put(root, k, word, cls) {
      const node = doc.createElement(k);
      if (cls) node.className = cls;
      if (word !== null && word !== undefined) node.textContent = String(word);
      root.append(node);
      return node;
    }
    const charset = put(doc.head, "meta");
    charset.setAttribute("charset", "utf-8");
    doc.head.prepend(charset);
    const policy = put(doc.head, "meta");
    policy.setAttribute("http-equiv", "Content-Security-Policy");
    policy.content =
      "default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'";
    const meta = put(doc.head, "meta");
    meta.name = "viewport";
    meta.content = "width=device-width,initial-scale=1";
    // Add the fixed stylesheet only to the file, outside the running app.
    let remaining = MAX;
    const main = put(doc.body, "main");
    const wrap = (root, cls) => put(root, "div", null, cls);
    const head = put(main, "header");
    put(head, "b", "EquiSymbol");
    put(head, "span", reader);
    function data(mime, base64) {
      remaining -= base64.length;
      if (remaining < 0) throw Error("leafLimit");
      return asData(mime, base64);
    }
    function file(nav, title, name, src, mime = binary) {
      if (!/^[a-z0-9.-]+$/.test(name)) throw Error("digest");
      const a = put(nav, "a", title);
      a.download = name;
      a.href = data(mime, src);
    }
    function line(root, text, note) {
      const title = wrap(root, "line");
      put(title, "h2", text);
      if (note) put(title, "span", note, "tag");
    }
    function picture(root, key, value, alt, boxes) {
      const [width, height] = dimensions(value);
      const marked = key === "page" && locations.length;
      if (marked) {
        const tags = wrap(root, "tags");
        for (const loc of locations) {
          if (!["quote", "operand", "support"].includes(loc.kind))
            throw Error("digest");
          const name = t(loc.kind === "quote" ? "quotation" : loc.kind);
          const what = loc.kind === "operand" ? name + " " + loc.operand : name;
          put(
            tags,
            "span",
            what + " · " + (loc.start + 1) + "–" + loc.stop,
            "key " + loc.kind,
          );
        }
        const toggle = put(root, "input");
        toggle.type = "checkbox";
        toggle.id = "marks";
        toggle.autocomplete = "off";
        put(root, "label", L("Hide locations", "隐藏位置标记")).htmlFor =
          toggle.id;
      }
      const stage = wrap(wrap(root, "scroll"), "plane");
      const zoom =
        key === "answer" || key === "decline"
          ? Math.max(1, Math.min(3, 82 / height))
          : 1;
      stage.style.width = Math.ceil(width * zoom) + "px";
      const img = put(stage, "img");
      img.alt = alt;
      img.src = data(png, value);
      img.width = width;
      img.height = height;
      if (!marked) return;
      for (const { start, stop, kind } of locations) {
        if (
          !Number.isInteger(start) ||
          !Number.isInteger(stop) ||
          start < 0 ||
          stop > boxes.length ||
          start >= stop
        )
          throw Error("digest");
        for (let index = start; index < stop; index++) {
          const [x, y, a, b] = boxes[index];
          if (
            !(0 <= x && x < a && a <= width && 0 <= y && y < b && b <= height)
          )
            throw Error("digest");
          const mark = put(stage, "span", null, "box " + kind);
          mark.dataset.index = index;
          Object.assign(mark.style, {
            left: (x * 100) / width + "%",
            top: (y * 100) / height + "%",
            width: ((a - x) * 100) / width + "%",
            height: ((b - y) * 100) / height + "%",
          });
        }
      }
    }

    const band = wrap(main, "band");
    put(band, "span", t(action === "read" ? "number" : action), "tag");
    const title = reject
      ? t("declined")
      : book
        ? t("drawings")
        : L("Answer and evidence", "回答与依据");
    put(band, "h1", title);
    put(
      band,
      "p",
      L(
        "Saved on this device. Includes the page and question. Keep this file private.",
        "保存在本机。本文件内含原页和问题，请妥善保管。",
      ),
    );
    const size = put(main, "input");
    size.id = "size";
    size.type = "checkbox";
    size.autocomplete = "off";
    put(
      main,
      "label",
      L("Enlarge ink and scroll", "放大字形并滚动查看"),
    ).htmlFor = "size";
    function panel(key, strip) {
      const role = reject && key === "answer" ? "decline" : key;
      const card = put(
        main,
        "section",
        null,
        key === "answer" ? "panel primary" : "panel",
      );
      card.dataset.role = role;
      const alt =
        role === "decline" ? L("Refusal marks", "弃答字形") : displayName(key);
      const marks =
        strip.marks + " " + (!cn && strip.marks === 1 ? "mark" : t("mark"));
      line(card, alt, marks);
      if (key === "page") put(card, "p", summary, "summary");
      picture(card, role, blobs[strip.png], alt, strip.boxes);
      if (strip.text !== null && key !== "page" && key !== "view")
        put(card, "p", strip.text, "spelling").dir = "auto";
      if (strip.unidentified)
        put(
          card,
          "p",
          L(
            "Some shapes have no spelling here. The packet keeps the actual ink.",
            "有些字形没有对应的编码。EQG 文件保留原始笔画。",
          ),
        );
      const nav = put(card, "nav");
      file(nav, "EQG", role + ".eqg", blobs[strip.packet]);
      file(nav, "PNG", role + ".png", blobs[strip.png], png);
      if (strip.framed)
        file(nav, t("ruler"), role + "-framed.png", blobs[strip.framed], png);
      if (strip.text !== null)
        file(
          nav,
          "TXT",
          role + ".txt",
          textBytes(strip.text),
          "text/plain;charset=utf-8",
        );
      if (strip.addresses)
        file(
          nav,
          "IDs",
          role + "-ids.json",
          textBytes(JSON.stringify(strip.addresses)),
          "application/json",
        );
    }
    if (reject)
      put(
        main,
        "p",
        L(
          "The reader declined. There may still be an answer in this passage.",
          "模型选择弃答。原文中仍可能有答案。",
        ),
      );
    if (strips.answer) panel("answer", strips.answer);
    if (book) {
      const block = put(main, "section", null, "panel");
      line(
        block,
        book.volume,
        L("PDF page ", "PDF 第 ") + book.number + (cn ? " 页" : ""),
      );
      picture(block, "prompt", blobs[book.prompt], t("questionView"));
      put(
        block,
        "p",
        L(
          "Look up the selected column on the source page below. Reading order follows the book.",
          "请核对下方原页中的字形栏。字形顺序依照原书。",
        ),
      );
      file(put(block, "nav"), "PNG", "prompt.png", blobs[book.prompt], png);
    }
    for (const k of ["capture", "question", "page", "original", "view"])
      if (strips[k]) panel(k, strips[k]);
    for (const k of Object.keys(strips))
      if (
        !["answer", "page", "view", "original", "question", "capture"].includes(
          k,
        )
      )
        panel(k, strips[k]);
    if (record.bookmark) {
      const block = put(main, "section", null, "panel");
      line(block, t("focus"), L("Bookmark", "书签"));
      put(
        block,
        "p",
        L(
          "To resume, open the same page with this reader, then import the bookmark. It contains the question context.",
          "使用同一模型打开同一原页，再载入书签。书签包含问题上下文。",
        ),
      );
      const nav = put(block, "nav");
      file(
        nav,
        L("Bookmark", "书签"),
        "memory.eqm",
        textBytes(JSON.stringify(record.bookmark)),
      );
      file(
        nav,
        L("Focus PNG", "位置权重 PNG"),
        "focus.png",
        record.bookmark.focus,
        png,
      );
    }
    const more = put(main, "details");
    put(more, "summary", t("details"));
    put(more, "pre", info);
    const details = {
      format: "EquiSymbol/Lens/1",
      indexing: "zero-based [start, stop), boxes [x0,y0,x1,y1)",
      ...record,
    };
    file(
      put(more, "nav"),
      t("receipt"),
      "reading.json",
      textBytes(JSON.stringify(details, null, 2)),
      "application/json",
    );
    put(
      main,
      "footer",
      L(
        "Numbers on this sheet start at 1. Saved coordinates start at 0. Open an EQG file in the visual reader to use its marks again. Check the source before relying on a reply.",
        "页面中的序号从 1 开始，下载的坐标从 0 开始。在视觉读者中载入 EQG 可再次使用字形。使用回答前请核对原文。",
      ),
    );
    const html = new Blob(
      [
        "<!doctype html>\n",
        doc.documentElement.outerHTML.replace(
          "</head>",
          () => "<style>" + styles + "</style></head>",
        ),
      ],
      { type: "text/html;charset=utf-8" },
    );
    if (html.size > MAX) throw Error("leafLimit");
    return html;
  }
  window.EquiSymbolReadingFile = makeReading;
})();
