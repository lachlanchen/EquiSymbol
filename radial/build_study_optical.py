"""Extend an authenticated study page with an opt-in second reading of printed crops."""

import json
import re

from . import build_recheck as register
from .build_study import read, replace, digest

EXTRA = ["recheck.js", "recheck_worker.js", "recheck_panel.js", "recheck.css"]
ENTRY = '<script type="text/plain" id="pen-worker">'
MARKER = '<script type="application/json" id="pen-review">'
LOADER = """  if (view === "review") {
    if (!reviewJob || reviewWorker !== worker) {
      reviewWorker=worker;
      const raw=document.getElementById("pen-review").textContent;
      const job=request("review-load",raw);
      reviewJob=job;
      job.catch(()=>{if(reviewJob===job)reviewJob=null});
    }
    await reviewJob;
    old();
  }
"""
DETAIL = """
        const optical=scan.report.hits[index];
        if(optical.initial===null && optical.firstPicture) {
          row.lastElementChild.querySelector("figcaption").textContent=tr("Original · no initial match","原图 · 初次未识别");
        }
        if(optical.firstPicture && optical.initial!==null) {
          row.append(sheetView(optical.firstPicture,tr("First reading","初次识别")));
        }
"""
SCORE = """
    if(!reply && scan?.report.positions?.[i]!=null){
      const h=scan.report.hits[scan.report.positions[i]],score=h.reply?.certified;
      if(h.review) {
        const text=!score ? tr("Empty crop. Kept the first reading.","空白切片，保留原识别结果。") :
          (score.ties===1
            ? tr("Closest picture","最接近的图形")
            : tr(score.ties+" pictures tied. Kept the first reading.",score.ties+" 个图形并列，保留原识别结果。"))
          +" · "+tr("similarity ","相似度 ")+score.value.toFixed(4)+tr(". A close match can still be wrong.","。图形相近，仍可能误认。");
        row.append(element("div",text,"comparison"));
      }
    }
"""
UNDO = """
      const h=scan.report.hits[scan.report.positions[i]];
      if(h.firstPicture && h.initial!==null)buttons.append(action(tr("Use first reading","恢复初次识别"),
        ()=>run("edit",()=>replace(h.firstPicture,true)),""));
"""


def table(folder, *, fixture=False):
    files = {k: (folder / k).read_bytes() for k in ("wasm", "weights", "descriptors", "scales")}
    count = len(files["scales"])
    if (
        not 1 <= count <= register.ROWS
        or len(files["descriptors"]) != count * 64
        or len(files["weights"]) != 497920
        or fixture != (count != register.ROWS)
    ):
        raise ValueError("Incompatible register size")
    body = register.web.pack_blobs(files)
    return json.dumps(body, separators=(",", ":")), count


def insert(original, expected, folder, *, fixture=False):
    if digest(original) != expected:
        raise ValueError("Different study release")
    text = original.decode()
    if ('"fixture":true' in text) != fixture or text.count(ENTRY) != 1 or MARKER in text:
        raise ValueError("Expected one compatible study page")
    record, size = table(folder, fixture=fixture)
    pin = digest(record.encode("ascii"))
    worker = replace(read("recheck_worker.js"), "__REVIEW_SHA__", pin)
    worker = replace(worker, "__REVIEW_SIZE__", str(size))
    kernel = read("recheck.js")
    if re.search("</script", kernel + worker + read("recheck_panel.js"), re.I):
        raise ValueError("Unexpected script boundary")

    def edit(old, new):
        nonlocal text
        text = replace(text, old, new)

    edit(
        "<title>EquiSymbol · Glyph study</title>",
        "<title>EquiSymbol · Glyph study · Second reading</title>",
    )
    edit(ENTRY, MARKER + record + "</script>\n" + ENTRY + "\n" + kernel + "\n" + worker + "\n")
    edit(
        "LineReader.reset(files.atlas);",
        "LineReader.reset(files.atlas);\n    OpticalReview.reset(files.atlas);",
    )
    before = 'if(op==="measure") return send(LineReader.scan(args));'
    edit(
        before,
        'if(op==="review-load") return send(await OpticalReview.load(args));\n    '
        'if(op==="measure"&&args.view==="review")return send(OpticalReview.measure(args));\n    '
        + before,
    )
    edit("let lineJob = null,", "let reviewJob=null,reviewWorker=null;\nlet lineJob = null,")
    edit("lineWorker=lineJob=null;", "lineWorker=lineJob=reviewWorker=reviewJob=null;")
    edit(
        '["lines", "flat", "cuts", "geometry", "mark"].includes(view)',
        '["lines", "flat", "cuts", "geometry", "mark","review"].includes(view)',
    )
    before = '  const { width, height, rgba } = page;\n  return request("measure"'
    edit(before, LOADER + before)
    before = "</style>\n</head>\n<body>"
    edit(before, read("recheck.css") + before)
    before = '<option value="flat" data-t="flat">Print, no line breaks</option>'
    edit(
        before,
        before
        + '\n              <option value="review" data-t="review">Print, recheck uncertain marks</option>',
    )
    before = 'lines: "印刷 · 保留换行",'
    edit(before, before + '\n    review:"印刷 · 复核疑难字形",')
    before = '<p class="note" id="boxes"></p>'
    edit(before, before + '<div id="checks" hidden></div>')
    before = "  function boxView() {"
    edit(before, read("recheck_panel.js") + "\n" + before)
    before = '    visible("measure", !!info);'
    edit(before, before + "\n    readings(info);")
    before = "        ctx.strokeRect(l, t, r - l, b - t);"
    edit(before, '        ctx.strokeStyle=h.firstPicture?"#0b7352":"#b34f32";\n' + before)
    before = '        row.append(sheetView(orig, tr("Original crop", "原始切片")));'
    edit(before, before + DETAIL)
    before = '    const change = element("div", undefined, "edit");'
    edit(before, SCORE + before)
    edit('tr("Exact reading ", "精确识别 ")', 'tr("Code for this glyph ", "当前字形编码 ")')
    edit('tr("Observed marks", "识别结果")', 'tr("Predicted marks", "预测字形")')
    before = "      const original = scan.report.hits[scan.report.positions[i]].original;"
    edit(before, before + UNDO)
    result = text.encode()
    return result, dict(
        parent=expected,
        sha256=digest(result),
        bytes=len(result),
        added=len(result) - len(original),
        register=pin,
        register_bytes=len(record),
        rows=size,
        fixture=fixture,
    )
