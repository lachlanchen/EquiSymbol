"""Build the standalone reader and a verified delta for the web edition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from . import form_ink as ink
from .build_chronicle import DEFAULT
from .form_archive import prints
from .form_material import DATA, ROOT, pack, read, sha
from .trace_forms import KEY
from .trace_print import PREP, FOLDER, MODEL
from .visual_faces import Faces

PAGE = "cdf871d2012fce349801baa7f14425f08e38c70da01c0ccb8566f30a585da8ed"
SCORE = "8ed7052c4f499672c2a61fa0159b54ba4f7e407fa941daa7c7948e723e106e0f"
LOCAL = DATA / "reader/faces/portable"
PUBLIC = FOLDER / "portable"
SOURCE = ROOT / "radial/offline"
PORTABLE = ROOT / "docs/print.html"
OFFLINE = LOCAL / "EquiSymbol-Print.html"

STYLE = """
.printbar {display:flex;align-items:center;justify-content:space-between;gap:8px;margin:9px 0 3px}
.printbar label {font:13px var(--sans);color:var(--mute);margin:0}
.printbar select {font:14px var(--sans);border:1px solid var(--line);background:var(--tile);
 color:var(--ink);padding:6px 10px;border-radius:6px;max-width:62%}
#changes {display:block;color:var(--mute);font-size:13px;margin:3px 0 3px 0}
#projectedMarks {display:flex;gap:5px;flex-wrap:wrap}
.opticalCell {padding:1px;background:#fffefa;width:34px;height:34px;border:1px solid var(--line);
 border-radius:4px;object-fit:contain;opacity:.65}
.opticalCell.matchedPrint {border-color:var(--accent);opacity:1}
.opticalCell.focusPrint {border-color:var(--red);box-shadow:0 0 0 1px var(--red)}
#saveReader {padding:5px 10px;border:1px solid var(--line);background:var(--tile);color:var(--accent);font-size:13px}
#saveReader:hover {border-color:var(--accent)}
#saveReader[hidden], #changes[hidden], #projection[hidden]{display:none}
@media(max-width:520px){.opticalCell{width:28px;height:28px}}
"""

FORM = """
<div class="printbar">
<label for="typeChoice" data-en="Question typeface">提问字体</label>
<select id="typeChoice">
<option value="serif" data-en="Serif">宋体</option>
<option value="sans" data-en="Sans serif">黑体</option>
<option value="alternating" data-en="Alternating">逐字交替</option>
</select>
</div>"""

NORMAL = """
<div id="projection" class="chain" hidden>
<div class="label" data-en="Read as">模型视图</div>
<div id="projectedMarks" class="marks"></div>
</div>
<small id="changes" hidden></small>
"""

INFO = """
<h3 data-en="Two known typefaces">两种印刷体</h3>
<p data-en="The reader compares every pixel of a 32 × 32 print cell. Green borders mark nonprimary shapes that map to one serif rendering. The selected source cell keeps its own ink. An unrecognized drawing, scan or other font may have no entry.">读字时逐像素比对 32 × 32 的印刷字形，绿框标出可唯一对应到宋体的其他字形。输出保留原字形。画稿、扫描件和其他字体可能无法匹配。</p>
<p data-en="An address can be replayed with the same input in this edition. Both print tables use Noto CJK SC with a Hanazono fallback. A missing second-face letter remains in the primary print.">地址包须与同一输入在本版中一起使用。字形来自思源宋体和黑体对应的 Noto CJK SC，缺字时使用花园明朝。第二套字体仍缺字时保留第一套印刷体。</p>
"""


def build(page):
    pre = json.loads(read(FOLDER / "preparation.json", PREP))
    if not json.loads(read(FOLDER / "result.json", SCORE))["rule"]["whole_arm"]:
        raise ValueError("Source-preservation gate failed")
    data = json.loads(page.partition(KEY)[2].partition(b"</script>")[0])
    primary = prints(data["font"])
    table = Faces.read(primary.values(), MODEL.read_bytes(), pre["sha256"])
    raw = bytearray()
    changes = absent = 0
    for c, first in primary.items():
        try:
            g = ink.print_cell(c, 1)
        except ValueError:
            g = first
            absent += 1
        raw.extend(g)
        changes += int(table(g) != g)
    if absent != pre["missing"]:
        raise ValueError("Second face changed")
    for name, digest in pre["fonts"].items():
        read(ink.load_font(name)[2], digest)
    aux = dict(tiles=pack(bytes(raw)), distinct=pre["primary"], changes=pre["changes"], preparation=PREP)
    edits = []

    def replace(old, new, n=1):
        pattern = old.encode()
        if page.count(pattern) != n:
            raise ValueError(f"Expected {n} occurrences of {old[:100]!r}, found {page.count(pattern)}")
        start = 0
        for _ in range(n):
            at = page.index(pattern, start)
            edits.append((at, len(pattern), new))
            start = at + len(pattern)

    def before(key, insert):
        replace(key, insert + key)

    replace(
        KEY.decode() + "{", KEY.decode() + '{"second":' + json.dumps(aux, separators=(",", ":")) + ","
    )
    before("</style>\n</head>", STYLE)
    before('<div class="swatches" id="swatches"', FORM)
    before('<div id="cellTools"', NORMAL)
    before('<h3 data-en="What the reader does">', INFO)
    before(
        '<button id="pair"',
        """<button id="saveReader" hidden data-en="Save the offline reader">下载完整离线版</button>""",
    )
    before(
        "  async function restore(data) {\n    const text = printable",
        (SOURCE / "print_palette.js").read_text() + "\n",
    )
    before(
        "    const headers = Array.from(data.labels,",
        """    const prints = await printPalette(data.second, text.dictionary, unpack, body, cellInk);
""",
    )
    replace(
        "const match = FormEngine.photoIndex(addresses);",
        "const match = prints.checked(FormEngine.photoIndex(addresses));",
    )
    replace("match(cellInk(original))", "match(prints.canonical(original))")
    replace("ink = question.map(cellInk);", "ink = question.map(prints.canonical);")
    replace(
        "find: (g) => match(cellInk(g)),",
        "find: (g) => match(prints.canonical(g)),\n      compare: prints.compare,",
    )
    replace(
        "convert: (s) => text.print(s),",
        'convert: (s, face="serif") => prints.typeset(s,face,text.print(s)),',
    )
    replace(
        "const params = new URLSearchParams(location.search);",
        'const params = new URLSearchParams(location.protocol==="blob:" && window.name.startsWith("equiform-print?") ? window.name.slice(14) : location.search);',
    )
    before(
        "  function stream() {\n    const r = ui.answer;", (SOURCE / "print_view.js").read_text() + "\n"
    )
    before('    off("streamPanel", !ui.cells.length', "    printMarks(ui.cells,r);\n")
    before("    listen();\n    ui.busy = false;", "    printView();\n")
    replace('model.convert($("q").value)', 'model.convert($("q").value, $("typeChoice").value)', 2)
    replace("model.convert(s.text)", 'model.convert(s.text, $("typeChoice").value)')
    replace(
        'schema: "equiform/1",', 'schema: "equiform/1",\n      print_relation: pack.second.preparation,'
    )
    begin = 0
    full = bytearray()
    for at, count, patch in sorted(edits):
        assert at >= begin
        full.extend(page[begin:at])
        full.extend(patch.encode())
        begin = at + count
    full.extend(page[begin:])
    record = dict(source=PAGE, result=sha(full), bytes=len(full), parts=sorted(edits))
    instructions = json.dumps(record, separators=(",", ":"), ensure_ascii=False).replace("<", r"\u003c")
    base = (SOURCE / "print_loader.html").read_text()
    assert base.count("<!--DIFF-->") == 1
    loader = base.replace("<!--DIFF-->", instructions).encode()
    return (
        full,
        loader,
        dict(
            source=PAGE,
            preparation=PREP,
            score=SCORE,
            tiles=aux["tiles"]["sha"],
            scalars=len(primary),
            fallback=absent,
            redirected=changes,
            edition=sha(full),
            size=len(full),
            web=sha(loader),
            increment=len(loader),
            parts=len(edits),
        ),
    )


def main(release):
    if not __debug__:
        raise RuntimeError("Enable checks")
    t = perf_counter()
    LOCAL.mkdir(parents=True, exist_ok=True)
    base = read(DEFAULT, PAGE)
    full, loader, receipt = build(base)
    receipt["sources"] = {
        str(p.relative_to(ROOT)): sha(p.read_bytes())
        for p in (
            Path(__file__),
            SOURCE / "print_palette.js",
            SOURCE / "print_view.js",
            SOURCE / "print_loader.html",
        )
    }
    if release:
        preview = json.loads((LOCAL / "preview.json").read_bytes())
        if preview != receipt:
            raise ValueError("Different preview")
        qa = json.loads(read(LOCAL / "check.json", release))
        if (qa["edition"], qa["web"]) != (receipt["edition"], receipt["web"]) or not qa["verified"]:
            raise ValueError("Expected verified browser evidence")
        if PORTABLE.exists():
            raise FileExistsError(PORTABLE)
        PORTABLE.write_bytes(loader)
        PUBLIC.mkdir(parents=True, exist_ok=True)
        receipt["check"] = release
        note = PUBLIC / "edition.json"
    else:
        OFFLINE.write_bytes(full)
        (LOCAL / "print.html").write_bytes(loader)
        note = LOCAL / "preview.json"
    note.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(
        sha(note.read_bytes()),
        receipt["edition"],
        receipt["size"],
        receipt["increment"],
        perf_counter() - t,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--release")
    main(p.parse_args().release)
