"""One visual reader, one model download and one installed offline file."""

from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import sys

from equisymbol.open_reading import desk
from research.open_reading import site as parent, reserve as ink
from research.evidence_pass import site as check
from research.script_twins import site as traditional
from research.slanted_print import site as rotation
from . import study as s
from .study import code, c

APP = "read-page.html"
OFFLINE = "EquiSymbol-Pages.html"
EXTRA = Path("equisymbol/script_twins")
CREDIT = [
    *parent.CREDIT,
    *[EXTRA / k for k in ("NOTICE.txt", "APACHE-2.0.txt")],
    Path("equisymbol/evidence_pass/NOTICE.txt"),
]
CONTEXT = """<label class="decision" for="check">
<input id="check" type="checkbox">
<span data-zh="原文可能无答案时，先收起选段">Hide suggestions the passage may not support</span></label>
<p class="fine hint" data-zh="此功能在英文上更可靠。可随时查看收起的选段。">More reliable in English. You can still inspect a hidden quotation.</p>"""
STYLE = """
.demo{flex-wrap:wrap}
.decision{display:flex;align-items:center;line-height:1.45;font-size:.95rem;gap:.6rem;min-height:32px;margin-top:.7rem;cursor:pointer}
.decision input{flex:none;width:1.15rem;height:1.15rem;accent-color:#006559;margin:0}
.hint{margin:.15rem 0 .8rem 1.75rem;line-height:1.4}
button#example-tc{white-space:nowrap}
"""
CHECK_JS = """$("check").addEventListener("change",()=>{
    if (last?.q&&!busy) {
        last.revealed=false;
        const previous=last;
        forget();
        last=previous;
        paint(last);
    }
  });"""
METADATA = """column_shift_px: {passage:r.p.tilt?.d??null,question:r.q?.tilt?.d??null},
        reading_extension:expect.patch,compute_ms:Object.fromEntries("""


def prepare(spec, worker, credit, examples):
    enabled = "cut" in spec
    pair = {lang: examples[lang] for lang in ("en", "zh")}
    op = check.replace
    if enabled:
        html = check.prepare(spec, worker, credit, pair).decode()
        html = op(
            html, '<div class="row actions">', CONTEXT + '<div class="row actions">'
        )
        title = "Read with evidence"
        en = "Is there an answer here?"
        zh = "原文里有答案吗？"
        before = "EquiSymbol-Checked.html"
    else:
        html = desk.document(spec, worker, pair, credit).decode()
        title = "Read"
        en = "Answers in the original ink"
        zh = "从原文中找答案"
        before = "EquiSymbol-Read.html"
    for f, g in (
        (
            "<title>" + title + " · EquiSymbol</title>",
            "<title>Read a page · EquiSymbol</title>",
        ),
        (
            'data-zh="' + zh + '">' + en + "</h1>",
            'data-zh="从字形读懂一页">Read a page</h1>',
        ),
        (
            '<button class="end plain" id="clear"',
            '<button id="example-tc" data-zh="繁體">繁體</button><button class="end plain" id="clear"',
        ),
        ('data-zh="中文">Chinese</button>', 'data-zh="简体">简体</button>'),
        ("</style>", STYLE + "</style>"),
    ):
        html = op(html, f, g)
    head, rest = html.split("<script>")
    old, tail = rest.split("</script>")
    extra = json.dumps(
        {k: b64encode(v).decode() for k, v in examples["tc"].items()},
        separators=(",", ":"),
    )
    js = op(
        old,
        'for (const lang of ["en", "zh"]) {',
        "examples.tc=" + extra + ';\n  for (const lang of ["en", "zh", "tc"]) {',
    )
    js = op(js, "compute_ms: Object.fromEntries(", METADATA)
    js = op(js, '"' + before + '"', '"' + OFFLINE + '"')
    if enabled:
        js = op(
            js,
            "const held = active && r.support < expect.cut;",
            'const held = active && $("check").checked && r.support < expect.cut;',
        )
        js = op(
            js,
            "threshold: expect.cut, offered: !held,",
            'threshold: expect.cut, checked:$("check").checked, offered: !held,',
        )
        js = op(js, "function translate() {", CHECK_JS + "\n  function translate() {")

    def stamp(k):
        return b64encode(sha256(k.encode()).digest()).decode()

    head = op(head, stamp(old), stamp(js))
    return (head + "<script>" + js + "</script>" + tail).encode()


def claims(result):
    en, zh, tc = (result["fixed"][k]["exact"] for k in ("en", "zh", "tc"))
    n = result["museum"]["actual"]
    statement = dict(
        en=f"One reader handles English, Simplified Chinese and Traditional Chinese. On the previously evaluated development pictures it found {en}/256, {zh}/256 and {tc}/246 exact replies respectively. It found {n}/48 on questions written for museum screenshots. It can misread a name or quote a nearby phrase. Check the original. Some passages may be familiar to MiniLM from pretraining.",
        zh=f"同一个模型可读英文、简体和繁体字。在之前评测过的开发集排印图片中，三组分别完全答对 {en}/256、{zh}/256、{tc}/246 道问题。在博物馆网页截图中，答对 {n}/48 道按图编写的问题。模型可能认错名字或选错位置，请核对原图。MiniLM 在预训练中可能见过部分原文。",
    )
    if result["decision"]["optional"]:
        statement["en"] += (
            " The optional check can hide a correct quotation or leave an incorrect one visible."
        )
        statement["zh"] += " 可选的判断功能可能收起正确选段，也可能留下错误选段。"
    return statement


def main(pin):
    from equisymbol.coherent_reading.restore import ordered

    t, b = s.begin(
        "site",
        s.R / "site.py",
        s.E / "restore.py",
        *desk.FILES,
        *CREDIT,
        "research/open_reading/site.py",
        "research/open_reading/reserve.py",
        "research/evidence_pass/site.py",
        "research/script_twins/site.py",
        "research/slanted_print/site.py",
        "research/slanted_print/reserve.py",
        *(k[0] for k in ink.FACES.values()),
        c.check(s.path("audit"), pin),
    )
    checkdoc = s.read("audit", pin)
    data = s.read("score", checkdoc["score"])
    assert checkdoc["decision"] == data["decision"] and data["decision"]["direct"]
    x = s.read("export", data["export"])
    model, patch, tilt, engine, cut = ordered(s.update(x))
    worker = code.editor(model, patch, tilt)
    assert c.digest(worker) == engine
    spec = s.original("open-reading/site")["spec"]
    spec.update(**claims(data), patch=patch["sha"])
    if data["decision"]["optional"]:
        spec["cut"] = cut
    images = rotation.illustrations() if tilt else parent.examples()
    p, q = traditional.PRINTS["zh"]
    images["tc"] = dict(page=ink.print_page(p, "zh"), question=ink.print_page(q, "zh"))
    notices = "\n\n".join(n.read_text().rstrip() for n in CREDIT) + "\n"
    html = prepare(spec, worker, notices, images)
    files = {}
    for k, v in [(APP, html), (parent.NOTES, parent.archive(images))]:
        files[k] = c.install(s.W / k, lambda g: g.write(v))
    s.finish(
        "site",
        t,
        b,
        score=checkdoc["score"],
        export=data["export"],
        engine=engine,
        audit=pin,
        spec=spec,
        eligible=True,
        support=data["decision"]["optional"],
        size=len(html),
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
