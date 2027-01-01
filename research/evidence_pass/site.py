"""Export the assessed selective reader with an explicit, reviewable decision."""

from base64 import b64encode
from hashlib import sha256
import json
import math
import sys

from equisymbol.open_reading import desk
from equisymbol.evidence_pass import bundle
from research.open_reading import site as parent
from . import study as s
from .study import c, old


APP = "read-evidence.html"
OTHER = {"en": "Who founded the museum?", "zh": "这家博物馆是哪一年建成的？"}


def content(results):
    a = results["en"]
    x = a["policies"]["support"]
    y = a["policies"]["all"]["accepted_correct"]
    u = x["accepted_correct"]
    z = x["correct_declines"]
    p = a["yes"]
    q = a["negative"]
    return dict(
        en=f"A second reading of the passage and question estimates whether the passage has an answer. The model can decline a good answer or return a wrong one. With printed English questions on SQuAD 2.0 development passages it kept {u} of the original {y} correct answers among {p} answerable questions. It declined {z} of {q} unanswered questions. It also trained on a machine translation into Chinese. Some material may be familiar to the initial multilingual model. Check each highlight yourself.",
        zh=f"模型会再读一遍原文和问题，估计原文能否作答。它可能放弃正确的答案，也可能返回错误的内容。在 SQuAD 2.0 开发集的英语排印图片中，共有 {p} 道题有答案，原先答对 {y} 道，加上判断后保留了其中 {u} 道。另有 {q} 道题没有答案，模型选择不回答其中 {z} 道。中文训练材料来自机器翻译。多语言模型预训练时可能见过部分材料。请逐条核对原文。",
    )


def replace(text, item, update):
    if text.count(item) != 1:
        raise ValueError(f"Missing or ambiguous UI fragment {item!r}")
    return text.replace(item, update)


def extension(worker, delta, identity):
    assert c.digest(delta) == identity["sha"]
    worker = replace(
        worker.decode(), "function openReader(", "function inspectReading("
    )
    payload = b64encode(delta).decode("ascii")
    meta = json.dumps(identity, separators=(",", ":"))
    code = """async function openReader(payload,expected) {
      const raw=atob("UPDATE");
      const bytes=new Uint8Array(raw.length);
      for (let k=0;k<bytes.length;k++) bytes[k]=raw.charCodeAt(k);
      return inspectReading(payload,expected,bytes,IDENTITY);
    }"""
    return (
        worker + "\n" + code.replace("UPDATE", payload).replace("IDENTITY", meta) + "\n"
    ).encode()


CARD = """<aside id="decline" aria-live="polite" hidden>
<h3 data-zh="原文可能没有回答这个问题">The passage may not answer this question</h3>
<p data-zh="这只是模型的判断。可以换一段原文、改问法，或查看模型放弃的选段。">This is the reader's judgment. Try another passage, change the question or review the quotation it withheld.</p>
<button id="tentative" data-zh="查看被放弃的选段">Inspect withheld quotation</button>
<p class="fine" id="rule"></p></aside>
"""
STYLE = """
#decline {margin-top:1rem;border-left:3px solid #af6e1a;padding:.7rem 1rem;
  color:#563b12;background:#fff9e9;line-height:1.45;border-radius:0 .6rem .6rem 0}
#decline h3 {font-weight:650;font-size:1.13em;color:#563b12}
#decline p {margin:.6rem 0}
#decline button {min-height:42px;max-width:100%;white-space:normal}
#reading.held #qual {padding: .6em .8em; color:#563b12; background:#fff5d8;border-radius:.5em}
"""
DECISION = """function paint(r) {
    const active = !!r.q;
    const held = active && r.support < expect.cut;
    if (active && !Number.isFinite(r.support)) throw Error("Missing support estimate");
    $("reading").classList.toggle("held", held);
    $("waiting").hidden = true;
    $("decline").hidden = !held || !!r.revealed;
    if (held && !r.revealed) {
        $("label").textContent=T("No quotation offered", "暂不作答");
        $("rule").textContent=T("Model score ", "模型分数 ")+r.support.toFixed(3)+T(" · threshold ", " · 阈值 ")+expect.cut.toFixed(3)+T(". These scores are not probabilities.","。分数不代表正确率。");
        $("timing").textContent=Math.round(r.ms.read+r.ms.find+r.ms.pack)+" ms";
        $("reading").hidden = true;
        return;
    }"""
INSPECT = """$("tentative").onclick=()=>{
    if (busy || !last || !last.q || !(last.support < expect.cut)) return;
    last.revealed = true;
    paint(last);
    $("results").focus({preventScroll:true});
  };"""


def prepare(spec, engine, credit, examples):
    html = desk.document(spec, engine, examples, credit).decode()
    html = replace(
        html,
        "<title>Read · EquiSymbol</title>",
        "<title>Read with evidence · EquiSymbol</title>",
    )
    html = replace(
        html,
        '<h1 data-zh="从原文中找答案">Answers in the original ink</h1>',
        '<h1 data-zh="原文里有答案吗？">Is there an answer here?</h1>',
    )
    html = replace(
        html,
        '<p data-zh="给出一段中英文文字或图片。模型从原文中选出回答，并交还相应字形。">Give the reader a passage in English or Chinese. It selects a reply and returns the marks it read.</p>',
        '<p data-zh="给出一段文字或图片。模型会选出一段原迹，也可能判断原文不足以作答。">Ask about a paragraph or a picture. The reader can quote the original marks or flag a question that may lack an answer.</p>',
    )
    html = replace(html, "</style>", STYLE + "</style>")
    html = replace(
        html, '<div id="reading" hidden>', CARD + '<div id="reading" hidden>'
    )
    html = replace(
        html,
        '<div id="record"></div>',
        '<p data-zh="试试原文里找不到答案的问题。例如选用中文示例，问「这家博物馆是哪一年建成的？」。">Try a question that the passage leaves open. For the English example, ask “Who founded the museum?”</p><div id="record"></div>',
    )
    # The original app obtains both answers from its own calculation.
    # Share the same selector with evaluation and retain the support logit.
    html = replace(
        html,
        "const { answer, first, end, logMass, runs } = q",
        "const { answer, first, end, logMass, runs, support } = q",
    )
    html = replace(html, 'op: "reply",', 'op: "reply", support,')
    earlier, script = html.split("<script>")
    js, suffix = script.split("</script>")
    old = js
    for k, v in (
        ("function paint(r) {", DECISION),
        ("function translate() {", INSPECT + "\n  function translate() {"),
        ('"EquiSymbol-Read.html"', '"EquiSymbol-Checked.html"'),
        (
            "function forget() {",
            """function forget() {
          $("decline").hidden=true;
          $("rule").replaceChildren();
          $("reading").classList.remove("held");""",
        ),
        (
            '? T("Selected answer", "选中的回答")',
            '? (held ? T("Withheld quotation", "已放弃的选段") : T("Selected answer", "选中的回答"))',
        ),
        (
            "const loose = [",
            """const loose = [
        held ? T("The model withheld this suggestion. Check it against the passage.", "模型放弃了这个选段，请仔细核对。") : null,""",
        ),
        (
            "page: r.p.count,",
            """page: r.p.count, support: r.support, threshold: expect.cut, offered: !held,""",
        ),
    ):
        js = replace(js, k, v)

    def stamp(source):
        return b64encode(sha256(source.encode()).digest()).decode("ascii")

    earlier = replace(earlier, stamp(old), stamp(js))
    return (earlier + "<script>" + js + "</script>" + suffix).encode()


def main(pin):
    credit = [*parent.CREDIT, s.E / "NOTICE.txt"]
    t, b = s.begin(
        "site",
        s.R / "site.py",
        old.R / "site.py",
        old.R / "reserve.py",
        *desk.FILES,
        *credit,
        *(x[0] for x in parent.r.FACES.values()),
        c.check(s.path("audit"), pin),
    )
    audit = s.read("audit", pin)
    grade = s.read("score", audit["score"])
    log = s.read("outputs", grade["outputs"])
    exported = s.read("export", log["export"])
    value = s.read("calibration", log["calibration"])
    assert value["cut"] == grade["cut"] == log["cut"] and math.isfinite(
        value["cut"]["support"]
    )
    assert audit["decision"] == grade["decision"]
    base = old.read("export", s.EXPORTED)["model"]
    spec = dict(
        **base,
        file="read-" + base["sha"][:16] + ".eqm",
        cut=value["cut"]["support"],
        **content(grade["results"]),
    )
    engine = extension(
        s.file(exported, bundle.WORKER).read_bytes(),
        s.file(exported, bundle.DELTA).read_bytes(),
        exported["model"],
    )
    examples = parent.examples()
    notices = "\n\n".join(f.read_text().rstrip() for f in credit) + "\n"
    app = prepare(spec, engine, notices, examples)
    files = {}
    for name, raw in [(APP, app), (parent.NOTES, parent.archive(examples))]:
        files[name] = c.install(s.W / name, lambda stream: stream.write(raw))
    s.finish(
        "site",
        t,
        b,
        files=files,
        spec=spec,
        score=audit["score"],
        audit=pin,
        update=exported["model"],
        engine=c.digest(engine),
        size=len(app),
        eligible=audit["decision"]["optional"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
