"""A stand-alone reading edition that shares the installed language model."""

from base64 import b64encode
import json
import sys
from hashlib import sha256
from . import ui

from equisymbol.open_reading import desk
from equisymbol.script_twins import bundle
from research.open_reading import site as parent, reserve as ink
from . import study as s
from .study import c, old

APP = "read-traditional.html"
BRAND = "EquiSymbol Read · 繁體"
PRINTS = dict(
    parent.PRINTS,
    zh=(
        "週六上午，讀書會的成員在海濱圖書館集合。下午大家一起去市博物館參觀，晚上回到學校。",
        "讀書會的成員上午在哪裡集合？",
    ),
)
OTHER = {"en": "Where does the group meet on Friday?", "zh": "大家下午去哪裡參觀？"}


def content(grade, certified):
    tc = grade["estimates"]["tc"]
    n = tc["questions"]
    hit = tc["arms"]["joint"]["exact"]
    extra = certified["parts"]["new"]
    return dict(
        en=f"The camera gained {extra:,} traditional variants. The reader compares related forms but returns the script it saw. Some forms have more than one meaning. With both inputs typeset it answered {hit} of {n} DRCD development questions exactly after normalization. These articles were held out of training here. They may be familiar from earlier development studies or multilingual pretraining. This score concerns horizontal printed passages.",
        zh=f"新增 {extra:,} 個繁體字形。模型比對對應字形，回答時仍保留所見字形。字形對應可能有歧義。DRCD 開發集共 {n} 道題，原文和問題均為排印圖片，正規化後完全答對 {hit} 題。這些篇章未用於本次訓練，以往實驗或多語預訓練可能已接觸。此結果限於橫排印刷文字。",
    )


def extension(worker, delta, identity):
    assert c.digest(delta) == identity["sha"]
    assert worker.count(b"function openReader(") == 1
    worker = worker.replace(b"function openReader(", b"function readForms(")
    payload = b64encode(delta).decode("ascii")
    meta = json.dumps(identity, separators=(",", ":"))
    opt = """async function openReader(payload,expected) {
      const raw=atob("ADDITION");
      const bytes=new Uint8Array(raw.length);
      for (let k=0;k<bytes.length;k++) bytes[k]=raw.charCodeAt(k);
      return readForms(payload,expected,bytes,IDENTITY,true);
    }"""
    return (
        worker
        + b"\n"
        + opt.replace("ADDITION", payload).replace("IDENTITY", meta).encode()
        + b"\n"
    )


def replace_ui(html):
    # Localize the UI strings only. The worker, examples, data and licence
    # texts are independent and must keep their byte representation.
    head, tag, rest = html.partition(
        '<script type="application/octet-stream" id="payload">'
    )
    assert tag
    for start, end in ui.LABELS.items():
        a = 'data-zh="' + start + '"'
        assert a in head
        head = head.replace(a, 'data-zh="' + end + '"')
    worker, marker, script = rest.rpartition("<script>")
    assert marker
    text, close, tail = script.partition("</script>")
    assert close
    string = desk.FILES[3].read_text()
    assert desk.FILES[3].name == "desk.js"

    def signed(source):
        return b64encode(sha256(source.encode()).digest()).decode()

    key = signed(text)
    assert head.count(key) == 1
    for start, end in ui.MESSAGES.items():
        a = '"' + start + '"'
        assert a in string and text.count(a) == string.count(a)
        text = text.replace(a, '"' + end + '"')
    text = text.replace('"zh-Hans"', '"zh-Hant"').replace(
        '"EquiSymbol-Read.html"', '"EquiSymbol-Traditional.html"'
    )
    head = head.replace(key, signed(text))
    return head + tag + worker + marker + text + close + tail


def prepare(identity, engine, credit, examples):
    html = replace_ui(desk.document(identity, engine, examples, credit).decode())
    for a, b in (
        ("<title>Read · EquiSymbol</title>", "<title>" + BRAND + "</title>"),
        ("<span>Read</span>", "<span>Read · 繁</span>"),
        (">Answers in the original ink</h1>", ">Read traditional Chinese</h1>"),
        (
            ">Give the reader a passage in English or Chinese. It selects a reply and returns the marks it read.</p>",
            ">Type a passage or open a picture. Ask a question and compare the selected marks with the reader’s interpretation.</p>",
        ),
        (
            """id="example-zh" data-zh="繁體">Chinese</button>""",
            """id="example-zh" data-zh="繁體">繁體</button>""",
        ),
    ):
        assert html.count(a) == 1
        html = html.replace(a, b)
    return html.encode()


def main(pin):
    credit = [*parent.CREDIT, s.E / "NOTICE.txt", s.E / "APACHE-2.0.txt"]
    t, b = s.begin(
        "site",
        s.R / "site.py",
        s.R / "ui.py",
        s.R / "emit.py",
        old.R / "site.py",
        old.R / "reserve.py",
        *desk.FILES,
        *credit,
        *(x[0] for x in ink.FACES.values()),
        c.check(s.path("audit"), pin),
    )
    audit = s.read("audit", pin)
    grade = s.read("score", audit["score"])
    log = s.read("outputs", grade["outputs"])
    exports = s.read("export", log["export"])
    assert audit["optional"] == grade["decision"]["optional"]
    base = old.read("export", s.EXPORTED)["model"]
    assert base == exports["base"]
    identity = dict(
        **base, file="read-" + base["sha"][:16] + ".eqm", **content(grade, exports)
    )
    engine = extension(
        s.file(exports, bundle.ENGINE).read_bytes(),
        s.file(exports, bundle.DELTA).read_bytes(),
        exports["model"],
    )
    notices = "\n\n".join(f.read_text().rstrip() for f in credit) + "\n"
    images = {
        lang: dict(page=ink.print_page(p, lang), question=ink.print_page(q, lang))
        for lang, (p, q) in PRINTS.items()
    }
    app = prepare(identity, engine, notices, images)
    files = {}
    for name, raw in [(APP, app), (parent.NOTES, parent.archive(images))]:
        files[name] = c.install(s.W / name, lambda stream: stream.write(raw))
    s.finish(
        "site",
        t,
        b,
        files=files,
        spec=identity,
        score=audit["score"],
        audit=pin,
        update=exports["model"],
        engine=c.digest(engine),
        size=len(app),
        eligible=audit["optional"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
