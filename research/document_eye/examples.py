"""Public interface sources. Never imported by the model or the web application."""

from pathlib import Path
import subprocess
from . import study as z
from .study import c

DESK = c.BASE / "document-desk"
RULE = "f005eee0873c16209a01f3110c334df9eff2d58cf64129f93653dd4d4e104231"
PDF = "c82fdbc135d45eeaf4cdd360c13d285ceb749a0391a03a466cf8c8301b449833"
VERSION = "834bf2c511cc07d654202e843dba0fb4c210027d"
IDS = ("notice", "edit", "article")
SCHEDULE = ("字形设计课几点开始？", "字形设计课在哪个厅上课？", "谁教字形设计课？")
ARTICLE = (
    "What is the article title?",
    "How many Chinese logic questions were there?",
    "How many seconds did the 8B writer take on 128 warm quotation calls? Give the number only.",
)
TRANSLATE = "Translate into English: 这座桥是去年建成的。"
ILLUSTRATE = "Please show the oracle bone and seal forms of 馬."
PAIRS = (
    ("14:20", "青竹厅", "林乔"),
    ("16:45", "松风厅", "孙岩"),
    ("Reading and returning glyphs before transcription", "1,389", "99.84"),
)


def check():
    c.check(DESK / "protocol.md", RULE)
    return c.pins([DESK / "protocol.md", z.R / "examples.py", z.R / "notice.html"])


def cases():
    for i, source in enumerate(IDS):
        for k, (q, a) in enumerate(
            zip(ARTICLE if i == 2 else SCHEDULE, PAIRS[i], strict=True)
        ):
            yield dict(
                name=f"{source}-{k}",
                source=source,
                question=q,
                expected=a,
                numeric=(k > 0 if i == 2 else k == 0),
            )


def article():
    path = Path("paper/glyph-stream/nature.pdf")
    original = path.read_bytes()
    if c.digest(original) != PDF:
        original = subprocess.check_output(["git", "show", VERSION + ":" + str(path)])
    assert c.digest(original) == PDF
    return subprocess.run(
        ["pdftoppm", "-png", "-singlefile", "-scale-to", "2048", "-"],
        input=original,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def sources(browser, out):
    root = Path(out)
    root.mkdir()
    page = browser.new_page(
        viewport={"width": 1056, "height": 750}, device_scale_factor=1, locale="zh-CN"
    )
    try:
        text = (z.R / "notice.html").read_text(encoding="utf-8")
        for i, name in enumerate(IDS[:2]):
            html = text
            for before, after in zip(PAIRS[0], PAIRS[i], strict=True):
                assert html.count(before) == 1
                html = html.replace(before, after)
            page.set_content(html)
            page.evaluate("()=>document.fonts.ready")
            assert page.evaluate("document.body.scrollWidth") <= 1056
            page.screenshot(path=root / (name + ".png"), full_page=True)
        (root / "article.png").write_bytes(article())
    finally:
        page.close()
    c.save(
        root / "requests.json",
        dict(
            cases=list(cases()),
            additional=[TRANSLATE, ILLUSTRATE],
            pdf=PDF,
            version=VERSION,
        ),
    )


def sources_from_release(pin):
    record = c.read(DESK / "cpu.json", pin)
    c.verify(record["bindings"])
    for k, v in record["source"].items():
        c.check(DESK / "sources" / k, v)
    return record["source"]


def runtime_files():
    return [
        *(
            z.S / n
            for n in (
                "session.py",
                "library.py",
                "volume_store.py",
                "index.py",
                "alignment.py",
                "runtime.py",
                "pages.py",
                "desk.py",
                "desk.html",
                "desk.css",
                "desk.js",
                "__main__.py",
                "retina.py",
                "observe.py",
                "answer.py",
                "reader.py",
                "glance.py",
                "companion.py",
            )
        ),
        Path("tools/ilm-page"),
        Path("equisymbol/ink_span/desk.py"),
        Path("equisymbol/language.py"),
        z.path("package"),
        z.R / "browser.py",
        z.R / "study.py",
    ]
