"""Build a self-contained inspection of a native glyph reply in a second question."""

from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import sys

from PIL import Image

from equisymbol import linked_question as links
from equisymbol.day import workbook
from research.visual_dialogue import common as c

SOURCE = Path(__file__).parent
EVIDENCE = c.BASE / "question-desk"
DESK = EVIDENCE / "desk"
EXAMPLES = "cb00f4a328dd284a030592b5f0a3c87a6d84dfd09e682df0de700a8f801b43f6"
FORMS = "e638a4b8feb73d839ab50608bd663534c02d2b44996d8f3be10ff3aff82823c4"
PRINT = "76318031848686fd09ff7fec77bc3208fefb413ea19c71076a38b90257488a0b"
SITE = Path("docs/reading/link.html")


def picture(data):
    with Image.open(BytesIO(data)) as im:
        assert im.format == "PNG"
        im.load()
        return dict(w=im.width, h=im.height, png=b64encode(data).decode("ascii"))


def glyphs(raw, png, *, original=True):
    strip = links.marks(raw)
    ref = workbook.Record().add("proof", strip)
    assert ref["png"] == c.digest(png)
    if original:
        assert ref["packet"] == c.digest(raw)
    return dict(
        **picture(png),
        packet=b64encode(raw).decode("ascii"),
        digest=c.digest(raw),
        boxes=ref["boxes"],
        unread=ref["unidentified"],
    )


def pair(first, assembled, prefix, suffix):
    inside = links.insert(prefix, first, suffix)
    assert inside.packet == assembled
    cells = links.marks(assembled).cells[inside.start : inside.stop]
    assert cells == links.marks(first).cells and len(cells) > 0
    return inside.start


def build(pin):
    desk = c.read(DESK / "result.json", pin)
    assert desk["verified"]

    def get(path):
        return c.check(DESK / path, desk["files"][path]).read_bytes()

    cases = {}
    text = c.read(EVIDENCE / "eclipses.json", EXAMPLES)
    for lang in ("en", "zh"):
        d = text[lang]
        for i, event in enumerate(("solar", "lunar")):
            for mode in ("print", "type"):
                k = f"{lang}-{mode}-{event}"
                z = desk["rows"]["desktop"][k]

                def source(label, words, digest):
                    png = get(f"inputs/{k}-{label}.png") if mode == "print" else None
                    assert digest is None or c.digest(png or words) == digest
                    return dict(words=words, **(picture(png) if png else {}))

                a = z["first"]
                b = z["second"]
                row = cases[k] = dict(
                    front=source("first", d["sources"][i], a["input"]),
                    prompt=source("ask", d["ask"][i], a["query"]),
                    back=source("second", d["second"], b and b["input"]),
                    before=d["before"],
                    after=d["after"],
                    entity=d["choices"][i],
                    radius=d["radius"][i],
                    scores=desk["scores"][k],
                )

                def load(suffix, item):
                    t = "desktop/" + k + "-" + suffix
                    eqg = get(t + ".eqg")
                    png = get(t + ".png")
                    if item is not None:
                        assert (c.digest(eqg), c.digest(png)) == (
                            item["packet"],
                            item["png"],
                        )
                    row[suffix] = glyphs(eqg, png)
                    row[suffix]["reading"] = item and item["answer"]
                    return eqg

                if a["packet"]:
                    first = load("first", a)
                    after = load("question", None)
                    row["start"] = pair(first, after, d["before"], d["after"])
                    assert (
                        b["query"] == c.digest(after)
                        and b["packet"] == z["reopened"]["packet"]
                    )
                    if b["packet"]:
                        load("last", b)
                    else:
                        assert b["action"] == "declined"
                else:
                    assert a["action"] == "declined" and b is None
                assert row["scores"]["both"] == (
                    row["scores"]["first"] and row["scores"]["second"]
                )
    assert (
        set(cases)
        == set(desk["scores"])
        == set(desk["rows"]["desktop"])
        == set(desk["rows"]["phone"])
    )
    original = c.check(c.BASE / "reopened-answers/desktop.eqg", FORMS).read_bytes()
    proof = c.check(
        c.BASE / "point-and-read/examples/1-standard/compact/answer.png", PRINT
    ).read_bytes()
    joined = get("desktop/two-forms.eqg")
    assert c.digest(joined) == desk["drawings"]["desktop"]
    forms = cases["forms"] = dict(
        first=glyphs(original, proof, original=False),
        question=glyphs(joined, get("desktop/two-forms-question.png")),
        start=pair(original, joined, "比较", "的写法。"),
    )
    assert forms["first"]["unread"] == forms["question"]["unread"] == 2
    return dict(pin=pin, reader=desk["reader"], cases=cases)


def render(pin):
    data = build(pin)
    script = (SOURCE / "link.js").read_text()
    css = (SOURCE / "link.css").read_text()

    def sig(s):
        return b64encode(sha256(s.encode()).digest()).decode()

    raw = json.dumps(
        data, separators=(",", ":"), ensure_ascii=False, sort_keys=True
    ).replace("<", r"\u003c")
    template = (SOURCE / "link.html").read_text()
    for marker, content in (
        ("JS_HASH", sig(script)),
        ("CSS_HASH", sig(css)),
        ("STYLE", css),
        ("SOURCE", script),
        ("DATA", raw),
    ):
        key = "@@" + marker + "@@"
        assert template.count(key) == 1
        template = template.replace(key, content)
    b = template.encode()
    if len(b) > 8_000_000:
        raise ValueError("Check embedded image budget")
    return b


if __name__ == "__main__":
    raw = render(sys.argv[1])
    if len(sys.argv) == 3 and sys.argv[2] == "--write":
        SITE.write_bytes(raw)
    else:
        assert SITE.read_bytes() == raw
    print(len(raw), c.digest(raw))
