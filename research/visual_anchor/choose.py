"""Ask about previously untested subjects through the ordinary photo composer."""

from pathlib import Path
from zipfile import ZipFile
import sys

from PIL import ImageChops
from equisymbol import open_inscription as app
from equisymbol.visual_dialogue import open_forms as forms, ink
from radial.stream_folio import png
from research.visual_dialogue import common as c
from research.open_inscription import choose as original, browser

R = Path("research/visual_anchor")
E = c.BASE / "visual-anchor"
W = c.HOME / "visual-anchor"
PLAN = "7927110b1a055e37453c2a43d689953a6428a378a0e8333518b1615a9adafdd9"
METHOD = "ad94b28101cc2dac98b0fcb6093d05c0f3673eae39815e04405e51842cd2c37e"
PRIOR = "d30faf945ec917bafe97f722514c7bf314a8b45695988af8efe5d448367c8dd7"
BROWSER = "b803e3b5f9b1d9317ce0d71a67d21b93e9ffba32f2d5a00c348dbc2b29828e40"
SOURCES = E / "sources.json"
PROMPTS = {"zh": browser.ZH, "en": browser.EN}
VIEWS = ("clean", "damaged", "modern")
SEED = 1200377


def pins():
    out = {
        **original.pins(),
        str(E / "protocol.md"): PLAN,
        str(E / "method.md"): METHOD,
        str(original.SOURCES): PRIOR,
        str(original.E / "browser.json"): BROWSER,
        **c.pins(
            [
                R / "choose.py",
                original.ROOT / "browser.py",
                "equisymbol/open_inscription.py",
            ]
        ),
    }
    c.verify(out)
    return out


def rank(key):
    return c.digest(("visual-anchor/1200377/" + key).encode())


def select(book):
    used = original.matches(book)
    prior = {n for n, _ in used} | set(original.RESERVED)
    originals = {
        p["png"]
        for n in prior
        for p in book.lookup(n).pictures
        if p["stage"] == "oracle"
    }
    seen = {rows["oracle"].ink.digest for _, rows in used}
    proposals = sorted(original.items(book), key=lambda pair: rank(pair[0]))
    chosen = []
    for name, rows in proposals:
        q = rows["oracle"].ink
        if (
            name in prior
            or q.digest in seen
            or rows["oracle"].addresses[0]["png"] in originals
        ):
            continue
        keys = original.FIELDS["en"]
        if len(chosen) % 2 and {chosen[-1][1][k].ink.digest for k in keys} & {
            rows[k].ink.digest for k in keys
        }:
            continue
        seen.add(q.digest)
        chosen.append((name, rows))
        if len(chosen) == 128:
            break
    return chosen[: len(chosen) // 2 * 2]


def pictures(book, name, lang, pair):
    template = PROMPTS[lang]
    raw = app.prepare(template, atlas=name, book=book)
    changed = ink.snapshot(raw, damage=1 + (pair * 7 + int(lang == "zh")) % 19)
    return dict(
        clean=raw,
        damaged=png(changed),
        modern=png(ink.snapshot(template.replace("@", name))),
    )


def bounds(left, right):
    a, b = ink.photo(left), ink.photo(right)
    if a.size != b.size:
        raise ValueError("Unmatched shape")
    box = ImageChops.difference(a, b).getbbox()
    if not box or box[2] - box[0] > 30 or box[3] - box[1] > 44:
        raise ValueError("Subject not isolated")
    return box


def build(plan, method):
    start = c.start()
    if (plan, method) != (PLAN, METHOD) or SOURCES.exists():
        raise ValueError("different or existing registration")
    files = pins()
    book = forms.Atlas()
    chosen = select(book)
    if len(chosen) < 64:
        raise ValueError("insufficient")
    W.mkdir(exist_ok=True, parents=True)
    src = []
    secret = []
    with ZipFile(W / "questions.zip", "x") as z:
        for i in range(0, len(chosen), 2):
            pair = i // 2
            for lang in PROMPTS:
                questions = [
                    pictures(book, name, lang, pair) for name, rows in chosen[i : i + 2]
                ]
                clean = bounds(*(q["clean"] for q in questions))
                modern = bounds(*(q["modern"] for q in questions))
                for view in VIEWS:
                    for side, data in enumerate(questions):
                        name, rows = chosen[i + side]
                        raw = data[view]
                        sha = c.digest(raw)
                        original.write(z, sha + ".png", raw)
                        src.append(
                            dict(
                                pair=pair,
                                side=side,
                                lang=lang,
                                view=view,
                                png=sha,
                                shape=ink.photo(raw).size,
                            )
                        )
                        secret.append(
                            dict(
                                title=name,
                                source=rows["oracle"].addresses[0]["png"],
                                png=sha,
                                changed=modern
                                if view == "modern"
                                else clean
                                if view == "clean"
                                else None,
                                marks=[
                                    rows[x].ink.digest for x in original.FIELDS[lang]
                                ],
                            )
                        )
    assert len({r["png"] for r in src}) == len(chosen) * 6
    ref = c.rows(W / "reference.jsonl.gz", secret)
    receipt = dict(
        files=files,
        queries=c.sha(W / "questions.zip"),
        reference=ref,
        subjects=len(chosen),
        cases=src,
        headings=len(book.entries),
        drawings=len(book.art),
        cost=c.cost(start),
    )
    print("sources", c.save(SOURCES, receipt), len(src), receipt["cost"])


def verify(pin):
    doc = c.read(SOURCES, pin)
    assert doc["files"] == pins()
    c.check(W / "questions.zip", doc["queries"])
    return doc


if __name__ == "__main__":
    build(*sys.argv[1:])
