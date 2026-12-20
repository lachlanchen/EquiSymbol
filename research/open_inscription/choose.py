"""Prepare matched visual questions. Seal their expected paths separately."""

from collections import Counter
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from PIL import Image, ImageChops
from equisymbol.visual_dialogue import open_forms as forms, ink, volume
from radial.stream_folio import png, Glyph
from research.visual_dialogue import common as c
from research.visual_focus import questions

ROOT = Path("research/open_inscription")
E = c.BASE / "open-inscription"
W = c.HOME / "open-inscription"
SOURCES = E / "sources.json"
PLAN = "caedf3162acc0fb832ee646374102a7920b2eabce1ca55f84574dc2c45786d33"
RESERVED = "水火牛木山日月"
SEED = 1200373
PROMPTS = {
    "en": "For @, show the seal form, then the bronze form, then give its Mandarin reading.",
    "zh": "我想看@的金文、篆书，最后请附上拼音。",
}
FIELDS = {"en": ("seal", "bronze", "Mandarin"), "zh": ("bronze", "seal", "Mandarin")}
VIEWS = ("modern", "ancient")


def pins():
    out = {
        str(E / "protocol.md"): PLAN,
        **forms.FILES,
        **c.pins(
            [
                ROOT / "choose.py",
                "research/visual_focus/questions.py",
                *[
                    "equisymbol/visual_dialogue/" + f + ".py"
                    for f in ("ink", "open_forms", "shape_names", "volume")
                ],
                "radial/stream_folio.py",
            ]
        ),
    }
    c.verify(out)
    return out


def rank(name):
    return c.digest(("open-inscription/1200373/" + name).encode())


def write(z, name, b):
    z.writestr(ZipInfo(name), b, compress_type=ZIP_DEFLATED)


def items(book):
    for name in sorted(book.entries, key=rank):
        page = book.lookup(name)
        if name in RESERVED or not ink.supported(name, True) or len(page.pictures) != 3:
            continue
        if (
            ink.letter(name, True).original().size
            != ink.letter("字", True).original().size
        ):
            continue
        table, _ = volume.table(book, page)
        rows = {q.field: q for q in table.rows}
        if set(rows) >= {"Mandarin", "oracle", "bronze", "seal"}:
            yield name, rows


def matches(book, limit=128):
    seen = set()
    matches = []
    for name, rows in items(book):
        q = rows["oracle"].ink.digest
        if q in seen:
            continue
        if len(matches) % 2:
            ref = matches[-1][1]
            if {ref[k].ink.digest for k in FIELDS["en"]} & {
                rows[k].ink.digest for k in FIELDS["en"]
            }:
                continue
        matches.append((name, rows))
        seen.add(q)
        if len(matches) >= limit:
            break
    return matches[: len(matches) // 2 * 2]


def photograph(name, rows, view, lang, pair):
    prompt = PROMPTS[lang]
    i = prompt.index("@")
    # The index and question never use the same-size rendering of the subject.
    ins = None
    if view == "ancient":
        old = rows["oracle"].ink.original().resize((25, 25), Image.Resampling.BICUBIC)
        ins = Glyph.from_image(old)
    text = prompt.replace("@", name if view == "modern" else "字")
    pic, centre = questions.imprint(
        text, True, 1 + (pair * 7 + int(lang == "zh")) % 19, i, ins
    )
    return pic, centre


def match_size(pair):
    (a, x), (b, y) = pair
    if x != y or a.size != b.size:
        raise ValueError("Different question layout")
    diff = ImageChops.difference(a, b).getbbox()
    if not diff or any(abs(v - t) > 44 for v, t in zip(diff, (*x, *x), strict=True)):
        raise ValueError("The change is not confined to the subject")
    return diff


def create(path, book, selected):
    cases = []
    key = []
    with ZipFile(path, "x") as z:
        for j in range(0, len(selected), 2):
            for lang in PROMPTS:
                for view in VIEWS:
                    paired = [
                        photograph(n, r, view, lang, j // 2)
                        for n, r in selected[j : j + 2]
                    ]
                    diff = match_size(paired)
                    for side, (image, centre) in enumerate(paired):
                        name, rows = selected[j + side]
                        data = png(image)
                        photo = c.digest(data)
                        write(z, photo + ".png", data)
                        cases.append(
                            dict(
                                pair=j // 2,
                                side=side,
                                view=view,
                                lang=lang,
                                png=photo,
                                shape=image.size,
                            )
                        )
                        ins = rows["oracle"]
                        key.append(
                            dict(
                                png=photo,
                                title=name,
                                source=ins.addresses[0]["png"],
                                location=centre,
                                box=diff,
                                marks=[
                                    rows[field].ink.digest for field in FIELDS[lang]
                                ],
                            )
                        )
    if len({r["png"] for r in cases}) != len(cases) or len(
        set(r["title"] for r in key)
    ) != len(selected):
        raise ValueError("Duplicate question")
    return cases, key


def build(pin):
    clock = c.start()
    if pin != PLAN or SOURCES.exists():
        raise ValueError("Unexpected protocol or previously selected data")
    files = pins()
    book = forms.Atlas()
    pool = matches(book)
    if len(pool) < 64:
        raise ValueError("Insufficient families")
    W.mkdir(parents=True, exist_ok=True)
    cases, key = create(W / "questions.zip", book, pool)
    counts = {}
    for version in (False, True):
        abc = book.alphabet(illustrated=version)
        counts["expanded" if version else "print"] = dict(
            shapes=len(abc.names),
            titles=len(set(abc.names)),
            alias_shapes=len(abc.aliases),
            max_shapes=max(Counter(abc.names).values()),
            bytes=abc.face.nbytes + abc.keys.nbytes + abc.shapes.nbytes,
        )
    ref = c.rows(W / "reference.jsonl.gz", key)
    rec = dict(
        files=files,
        reference=ref,
        queries=c.sha(W / "questions.zip"),
        headings=len(book.entries),
        drawings=len(book.art),
        alphabet=counts,
        subjects=len(pool),
        cases=cases,
        cost=c.cost(clock),
    )
    print("sources", len(cases), c.save(SOURCES, rec), counts, rec["cost"], flush=True)


def verify(pin):
    s = c.read(SOURCES, pin)
    c.verify(s["files"])
    c.check(W / "questions.zip", s["queries"])
    return s


if __name__ == "__main__":
    build(*sys.argv[1:])
