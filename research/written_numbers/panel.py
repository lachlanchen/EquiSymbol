"""Seal the set of problems, render each exactly once and store both views."""

from collections import Counter
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from equisymbol.letter_parts.marks import palette
from equisymbol.paired_stream import PairedStrip
from research.letter_parts.print_pages import contents, push
from . import sources, study as s
from .study import c

QUESTIONS = "questions.gz"
LABELS = "labels.gz"
EXCLUDE = "exclude.gz"
PIXELS = "images.zip"
FACES = {
    "en": (
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        0,
        "4659bc0c58c5028dd488ec928d41d9265db43d9b669fc14ca8b0832daca7b144",
    ),
    "zh": (
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        2,
        "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a",
    ),
}
CODE = [
    s.R / "panel.py",
    "research/letter_parts/print_pages.py",
    "equisymbol/letter_parts/marks.py",
    "equisymbol/letter_parts/alphabet.py",
    *c.SURFACE,
]
WIDTH = 1016
PAD = 24
SIZE = 28


FALLBACK = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FALLBACK_SHA = "ae7b7855e115a5966d8b1b3f80f254ccc117ec86f9965e202ee2940453837280"


class Face:
    def __init__(self, regular, known, extra, alternate):
        self.regular = regular
        self.known = known
        self.extra = extra
        self.covered = known | alternate

    def runs(self, t):
        last = 0
        for i, k in enumerate(t):
            if k in self.known:
                continue
            if k not in self.covered:
                raise ValueError("Unprintable codepoint")
            if last < i:
                yield self.regular, t[last:i]
            yield self.extra, k
            last = i + 1
        if last < len(t):
            yield self.regular, t[last:]

    def width(self, t):
        return sum(f.getlength(v, direction="ltr") for f, v in self.runs(t))

    def draw(self, d, t, y):
        x = PAD
        for f, v in self.runs(t):
            d.text((x, y), v, anchor="ls", fill=0, font=f, direction="ltr")
            x += f.getlength(v, direction="ltr")


def wrap(text, face, word):
    """Longest fitting prefix, with a preferred English break on a space."""
    line = ""
    for ch in text:
        if ch == " " and not line:
            continue
        if face.width(line + ch) > WIDTH:
            if not line:
                raise ValueError("Unprintable character width")
            if word and ch != " " and " " in line:
                prev, line = line.rsplit(" ", 1)
                yield prev.rstrip()
            else:
                yield line.rstrip()
                line = ""
        if line or ch != " ":
            line += ch
    if line.strip():
        yield line.strip()


def picture(text, face, language):
    lines = list(wrap(text, face, language == "en"))
    if not lines or "".join("".join(lines).split()) != "".join(text.split()):
        raise ValueError("Lost visible material")
    if max(face.width(x) for x in lines) > WIDTH:
        raise ValueError("Oversize line")
    page = Image.new("L", (WIDTH + 2 * PAD, 46 * len(lines) + PAD), 255)
    d = ImageDraw.Draw(page)
    for i, line in enumerate(lines):
        face.draw(d, line, i * 46 + 42)
    box = page.point(lambda x: 255 - x).getbbox()
    if (
        not box
        or min(box[:2]) < 2
        or box[2] > page.width - 2
        or box[3] > page.height - 2
    ):
        raise ValueError("Text touches edge")
    f = BytesIO()
    page.save(f, format="PNG", compress_level=3)
    return f.getvalue(), len(lines)


def fonts():
    faces = {}
    known = {}
    for lang, (path, index, sha) in FACES.items():
        c.check(path, sha)
        faces[lang] = ImageFont.truetype(str(path), SIZE, index=index)
        with TTFont(path, fontNumber=index, lazy=True) as x:
            known[lang] = {
                chr(k) for k, v in x.getBestCmap().items() if v and x.getGlyphID(v)
            }
    extra = ImageFont.truetype(str(c.check(FALLBACK, FALLBACK_SHA)), SIZE)
    with TTFont(FALLBACK, lazy=True) as x:
        alt = {chr(k) for k, v in x.getBestCmap().items() if v and x.getGlyphID(v)}
    return {lang: Face(view, known[lang], extra, alt) for lang, view in faces.items()}


def main():
    sources.fetch()
    t, b = s.begin(
        "panel", *CODE, FALLBACK, *sources.PINS, *(v[0] for v in FACES.values())
    )
    qs, keys, exclude, cohort = sources.population()
    faces = fonts()
    stats = {k: Counter() for k in sources.SIZES}
    ledger = []
    seen = set()

    def work(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
            for j, req in enumerate(qs):
                q = req["text"]
                lang = req["language"]
                typed = palette().typed(q)
                assert len(typed) == len(q) and typed == PairedStrip.loads(typed.eqr)
                orig = push(z, seen, typed.eqr, "eqr")
                blank = set(q) - faces[lang].covered
                changed = sum(ch not in faces[lang].known for ch in q)
                stats[req["corpus"]].update(fallback=changed, affected=int(changed > 0))
                stats[req["corpus"]].update(
                    questions=1, marks=len(q), unsupported=int(bool(blank))
                )
                if blank:
                    photo, n = None, 0
                else:
                    raw, n = picture(q, faces[lang], lang)
                    photo = push(z, seen, raw, "png")
                    stats[req["corpus"]].update(images=1, lines=n)
                ledger.append(
                    dict(
                        **req,
                        typed=orig,
                        picture=photo,
                        lines=n,
                        fallback=changed,
                        unprintable=sorted(blank),
                    )
                )
                if (j + 1) % 150 == 0:
                    print("rendered", j + 1, len(seen), flush=True)

    files = {PIXELS: c.install(s.W / PIXELS, work)}
    with ZipFile(s.W / PIXELS) as z:
        assert len(z.namelist()) == len(seen)
        for r in ledger:
            data = contents(z, r["typed"], "eqr")
            assert PairedStrip.loads(data) == palette().typed(r["text"])
            if r["picture"]:
                with Image.open(BytesIO(contents(z, r["picture"], "png"))) as photo:
                    assert photo.mode == "L" and not photo.info
                    photo.verify()
    files.update(
        {
            QUESTIONS: c.rows(s.W / QUESTIONS, ledger),
            LABELS: c.rows(s.W / LABELS, keys),
            EXCLUDE: c.rows(s.W / EXCLUDE, sorted(exclude)),
        }
    )
    print(cohort, stats, flush=True)
    s.finish(
        "panel",
        t,
        b,
        files=files,
        cohort=cohort,
        stats=stats,
        links=len(exclude),
        inventory=palette().signature(),
        members=len(seen),
        revision=sources.REVISION,
        questions=len(qs),
        labels=len(keys),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
