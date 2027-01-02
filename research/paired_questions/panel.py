"""Select the next 256 groups after all the earlier question panels."""

from collections import Counter
from io import BytesIO
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from PIL import Image
from equisymbol.paired_stream import PairedStrip
from research.direct_questions import study as original, panel as prior
from research.direct_questions.panel import (
    PIXELS,
    QUESTIONS,
    EXCLUDE,
    FACES,
    FALLBACK,
    first,
    fonts,
    picture,
    palette,
    push,
    contents,
    select,
    identifier,
)
from . import study as s
from .study import c

__all__ = ["PIXELS", "QUESTIONS", "contents", "push", "EXCLUDE", "previous"]
CODE = [*prior.CODE, s.R / "panel.py", c.check(original.path("panel"), s.OLD)]


def previous():
    ids, used = prior.previous()
    existing = list(original.rows(original.read("panel", s.OLD), QUESTIONS))
    assert len(existing) == 768 and all(
        q["id"] not in ids and identifier(q["text"]) not in used for q in existing
    )
    ids.update(q["id"] for q in existing)
    used.update(identifier(q["text"]) for q in existing)
    assert len(ids) == 448
    return ids, used


def main(pin):
    if pin != s.PLAN:
        raise ValueError("Unrecognized plan")
    t, b = s.begin("panel", *CODE, FALLBACK, *(v[0] for v in FACES.values()))
    qs, exclude, cohort = select(first.records(), *previous())
    assert cohort["rows"] == 10000 and cohort["prior"] == 448
    faces = fonts()
    stats = {k: Counter() for k in s.LANGS}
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
            EXCLUDE: c.rows(s.W / EXCLUDE, [exclude]),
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
        inventory=palette().signature(),
        members=len(seen),
        archive=first.s.ARCHIVE,
        questions=len(qs),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
