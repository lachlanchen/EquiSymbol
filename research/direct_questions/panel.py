"""Reserve independent MKQA IDs in all three scripts and render both views."""

from collections import Counter
from io import BytesIO
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from PIL import Image, ImageFont
from fontTools.ttLib import TTFont
from equisymbol.letter_parts.marks import palette
from equisymbol.paired_stream import PairedStrip
from equisymbol.direct_questions.forms import tidy
from research.written_numbers.panel import (
    contents,
    push,
    fonts as base_fonts,
    picture,
    Face,
    FACES,
    FALLBACK,
    CODE as DRAW,
)
from research.open_questions import questions as first
from research.answer_briefly import questions as second
from research.written_numbers.sources import identifier
from . import study as s
from .study import c

__all__ = [
    "contents",
    "push",
    "main",
    "select",
    "previous",
    "QUESTIONS",
    "PIXELS",
    "CODE",
]
QUESTIONS = "questions.gz"
EXCLUDE = "exclude.gz"
PIXELS = "images.zip"
PRIOR = (
    "6da81934c5c7b396f6e366f17cfe92cc0d5099e2824a3b69d02ae251108b1215",
    "b2843482b56294ea4596a8d4958421fa111cca3d1ef03090c644a9485bb2307c",
)
CODE = [
    *DRAW,
    s.R / "panel.py",
    "research/written_numbers/sources.py",
    *first.FILES,
    *second.FILES,
    first.s.R / "study.py",
    second.s.R / "study.py",
    *(p.s.path("questions") for p in (first, second)),
]


def previous():
    all_ids, words = set(), set()
    for unit, auth in zip((first, second), PRIOR, strict=True):
        d = c.read(unit.s.path("questions"), auth)
        rows = list(unit.s.rows(d, unit.ROWS))
        ids = {r["id"] for r in rows}
        assert len(rows) == 288 and len(ids) == 96 and ids.isdisjoint(all_ids)
        all_ids.update(ids)
        words.update(identifier(r["question"]) for r in rows)
    return all_ids, words


def select(data, old, words, n=s.GROUPS):
    count = Counter()
    groups = {}
    ids = set()
    excluded = set()
    for r in data:
        k = r["example_id"]
        assert isinstance(k, int)
        count["rows"] += 1
        ids.add(str(k))
        queries = [r.get("queries", {}).get(lang) for lang in s.LANGS]
        excluded.update(
            identifier(q) for q in queries if isinstance(q, str) and q.strip()
        )
        if k in old:
            count["prior"] += 1
            continue
        kind = ((r.get("answers") or {}).get("en") or [{}])[0].get("type")
        if kind not in first.s.CLASSES:
            count["other_type"] += 1
            continue
        if not all(
            isinstance(q, str) and 1 <= len(q) <= 192 and q.strip() for q in queries
        ):
            count["length"] += 1
            continue
        item = dict(
            id=k, digest=first.key(k), category=kind, variants=tuple(map(tidy, queries))
        )
        if k in groups:
            assert groups[k] == item
            count["duplicate"] += 1
        groups[k] = item
    assert set(map(str, old)) <= ids
    seen = set(words)
    out = []
    for group in sorted(groups.values(), key=lambda g: (g["digest"], g["id"])):
        links = {identifier(v) for v in group["variants"]}
        if links.intersection(seen):
            count["same_question"] += 1
            continue
        seen.update(links)
        out.append(group)
        if len(out) == n:
            break
    if len(out) != n:
        raise ValueError("Insufficient new groups")
    rows = []
    for g, group in enumerate(out):
        for j, (lang, txt) in enumerate(zip(s.LANGS, group["variants"], strict=True)):
            rows.append(
                dict(
                    key=f"{g}/{lang}",
                    corpus=lang,
                    group=g,
                    instance=j,
                    language=lang,
                    id=group["id"],
                    category=group["category"],
                    digest=group["digest"],
                    source=c.digest(txt),
                    text=txt,
                )
            )
    count.update(
        ids=len(ids), excluded=len(excluded), groups=len(out), questions=len(rows)
    )
    return rows, dict(ids=sorted(ids), sources=sorted(excluded)), count


def fonts():
    base = base_fonts()
    path, _, pin = FACES["zh"]
    font = ImageFont.truetype(str(c.check(path, pin)), 28, index=3)
    assert font.getname()[0] == "Noto Sans CJK TC"
    with TTFont(path, fontNumber=3, lazy=True) as tt:
        known = {chr(k) for k, v in tt.getBestCmap().items() if v and tt.getGlyphID(v)}
    with TTFont(FALLBACK, lazy=True) as tt:
        alt = {chr(k) for k, v in tt.getBestCmap().items() if v and tt.getGlyphID(v)}
    return dict(
        en=base["en"],
        zh_cn=base["zh"],
        zh_tw=Face(font, known, ImageFont.truetype(str(FALLBACK), 28), alt),
    )


def main(pin):
    if pin != s.PLAN:
        raise ValueError("Unrecognized plan")
    t, b = s.begin("panel", *CODE, FALLBACK, *(v[0] for v in FACES.values()))
    qs, exclude, cohort = select(first.records(), *previous())
    assert cohort["rows"] == 10000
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
