"""Seal original addresses, two-question blocks, glyphs and independent print."""

from collections import Counter, defaultdict
from functools import lru_cache
import io
from itertools import combinations
from pathlib import Path
import sys
import textwrap
from zipfile import ZipFile, ZipInfo

from PIL import Image, ImageFont, ImageDraw
import orjson

from . import corpus as d, study as s
from .study import c

F = Path("/usr/share/fonts/truetype")
FACES = {"en": (F / "dejavu/DejaVuSerif.ttf", 0), "zh": (F / "arphic/uming.ttc", 0)}
PANEL = "sources.jsonl.gz"
REFERENCES = "answers.jsonl.gz"
PAGES = "prints.zip"
GRID = "grid.json"


def rank(*parts):
    return c.digest(orjson.dumps(["EquiSymbol public browser", s.SEED, *parts]))


@lru_cache(4)
def letters(lang):
    font, num = FACES[lang]
    return ImageFont.truetype(
        str(font),
        28 if lang == "en" else 32,
        index=num,
        layout_engine=ImageFont.Layout.RAQM,
    )


def print_page(x, lang):
    """Only black pixels in one column. No metadata, bounding boxes or hidden text."""
    w = 58 if lang == "en" else 22
    lines = (
        textwrap.wrap(x, w, break_on_hyphens=False, break_long_words=True)
        if lang == "en"
        else [x[i : i + w].strip() for i in range(0, len(x), w)]
    )
    font = letters(lang)
    rects = [font.getbbox(t) for t in lines]
    width = max(r[2] - r[0] for r in rects) + 48
    step = max(49, max(r[3] - r[1] for r in rects) + 16)
    canvas = Image.new("L", (width, len(lines) * step + 32), 255)
    for i, (line, (x, y, *_)) in enumerate(zip(lines, rects, strict=True)):
        ImageDraw.Draw(canvas).text(
            (24 - x, 16 + i * step - y), line, font=font, fill=0
        )
    out = io.BytesIO()
    canvas.save(out, "PNG", compress_level=2)
    return out.getvalue()


def screen():
    titles, questions = set(), set()

    def values():
        for lang in s.LANG:
            for _, title, p, raw in d.pages(lang):
                titles.add(title)
                yield d.signature(p)
                for q in raw:
                    x = d.signature(q["question"])
                    questions.add(x)
                    yield x

    exact = d.Overlap(values())
    return exact, titles, questions


def choose(lang, training):
    support = d.font_chars(*FACES[lang])
    overlaps, titles, questions = training
    counts = Counter()
    eligible = defaultdict(list)
    used = set()
    for pid, title, p, qa in d.pages(lang, "dev"):
        counts["original"] += 1
        counts["questions"] += len(qa)
        field = d.signature(p)
        if not title or title in titles:
            counts["unavailable_title"] += 1
            continue
        if field in used:
            counts["duplicate_page"] += 1
            continue
        if overlaps.matches(field):
            counts["overlap"] += 1
            continue
        if len(p) >= d.CAP:
            counts["length"] += 1
            continue
        if not set(p) <= support:
            counts["font"] += 1
            continue
        group = c.digest(title)
        pairs = []
        for q in qa:
            r = d.decode(p, q, lang)
            k = d.signature(r["q"])
            if k in questions:
                counts["seen_question"] += 1
            elif (
                d.usable(r) and len(r["q"]) + len(p) <= d.CAP and set(r["q"]) <= support
            ):
                pairs.append(r)
        pairs.sort(key=lambda r: rank("q", lang, pid, r["id"]))
        chosen = next(
            ((a, b) for a, b in combinations(pairs, 2) if d.disjoint(a, b, lang)), None
        )
        if chosen is None:
            counts["no_pair"] += 1
            continue
        used.add(field)
        eligible[group].append(
            dict(pid=pid, lang=lang, group=group, passage=p, questions=chosen)
        )
        counts["eligible"] += 1
    counts["eligible_titles"] = len(eligible)
    for pages in eligible.values():
        pages.sort(key=lambda p: rank("page", lang, p["pid"]))
    chapters = sorted(eligible, key=lambda k: rank("title", lang, k))
    selected = [
        eligible[g][i] for i in range(4) for g in chapters if i < len(eligible[g])
    ][:128]
    counts["used"] = len(selected)
    counts["used_titles"] = len({p["group"] for p in selected})
    if counts["used_titles"] < 2:
        raise ValueError(f"No cross-title control in {lang}")
    ids = set()
    for i, p in enumerate(selected):
        later = selected[i + 1 :] + selected[:i]
        eligible = [a for a in later if a["group"] != p["group"]]
        bound = d.CAP - max(len(item["q"]) for item in p["questions"])
        donor = next((a for a in eligible if len(a["passage"]) <= bound), eligible[0])
        if len(donor["passage"]) > bound:
            counts["donor_overflow"] += 1
        p["donor"] = donor["pid"]
        for item in p["questions"]:
            assert item["id"] not in ids
            ids.add(item["id"])
    return counts, selected


def render(selected, fd, manifest, targets, observed):
    def add(x, lang):
        data = print_page(x, lang)
        key = c.digest(data)
        if key not in seen:
            seen.add(key)
            z.writestr(ZipInfo(key + ".png"), data)
        return key

    seen = set()
    with ZipFile(fd, "w") as z:
        for pg in selected:
            lang = pg["lang"]
            pair = pg.pop("questions")
            left = [dict(id=q["id"], text=q["q"], png=add(q["q"], lang)) for q in pair]
            ink = add(pg["passage"], lang)
            public = {k: pg[k] for k in ("group", "pid", "lang", "donor")}
            manifest.append(
                dict(
                    **public,
                    page_png=ink,
                    questions=[dict(id=q["id"], png=q["png"]) for q in left],
                )
            )
            targets.append(
                dict(
                    **public,
                    values=[{k: q[k] for k in ("id", "gold", "locs")} for q in pair],
                )
            )
            observed.append(dict(**pg, photo=ink, items=left))
    print("pages", len(selected), "images", len(seen), flush=True)


def main(plan):
    t, b = s.begin(
        "reservation",
        s.R / "corpus.py",
        s.R / "reserve.py",
        *s.TILES,
        "radial/ilm/tokens.py",
        "equisymbol/line_alphabet.py",
        "equisymbol/visual_grid.py",
        "equisymbol/visual_terms.py",
        "research/paired_type/material.py",
        *(v[0] for v in FACES.values()),
    )
    assert plan == s.PLAN
    stats = {}
    texts, groups, questions = training = screen()
    screen_stats = dict(
        training_strings=len(texts.source), titles=len(groups), questions=len(questions)
    )
    selected = []
    for lang in s.LANG:
        stats[lang], pages = choose(lang, training)
        print(lang, stats[lang], flush=True)
        selected += pages
    del training, texts
    manifest, targets, observed = [], [], []
    files = {
        PAGES: c.install(
            s.W / PAGES, lambda f: render(selected, f, manifest, targets, observed)
        )
    }
    files[PANEL] = c.rows(s.W / PANEL, observed)
    files[REFERENCES] = c.rows(s.W / REFERENCES, targets)
    grid, coverage = d.glyph_grid()
    files[GRID] = c.save(s.W / GRID, grid)
    assert len({v["page_png"] for v in manifest}) == len(selected)
    s.finish(
        "reservation",
        t,
        b,
        files=files,
        counts=stats,
        screen=screen_stats,
        cases=manifest,
        coverage=coverage,
        data={
            lang: {split: value[1] for split, value in src.items()}
            for lang, src in d.FILES.items()
        },
        fonts={k: [p.name, i, c.sha(p)] for k, (p, i) in FACES.items()},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
