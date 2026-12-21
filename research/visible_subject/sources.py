"""Pair real, previously untested illustrated entries with absent headings in the same wording."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo
import sys
from radial.stream_folio import png
from equisymbol.visual_dialogue import pictured_catalogue as m, spot_ink
from research.pictured_catalogue import study as prior, sources as previous
from research.reading_intention.choose import consultation, old, ink, v
from . import study as s, questions, frames
from .study import c


def existing():
    sealed = prior.read("sources", s.PRIOR)
    rows = list(c.consume(prior.REFERENCE, sealed["files"][prior.REFERENCE.name]))
    assert len(rows) == 1024 and len({x["family"] for x in rows}) == 256
    return sealed, rows


def basic():
    return [
        chr(i)
        for i in range(0x4E00, 0xA000)
        if all(ink.supported(chr(i), serif) for serif in (False, True))
    ]


def present(book, earlier):
    titles, families, shapes = consultation.blocked()
    for x in [*consultation.source(previous.older.FACTS), *earlier]:
        titles.add(c.identity(x["title"]))
        families.add(x["family"])
        shapes.update(x["rows"])
    keys = sorted(
        (s.rank("present/" + k), k)
        for k, r in old.vl.scan(v.CATALOGUE)
        if v.han(r.head) and len(v.pictures(r)) >= 3
    )
    census = dict(
        blocked_titles=len(titles),
        blocked_families=len(families),
        blocked_shapes=len(shapes),
        possible=len(keys),
    )
    rejected = Counter()
    group = []
    for key, k in keys:
        if len(group) == 128:
            break
        a = book.lookup(k)
        if a.group in families or c.identity(a.head) in titles:
            rejected["subject"] += 1
            continue
        try:
            table, _ = v.table(book, a)
            if shapes.intersection(r.ink.digest for r in old.pages.slots(table)):
                rejected["overlap"] += 1
                continue
            candidate = old.history.case(a, table, key)
            if isinstance(candidate, str):
                rejected[candidate] += 1
                continue
            entry, _ = candidate
            if not all(ink.supported(a.head, j) for j in (False, True)):
                rejected["face"] += 1
                continue
        except ValueError as exc:
            if not str(exc).startswith(
                (
                    "No ink",
                    "No visible glyph",
                    "Use more compact",
                    "A page has one",
                    "Cluster beginning",
                    "Use a shorter glyph",
                )
            ):
                raise
            rejected["unprintable"] += 1
            continue
        assert entry["family"] == a.group and entry["title"] == a.head
        group.append(
            dict(
                title=entry["title"],
                family=a.group,
                captioned=entry["images"]["clear"],
                rank=key,
                rows=entry["rows"],
            )
        )
        titles.add(c.identity(a.head))
        families.add(a.group)
        shapes.update(entry["rows"])
    census.update(
        eligible_selected=len(group),
        checked=sum(rejected.values()) + len(group),
        rejected=dict(rejected),
    )
    return group, census


def style(ordinal, lang, reverse):
    value = int(s.rank(f"damage/{ordinal}/{lang}/{int(reverse)}")[:12], 16)
    return bool(value & 1), 1 + (value // 2) % 31


def verify_forms():
    test = [q for v in (questions.EN, questions.ZH) for pair in v for q in pair]
    assert len(test) == len(set(test)) == 64
    fit = {q for lang in ("en", "zh") for forms in frames.pools(lang) for q in forms}
    assert not set(test) & fit
    for text in test:
        assert text.count("@") == 1 and all(
            ink.supported(text, style) for style in (False, True)
        )


def enrollment(book, earlier, folder):
    verify_forms()
    left, census = present(book, earlier)
    covered = set(m.titles(book))
    assert len(covered) == 12328 and all(x["title"] in covered for x in left)
    blocked = {x["title"] for x in earlier}
    skip = covered | blocked
    right = sorted((s.rank("missing/" + t), t) for t in basic() if t not in skip)
    assert len(right) >= len(left)
    seen = {c.identity(x["wording"]) for x in earlier}
    fixed = {x["title"] for x in left}
    banned = fixed | blocked | {t for _, t in right[: len(left)]}
    assert len(banned) == len(blocked) + 2 * len(left)
    photos = set()
    raw_ledger = []
    keys = []
    styles = Counter()
    sizes = Counter()
    with ZipFile(folder / "requests.zip", "x") as z:
        for j, (a, (order, b)) in enumerate(zip(left, right[: len(left)], strict=True)):
            tag = j % 16
            assert a["title"] != b
            missing = dict(title=b, rank=order, family=None, rows=None, captioned=None)
            for lang, groups in (("en", questions.EN), ("zh", questions.ZH)):
                for rev, query in enumerate(groups[tag]):
                    serif, damage = style(j, lang, rev)
                    styles[str(serif)] += 1
                    layouts = []
                    for available, r in ((True, a), (False, missing)):
                        line = query.replace("@", r["title"])
                        assert c.identity(line) not in seen
                        im = ink.snapshot(line, serif=serif, damage=damage)
                        spot_ink.sample(im)
                        rgb = ink.visual_hash(im)
                        assert rgb not in photos
                        photos.add(rgb)
                        layouts.append(im.size)
                        raw = png(im)
                        sha = c.digest(raw)
                        key = s.rank("photo/" + sha)
                        z.writestr(ZipInfo(sha + ".png"), raw)
                        keys.append(dict(id=key, rgb=rgb, png=sha))
                        raw_ledger.append(
                            dict(
                                id=key,
                                ordinal=j,
                                present=available,
                                form=tag,
                                wording=line,
                                language=lang,
                                reverse=bool(rev),
                                serif=serif,
                                damage=damage,
                                **r,
                            )
                        )
                    sizes[str(layouts[0] == layouts[1])] += 1
    keys.sort(key=lambda r: r["id"])
    files = {
        "source.jsonl.gz": c.rows(folder / "source.jsonl.gz", keys),
        "references.jsonl.gz": c.rows(folder / "references.jsonl.gz", raw_ledger),
        "excluded.json": c.save(folder / "excluded.json", sorted(banned)),
        "requests.zip": c.sha(folder / "requests.zip"),
    }
    return dict(
        files=files,
        pairs=len(left),
        qualified=len(left) >= 64,
        questions=len(keys),
        excluded=len(banned),
        earlier=len(blocked),
        paired_size=sizes,
        serif_pairs=styles,
        missing_candidates=len(right),
        headings=len(covered),
        census=census,
    )


def main(plan, proof):
    start = s.begin("sources")
    assert (plan, proof) == (s.PLAN, s.PROOF) and not s.FRAMES.exists()
    prior_meta, earlier = existing()
    bindings = prior_meta["bindings"] | c.pins(
        [
            s.A / "protocol.md",
            s.path("proof"),
            "research/formal/VisibleSubject.lean",
            s.R / "study.py",
            s.R / "__init__.py",
            s.R / "sources.py",
            s.R / "questions.py",
            s.R / "frames.py",
            prior.path("sources"),
            c.M / "spot_ink.py",
        ]
    )
    assert bindings[str(prior.path("sources"))] == s.PRIOR
    s.W.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=s.W) as tmp, v.library() as book:
        base = Path(tmp)
        details = enrollment(book, earlier, base)
        c.verify(bindings)
        base.rename(s.FRAMES)
    print(details, flush=True)
    s.publish("sources", start, bindings, **details)


if __name__ == "__main__":
    main(*sys.argv[1:])
