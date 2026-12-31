"""Project one masked reference at a time from unchanged Chinese source pages."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import sys

from equisymbol import number_places as g
from research.reading_quantities import course as old, data as a, study as base
from research.variable_questions import data as u, panel, study as before
from . import study as s
from .study import c


def slots(page):
    # The copied number has to be unambiguous both in value and in ink.
    points = list(g.scan(g.spelling(page)))
    if not 2 <= len(points) <= g.MAXIMUM:
        return
    counts = Counter(p.value for p in points)
    start = 0
    for edge in (*a.CLAUSE.finditer(page), None):
        end = edge.start() if edge is not None else len(page)
        clause = page[start:end]
        candidates = [
            (j, x) for j, x in enumerate(points) if x.start < end and x.stop > start
        ]
        if len(candidates) == 1 and len(clause) <= 96:
            j, x = candidates[0]
            if (
                start <= x.start < x.stop <= end
                and counts[x.value] == 1
                and g.SPELLED.fullmatch(page[x.start : x.stop])
                and sum("\u3400" <= v <= "\u9fff" for v in clause) >= 2
            ):
                left, right = page[start : x.start], page[x.stop : end]
                yield (
                    (j, x),
                    tuple((left + k + right).strip() + "？" for k in ("多少", "几")),
                )
        if edge is not None:
            start = edge.end()


def choose(page, query):
    for p, q in combinations(slots(page), 2):
        strings = [a.patterns(r)[1] for r in [query, *p[1], *q[1]]]
        if len(set(strings)) == 5:
            return p, q


def candidates():
    seen = set()
    available = {}
    counts = Counter()
    with a.TRAIN.open("rb") as fp:
        for line, raw in enumerate(fp):
            counts["rows"] += 1
            item = json.loads(raw)
            text = item["original_text"]
            fields = a.split(text)
            if fields is None:
                continue
            page, query = fields
            if not (1 <= len(page) <= 320) or any(
                x.isspace() and x != " " for x in text
            ):
                continue
            group = a.patterns(page)[1].hex()
            if group in seen:
                continue
            seen.add(group)
            slot = choose(page, query)
            if slot:
                available[group] = (line, page, slot)
    ordered = sorted(
        available, key=lambda k: sha256(("return-value/" + k).encode()).hexdigest()
    )
    chosen = set(ordered[:12288])
    counts.update(unique=len(seen), eligible=len(ordered), selected=len(chosen))
    lessons = []
    for k in ordered[:12288]:
        i, page, probes = available[k]
        points = list(g.scan(g.spelling(page)))
        for mask in range(2):
            for (j, x), questions in probes:
                label = (g.READ, j, x.value, x.value)
                assert points[j] == x and sum(v.value == x.value for v in points) == 1
                req = dict(
                    passage=page,
                    question=questions[mask],
                    index=i,
                    key=k,
                    id=f"ape-reader-{i}-{mask}-{j}",
                    sites=[],
                    absent=True,
                    language="zh",
                    collection="Ape210K",
                )
                lessons.append((req, points, label))
    assert len(lessons) == 4 * len(chosen) and len(chosen) > 0
    return lessons, chosen, dict(counts)


def paired(seen):
    pages = defaultdict(list)
    with (before.W / "ano_data.json").open("rb") as f:
        rows = json.load(f)
    for i, row in enumerate(rows):
        z = u.variant(row, seen, i)
        if not isinstance(z, str):
            pages[z[0]["passage"]].append(z)
    pool = {}
    for rows in pages.values():
        pair = u.choose(rows)
        if pair:
            pool.setdefault(pair[0][0]["group"], pair)
    return sorted(
        pool.items(),
        key=lambda x: sha256(("variable-questions/" + x[0]).encode()).hexdigest(),
    )


def remaining(chosen):
    d = before.read("panel", s.PANEL)
    for f in d["files"]:
        before.file(d, f)
    seen = u.seen()
    _, counts = u.math(seen)
    assert counts == d["coverage"]["transfer"]
    pairs = paired(seen)
    assert len(pairs) == d["coverage"]["switch"]["patterns"] == 2150
    previous = [r for r in before.rows(d, "inputs.gz") if r["corpus"] == "switch"]
    assert len(previous) == 768
    records = [e[0] for _, p in pairs[:384] for e in p]
    for v, r in zip(previous, records, strict=True):
        assert (v["id"], v["from_id"]) == (f"switch-{r['index']}", r["id"])
        assert all(v[k] == r[k] for k in ("passage", "question", "group"))
    sets = defaultdict(list)
    overlap = 0
    for group, pair in pairs[384:]:
        if group in chosen:
            overlap += 1
            continue
        cat = u.pair_type(*(t[2][0] for t in pair))
        sets[cat].append(pair)
    counts = {k: len(sets[k]) for k in s.GROUPS}
    selected = [pair for k in s.GROUPS for pair in sets[k][:192]]
    assert not ({k for k, _ in pairs[:384]} | chosen) & {
        p[0][0]["group"] for p in selected
    }
    assert sum(counts.values()) + overlap + 384 == len(pairs)
    report = dict(
        patterns=len(pairs),
        previous=384,
        overlap=overlap,
        remaining=counts,
        selected={k: min(v, 192) for k, v in counts.items()},
    )
    return selected, report


def main(plan):
    assert s.PLAN == plan
    tick, b = s.begin(
        "course",
        *old.history.dependencies(),
        *old.panel.dependencies(),
        c.check(old.history.s.path("course"), s.REPLAY),
        c.check(base.path("course"), s.CU),
        c.check(base.path("check"), s.CHECK),
        c.check(before.path("panel"), s.PANEL),
        c.check(before.path("check"), s.VUCHECK),
        panel.reserve.printer("zh", "serif").path,
        "research/two_questions/emit.py",
        "research/reading_confirmation/reserve.py",
        "research/answer_transfer/printer.py",
    )
    assert (
        base.read("check", s.CHECK)["verified"]
        and before.read("check", s.VUCHECK)["verified"]
    )
    original = base.read("course", s.CU)
    sources = a.files()
    assert original["raw"] == sources
    external = u.sources()
    probes, groups, training = candidates()
    print(training, flush=True)
    choices, counts = remaining(groups)
    print(counts, flush=True)
    ok = min(counts["selected"].values()) >= 64
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp)
        details = panel.source([], choices, root)
        folder = root / "train"
        folder.mkdir()
        compiled = old.compile_training(probes, folder)
        c.rows(folder / "probes.gz", (dict(r, label=t) for r, _, t in probes))
        files = {
            str(f.relative_to(root)): c.sha(f) for f in root.rglob("*") if f.is_file()
        }
        assert not any((s.W / f.name).exists() for f in root.iterdir())
        for f in root.iterdir():
            os.rename(f, s.W / f.name)
    s.finish(
        "course",
        tick,
        b,
        verified=True,
        assets=sources,
        external=external,
        files=files,
        qualification=ok,
        details=details,
        compiled=compiled,
        coverage=dict(train=training, test=counts),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
