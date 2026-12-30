"""Exclude earlier panels and separate training groups before fitting."""

from collections import Counter
import sys
import json
import numpy as np
from research.linked_support import source as past, study as linked
from research.visual_evidence import project, sources as data
from research.visual_support import course
from . import study as s
from .study import c

SOURCES = "source.jsonl.gz"
TRAIN = "split.npz"
POOL = c.HOME / "paired-support/groups.npz"
INDEX = c.BASE / "paired-support/roster.json"
docs, previous, screen = past.docs, past.previous, past.screen


def eligible():
    verified = c.read(INDEX, s.ROSTER)
    c.verify(verified["bindings"])
    with np.load(
        c.check(POOL, verified["files"][POOL.name]), allow_pickle=False
    ) as src:
        items = src["kept"]
        items = items[src["language"][items] == 0]
        assert len(items) == 43934 and len(np.unique(items)) == len(items)
        group = src["group"][items]
        absent = src["absence"][items]
        assert len(np.unique(group)) == 10803 and absent.sum() == 27448
    population = c.read(data.OUT, course.POP)
    reserved = np.array(
        [int(c.digest("checking/1/" + str(int(g))), 16) % 5 == 0 for g in group]
    )
    assert set(group[reserved]).isdisjoint(group[~reserved])
    training = {"items": items, "group": group, "absent": absent, "reserved": reserved}
    pages = set()
    prompts = set()
    count = 0
    wanted = dict(zip(items.tolist(), absent.tolist(), strict=True))
    raw = {}
    for i, row in enumerate(project.rows("train", population)):
        if i in wanted:
            assert row["language"] == "en" and int(row["absent"]) == wanted[i]
            left = screen.norm(row["passage"])
            pages.add(left)
            prompts.add(screen.norm(row["question"]))
            raw[i] = c.digest(row["passage"])
            count += 1
    assert count == len(items)
    assert (
        len({(group[k], raw[int(i)]) for k, i in enumerate(items)})
        == len(set(raw.values()))
        == 10803
    )
    return training, pages, prompts


def stress(data, pages, queries):
    picks = {}
    for i, item in enumerate(data):
        for j, passage in enumerate(item["paragraphs"]):
            text = docs.preserve(passage["context"])
            found = {}
            for x in passage["qas"]:
                if (x["is_impossible"] and not x["answers"]) or (
                    not x["is_impossible"] and x["answers"]
                ):
                    found.setdefault(not x["is_impossible"], x)
            if len(found) != 2:
                continue
            pair = list(found.values())
            prompts = [docs.preserve(q["question"]) for q in pair]
            normalized = set(map(screen.norm, prompts))
            if (
                not screen.norm(text)
                or len(text) > 1200
                or len(normalized) != 2
                or "" in normalized
                or max(map(len, prompts)) > 240
            ):
                continue
            rank = c.digest(f"linked/support/v1/{i}/{j}")
            key = screen.norm(text)
            if key in pages or normalized & queries:
                continue
            if key in picks and picks[key]["rank"] < rank:
                continue
            picks[key] = dict(
                id=c.digest(text),
                corpus="squad",
                document=i,
                paragraph=j,
                cluster=f"squad-{i}",
                rank=rank,
                passage=text,
                questions=prompts,
                identifiers=[c.digest(q["id"]) for q in pair],
            )
    titles = Counter()
    for r in sorted(picks.values(), key=lambda r: r["rank"]):
        topic = r["document"]
        if titles[topic] >= 12:
            continue
        titles[topic] += 1
        yield r


def roster(pages, queries):
    stats = {k: Counter() for k in docs.COLLECTIONS}
    pool = list(docs.eligible(stats))
    prior = linked.read("source", s.EARLIER)
    previous_cases = list(linked.rows(prior, past.SOURCES))
    old = past.prior() + [r for r in previous_cases if r["corpus"] != "squad"]
    assert len(old) == 576 and len(previous_cases) == 332
    excluded = docs.exclusions(pool)
    forbid = {
        k
        for k, row in enumerate(pool)
        if screen.norm(row["passage"]) in pages
        or {screen.norm(q) for q in row["questions"]} & queries
    }
    excluded["current_training"] = (len(pages), forbid, set())
    rows, cut = previous.choose(pool, old, excluded, stats)
    assert len(rows) == 192 and all(r["selected"] == 96 for r in stats.values())
    dev = json.loads(c.check(s.SQUAD, s.DEV).read_bytes())["data"]
    prevent = old + [r for r in previous_cases if r["corpus"] == "squad"] + rows
    pages.update(screen.norm(r["passage"]) for r in prevent)
    queries.update(screen.norm(q) for r in prevent for q in r["questions"])
    picked = list(stress(dev, pages, queries))
    assert len(picked) >= 100 and len({r["cluster"] for r in picked}) >= 24
    for j, r in enumerate(picked, len(rows)):
        r["ordinal"] = j
    rows.extend(picked)
    assert len({r["id"] for r in rows}) == len(rows)
    return rows, stats, {k: v[0] for k, v in cut.items()}


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin(
        "source",
        s.R / "source.py",
        s.GP / "select.py",
        "research/stream_camera/select.py",
        "research/linked_support/source.py",
        "research/two_questions/reserve.py",
        "research/visual_evidence/project.py",
        *docs.paths(),
        c.check(s.SQUAD, s.DEV),
        c.check(INDEX, s.ROSTER),
        c.check(linked.path("source"), s.EARLIER),
        c.check(course.SUMMARY, s.COURSE),
    )
    training, pages, questions = eligible()
    counts = {}
    for name, keep in (
        ("fit", ~training["reserved"]),
        ("calibrate", training["reserved"]),
    ):
        counts[name] = dict(
            n=int(keep.sum()),
            groups=int(len(set(training["group"][keep]))),
            absent=int(training["absent"][keep].sum()),
        )
    rows, stats, screened = roster(pages, questions)
    cases = [
        {k: v for k, v in x.items() if k not in ("passage", "questions")}
        | dict(prompts=list(map(c.digest, x["questions"])))
        for x in rows
    ]
    assert [v["ordinal"] for v in cases] == list(range(len(cases)))
    files = {
        SOURCES: c.rows(s.W / SOURCES, rows),
        TRAIN: c.install(s.W / TRAIN, lambda f: np.savez_compressed(f, **training)),
    }
    assert rows == list(c.consume(s.W / SOURCES, files[SOURCES]))
    s.finish(
        "source",
        t,
        b,
        cases=cases,
        training=counts,
        pages=len(rows),
        stats=stats,
        screened=screened,
        files=files,
        stress=len(rows) - 192,
        stress_titles=len({r["cluster"] for r in rows[192:]}),
    )


if __name__ == "__main__":
    main(sys.argv[1])
