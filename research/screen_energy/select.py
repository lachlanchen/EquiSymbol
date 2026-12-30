"""Reserve new questions and paragraphs with an explicit reused-title stratum."""

from collections import Counter
import sys
from research.stream_camera import select as previous, study as earlier
from research.two_questions import reserve as screen
from . import study as s
from .study import c

SOURCES = previous.SOURCES


def rank(v):
    return c.digest(f"screen-energy/1/{v['corpus']}/{v['document']}/{v['paragraph']}")


def choose(pool, prior, exclude, stats):
    asked = {screen.norm(q) for r in prior for q in r["questions"]}
    previous_keys = {(r["corpus"], r["document"], r["paragraph"]) for r in prior}
    used = {r["cluster"] for r in prior}
    exclude = dict(exclude)
    exclude["earlier"] = screen.overlap(pool, (r["passage"] for r in prior))
    seen = set()
    for i, v in enumerate(pool):
        v["rank"] = rank(v)
        if (v["corpus"], v["document"], v["paragraph"]) in previous_keys or any(
            screen.norm(q) in asked for q in v["questions"]
        ):
            seen.add(i)
    exclude["previous_question_or_id"] = (len(asked), seen, set())
    selected = previous.sample(pool, exclude, stats)
    for k in stats:
        a = [r for r in selected if r["corpus"] == k]
        stats[k]["reused_clusters"] = len({r["cluster"] for r in a} & used)
    return selected, exclude


def history():
    old = earlier.read("source", s.EARLIER)
    return list(earlier.rows(old, previous.SOURCES))


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin(
        "source",
        *previous.paths(),
        s.R / "select.py",
        s.OLD / "study.py",
        c.check(earlier.path("source"), s.EARLIER),
    )
    stats = {k: Counter() for k in previous.COLLECTIONS}
    pool = list(previous.eligible(stats))
    prior = history()
    print("pool", len(pool), flush=True)
    selected, rows = choose(pool, prior, previous.exclusions(pool), stats)
    assert len(selected) > 1 and len({v["id"] for v in selected}) == len(selected)
    assert len({k for v in selected for k in v["identifiers"]}) == len(selected) * 2
    assert not set(v["id"] for v in prior) & set(v["id"] for v in selected)
    addresses = [
        {k: x for k, x in v.items() if k not in ("passage", "questions")}
        | dict(prompts=list(map(c.digest, v["questions"])))
        for v in selected
    ]
    files = {SOURCES: c.rows(s.W / SOURCES, selected)}
    assert selected == list(c.consume(s.W / SOURCES, files[SOURCES]))
    s.finish(
        "source",
        t,
        b,
        pages=len(selected),
        questions=len(selected) * 2,
        stats=stats,
        cases=addresses,
        eligible=all(r["selected"] >= 64 for r in stats.values()),
        screened={k: v[0] for k, v in rows.items()},
        files=files,
        previous=s.EARLIER,
    )


if __name__ == "__main__":
    main(sys.argv[1])
