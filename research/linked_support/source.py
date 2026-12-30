"""New sequences of questions. Keep all words and reference addresses local."""

from collections import Counter
from itertools import islice
import json
import sys

from research.screen_energy import select as previous, study as old
from research.stream_camera import select as docs
from research.two_questions import reserve as screen
from . import study as s
from .study import c

SOURCES = "source.jsonl.gz"


def stress(data):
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
        if titles[topic] >= 4:
            continue
        titles[topic] += 1
        yield r


def prior():
    result = old.read("result", old.read("check", s.CHECK)["result"])
    render = old.read("render", old.read("closure", result["closure"])["render"])
    first = previous.history()
    second = list(old.rows(old.read("source", render["source"]), previous.SOURCES))
    assert len(first) == len(second) == 192
    return first + second


def roster():
    stats = {k: Counter() for k in docs.COLLECTIONS}
    pool = list(docs.eligible(stats))
    past = prior()
    rows, excluded = previous.choose(pool, past, docs.exclusions(pool), stats)
    assert len(rows) == 192
    assert not {x["id"] for x in rows} & {x["id"] for x in past}
    assert not {screen.norm(q) for x in rows for q in x["questions"]} & {
        screen.norm(q) for x in past for q in x["questions"]
    }
    for k in stats:
        assert stats[k]["selected"] == 96
    dev = json.loads(c.check(s.SQUAD, s.DEV).read_bytes())["data"]
    assert len({d["title"] for d in dev}) == len(dev)
    more = list(islice(stress(dev), 192))
    assert 1 <= len(more) <= 192
    for j, row in enumerate(more, len(rows)):
        row["ordinal"] = j
    rows.extend(more)
    return rows, stats, {k: v[0] for k, v in excluded.items()}


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin(
        "source",
        s.R / "source.py",
        s.GP / "select.py",
        "research/stream_camera/select.py",
        *docs.paths(),
        c.check(s.SQUAD, s.DEV),
    )
    rows, stats, screened = roster()
    cases = [
        {k: v for k, v in x.items() if k not in ("passage", "questions")}
        | dict(prompts=list(map(c.digest, x["questions"])))
        for x in rows
    ]
    assert [v["ordinal"] for v in cases] == list(range(len(cases)))
    files = {SOURCES: c.rows(s.W / SOURCES, rows)}
    assert rows == list(c.consume(s.W / SOURCES, files[SOURCES]))
    s.finish(
        "source",
        t,
        b,
        cases=cases,
        pages=len(rows),
        stats=stats,
        screened=screened,
        files=files,
        stress=len(rows) - 192,
        stress_titles=len({r["cluster"] for r in rows[192:]}),
    )


if __name__ == "__main__":
    main(sys.argv[1])
