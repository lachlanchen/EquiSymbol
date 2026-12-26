"""Make follow-up questions directly from the read-back packets. Do not open gold spans."""

from collections import Counter
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

from equisymbol.visual_dialogue import answer_extent as a
from research.visual_dialogue import common as c, prepare
from research.twin_print.seal import readable
from . import project as p, first, study as s

PAPER = s.W / "second"
TABLE = "results.jsonl.gz"
SECOND = "visits.jsonl.gz"
STORE = "pictures"


def response(t, r, out, mode, run):
    i = t["row"]
    steps = len(r["record"]["feedback"])
    assert 1 <= steps <= 128
    return dict(
        {
            k: t[k]
            for k in (
                "id",
                "panel",
                "article",
                "question",
                "layout",
                "condition",
                "source",
                "shown",
            )
        },
        mode=mode,
        row=i,
        steps=steps,
        images=r["images"],
        packet=r["packet"],
        marks=r["marks"],
        clear=readable(out.text, out),
        answer=out.text,
        stop=out.stop,
        size=r["record"]["size"],
        seconds=run["parts"][i // first.PART]["batch_s"][i % first.PART],
    )


def first_records(spec, data):
    run = spec["output"]
    assert run["stamp"] == first.stamp("initial", spec["bindings"])
    with p.source(data) as org:
        for t, (r, ans) in zip(org.turns, first.walk(org, "initial", run), strict=True):
            x = response(t, r, ans, "initial", run)
            assert x["images"] == [t["shown"]]
            yield t, x, ans.displayed.ink


def follow(rows, pages, drafts, tokenizer):
    links = {p.key(t): i for i, t in enumerate(rows)}
    assert len(rows) == len(links) == len(pages) == len(drafts)
    for i, (item, base) in enumerate(zip(rows, pages, strict=True)):
        assert item["row"] == i and base["rgb"] == item["shown"]
        other = links[p.key(item, True)]
        turns = []
        for donor in (None, i, other):
            stack = [base] if donor is None else [base, drafts[donor]]
            request = tokenizer.turn([None] * len(stack) + [a.WHOLE], stack)
            assert len(request["ids"]) <= 3072
            turns.append(request)
        yield dict(
            {k: v for k, v in item.items() if k not in ("variants",)},
            donor=other,
            bare=turns[0],
            own=turns[1],
            exchanged=turns[2],
        )


def held(meta):
    return list(c.consume(PAPER / TABLE, meta["files"][TABLE]))


def visits(meta):
    return list(c.consume(PAPER / SECOND, meta["files"][SECOND]))


def main(pin):
    tick = s.begin("reentry")
    spec = s.read("first", pin)
    data = s.read("data", spec["data"])
    b = spec["bindings"] | s.bind(
        s.R / "reenter.py", s.path("first"), "research/twin_print/seal.py"
    )
    _, old = p.flow.restore(data["earlier"])
    old = {r["row"]: r for r in old if r["arm"] == "plane" and r["version"] == "flow"}
    assert len(old) == 384
    if PAPER.exists():
        raise FileExistsError(PAPER)
    rows = []
    results = []
    pages = []
    drafts = []
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp) / "second"
        root.mkdir()
        with (root / STORE).open("xb") as fp:
            bank = prepare.Store(p.processor(), fp)
            for t, r, ink in first_records(spec, data):
                if r["panel"] == "reserved":
                    saved = old[t["row"] - s.FITTING]
                    assert r["marks"] == saved["raw"] and r["packet"] == saved["packet"]
                    assert all(
                        saved[k] == r[k]
                        for k in (
                            "layout",
                            "article",
                            "question",
                            "steps",
                            "stop",
                            "images",
                            "answer",
                        )
                    )
                rows.append(t)
                results.append(r)
                pages.append(t["variants"]["intact"]["planes"][0])
                drafts.append(bank.plane(a.visible(ink), a.DRAFT))
        turns = list(follow(rows, pages, drafts, bank))
        assert len(results) == len(turns) == s.N
        shared = Counter(t["panel"] for t in turns if t["own"] == t["exchanged"])
        costs = Counter()
        for t in turns:
            costs[t["panel"] + "-page"] += t["bare"]["planes"][0]["n"]
            costs[t["panel"] + "-seed"] += t["own"]["planes"][1]["n"]
        files = {
            STORE: c.sha(root / STORE),
            TABLE: c.rows(root / TABLE, results),
            SECOND: c.rows(root / SECOND, turns),
        }
        root.rename(PAPER)
    s.publish(
        "reentry",
        tick,
        b,
        first=pin,
        data=spec["data"],
        files=files,
        count=len(rows),
        positions=costs,
        earlier_exact=len(old),
        identical_bands=shared,
        stop=Counter(r["stop"] for r in results),
        distinct=len(bank.catalog),
    )


class Second:
    """Keep one copy of the shared page. Dispatch each picture to its own archive."""

    def __init__(self, data, meta):
        self.pages = p.Pages(p.BANK, data["files"]["surfaces"], "surfaces")
        self.drafts = p.Pages(PAPER, meta["files"][STORE], STORE)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pages.close()
        self.drafts.close()

    def prompt(self, r):
        from equisymbol.visual_dialogue import prompt

        values = []
        if not 1 <= len(r["planes"]) <= 2:
            raise ValueError("Unexpected frame count")
        for plane, cache in zip(r["planes"], (self.pages, self.drafts)):
            x = cache._load(plane["offset"], plane["size"])
            view = prompt.Plane(x, tuple(plane["grid"]))
            if x.shape != (4 * view.length, 1536) or view.length != plane["n"]:
                raise ArithmeticError("Page dimensions changed")
            values.append(view)
        return prompt.Prompt(tuple(r["ids"]), tuple(values))


if __name__ == "__main__":
    main(*sys.argv[1:])
