"""Compare complete layout and wording evidence without another model call."""

from collections import defaultdict, Counter
from decimal import Decimal
import re
import sys
import unicodedata
from zipfile import ZipFile

import numpy as np

from . import closure, learn, evaluate
from .collect import c, s, q, E, C, HELD, TYPED, frames

RESULT = E / "wording.json"
VIEWS = (*q.VIEWS, TYPED, "choice")
NUMBER = re.compile(r"[-+]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")


def grade(group, ref, reply):
    if reply["stop"] not in {"stop", "close"} or reply["text"] is None:
        return False
    answer = reply["text"].strip()
    if group == "science":
        return answer == ref
    if not answer:
        return False
    raw = (
        unicodedata.normalize("NFKC", answer.splitlines()[-1]).replace("−", "-").strip()
    )
    if len(raw) >= 96 or not NUMBER.fullmatch(raw):
        return False
    return Decimal(raw.replace(",", "")) == Decimal(str(ref).replace(",", ""))


def kind(typed, found):
    if typed == found:
        return "identical"
    if "".join(typed.split()) == "".join(found.split()):
        return "spacing"
    if list(filter(str.isdigit, typed)) == list(filter(str.isdigit, found)):
        return "same_digits"
    return "changed_digits"


def compare(expected, pairs):
    names = tuple(pairs)
    confirmed = {m: int(sum(pairs[m])) for m in names}
    if expected["exact"] != confirmed:
        raise ValueError("Both-print scores differ")
    n = len(pairs["choice"])
    rng = np.random.Generator(np.random.PCG64(1200388))
    index = rng.integers(0, n, size=(10000, n))
    for mode in q.VIEWS:
        d = np.asarray(pairs["choice"], float) - np.asarray(pairs[mode], float)
        rec = expected["paired"]["choice-" + mode]
        assert rec["gains"] == int((d > 0).sum()) and rec["losses"] == int(
            (d < 0).sum()
        )
        assert rec["mean"] == float(d.mean())
        assert np.allclose(
            np.quantile(d[index].mean(axis=1), [0.025, 0.975]),
            rec["ci95"],
            rtol=0,
            atol=1e-12,
        )
    return confirmed


def margins(group, entries, scores):
    by_item = defaultdict(list)
    for row in entries:
        by_item[row["id"]].append(row)
    assert all(
        [r["view"] for r in duo] == list(frames.VIEWS) for duo in by_item.values()
    )
    pairs = {
        m: [all(r["success"][m] for r in duo) for duo in by_item.values()]
        for m in VIEWS
    }
    hit = compare(scores["primary"][group]["joint"], pairs)
    hist = defaultdict(Counter)
    for row in entries:
        s = row["success"]
        x = row["turns"]
        values = Counter({"images": 1, **s})
        values["same_prompt"] = int(row["same_prompt"])
        values["same_reply"] = int(row["same_answer"])
        values["same_prompt_and_reply"] = int(row["same_prompt"] and row["same_answer"])
        values["read_fallback"] = int(x["marks"]["effective"] != "marks")
        for a, b in [("marks", "photo"), ("together", "marks")]:
            values[a + "_gains"] = int(s[a] and not s[b])
            values[a + "_losses"] = int(s[b] and not s[a])
        for m, r in x.items():
            values[m + "_input"] = r["prompt"]["n"]
            values[m + "_steps"] = len(r["record"]["feedback"])
            values[m + "_stopped"] = int(r["record"]["valid"])
        for layer in [
            "total",
            row["kind"],
            row["view"],
            row["view"] + "/" + row["kind"],
        ]:
            hist[layer].update(values)
    return dict(both=hit, classes=dict(hist))


def recount(freeze, pin, policy):
    start = c.start()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    c.check(E / "wording.md", policy)
    main = c.read(evaluate.STUDY, pin)
    assert main["freeze"] == freeze
    c.verify(main["bindings"])
    closed = closure.verified(HELD, freeze)
    plan = c.read(learn.ASSIGNMENT, closed["choices"])
    roster = plan["panel"]
    instructions = {x["id"]: x["text"] for x in s.roster(roster, s.TEST)}
    base = c.read(E / "selection.json", roster)
    refs = {
        r["id"]: r["answer"]
        for r in c.consume(s.W / "test.keys.jsonl.gz", base["keys"]["test"])
    }
    assert refs.keys() == instructions.keys()
    decisions = {
        (x["id"], x["view"]): x["selected"]
        for x in c.consume(learn.CHOICES, plan["choices"])
    }
    scores = {
        (r["id"], r["view"]): r for r in c.consume(evaluate.LEDGER, main["scores"])
    }
    camera, images = frames.verified(HELD, closed["camera"])
    responses = {
        m: {
            (r["id"], r["view"]): r
            for r in closure.records(closed, m)
            if r["split"] == s.TEST
        }
        for m in closed["outputs"]
    }
    counted = defaultdict(list)
    with ZipFile(images) as pictures:
        for item in camera:
            if item["split"] != s.TEST:
                continue
            key = (k, v) = (item["id"], item["view"])
            group = item["group"]
            _, guess = frames.recover(pictures, item)
            actual = guess.spelling() if guess else ""
            observed = {
                m: bank[(k, TYPED) if m == TYPED else key]
                for m, bank in responses.items()
            }
            observed["choice"] = observed[decisions[key]]
            hit = {m: grade(group, refs[k], t["record"]) for m, t in observed.items()}
            assert scores[key]["frame"] == item["frame"]
            for m, ok in hit.items():
                row = scores[key]["scores"][m]
                assert (
                    ok == row["hit"] and row["hash"] == observed[m]["record"]["visible"]
                )
            x, y = observed["marks"], observed[TYPED]
            counted[group].append(
                dict(
                    id=k,
                    view=v,
                    success=hit,
                    turns=observed,
                    kind=kind(instructions[k], actual),
                    same_prompt=x["prompt"] == y["prompt"],
                    same_answer=all(
                        x[f] == y[f] for f in ["marks", "packet", "record"]
                    ),
                )
            )
    assert sum(map(len, counted.values())) == len(refs) * 2 == 1536
    by_group = {g: margins(g, counted[g], main) for g in s.GROUPS}
    print(
        c.save(
            RESULT,
            dict(
                main=pin,
                protocol=policy,
                source=c.sha(C / "wording.py"),
                freeze=freeze,
                groups=by_group,
                images=len(refs) * 2,
                attempts=sum(len(b) for b in responses.values()),
                cost=c.cost(start),
            ),
        )
    )


if __name__ == "__main__":
    recount(*sys.argv[1:])
