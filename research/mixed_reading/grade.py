"""Grade independently stopped answers after all ten releases are sealed."""

from collections import defaultdict, Counter
from statistics import median
import re
import sys
import numpy as np
from . import sources as s, seal as z
from .sources import c, E, W, R

SEED = 1200384
DRAWS = 10000
OUTCOMES = ("exact", "initial", "complete", "format")


def items(pin):
    # Keep the only call that names the answer column behind the joint guard.
    bundle, entries, arms = z.sealed(pin)
    meta = s.verified("sources", bundle["src"])
    choices = {}
    for subject, rows in s.subjects(meta["source"], fields=["id", "answer"]):
        for row in rows:
            assert row["id"] not in choices
            choices[row["id"]] = row["answer"]
    for i, r in enumerate(entries):
        answer = choices[r["id"]]
        assert len(answer) == 1 and "A" <= answer < chr(65 + r["n"])
        yield dict(
            id=r["id"],
            subject=r["subject"],
            group=r["question"],
            n=r["n"],
            pictures=len(r["slots"]),
            pictured_options=r["options_pictured"],
            moved=bool(
                arms["predict"]["inline"][i].get("proof", {}).get("ids")
                != arms["predict"]["front"][i].get("proof", {}).get("ids")
            ),
            outcomes={
                name: {
                    method: grade(x[i], answer, r["n"]) for method, x in table.items()
                }
                for name, table in arms.items()
            },
        )


def grade(row, letter, count):
    data = row.get("record") or {}
    text = (data.get("text") or "").strip()
    complete = bool(data.get("valid"))
    return dict(
        exact=complete and text == letter,
        initial=complete and bool(re.match(letter + r"\b", text)),
        complete=complete,
        format=complete and len(text) == 1 and "A" <= text < chr(65 + count),
        cap=data.get("stop") == "cap",
        empty=not bool(text),
        glyphs=data.get("size", 0),
        emitted=row["status"] == "emitted",
        decisions=len(data.get("feedback", ())),
        view=row.get("view"),
        times={k: v for k, v in row.items() if k.endswith("_s")},
    )


def timing(rows, key):
    x = [float(r["times"][key]) for r in rows if key in r["times"]]
    if not x:
        return None
    return dict(
        n=len(x),
        total=sum(x),
        first=x[0],
        mean=sum(x) / len(x),
        median=median(x),
        p95=float(np.percentile(x, 95)),
    )


def tally(rows):
    return {
        k: sum(x[k] for x in rows)
        for k in (*OUTCOMES, "cap", "empty", "decisions", "glyphs", "emitted")
    }


def comparisons(groups, targets):
    """Resample unique questions and retain every member, including failures."""
    indexes = {}
    ids = [indexes.setdefault(q, len(indexes)) for q in groups]
    g = len(indexes)
    if not g:
        raise ValueError("No complete evaluation")
    mass = np.bincount(ids)
    weights = np.column_stack([np.bincount(ids, weights=t) for t in targets])
    rng = np.random.default_rng(SEED)
    # Each sample of clusters can have a different number of items.
    replicates = []
    for start in range(0, DRAWS, 250):
        sample = rng.integers(0, g, (min(250, DRAWS - start), g))
        denominator = mass[sample].sum(axis=1)
        replicates.append(weights[sample].sum(axis=1) / denominator[:, None])
    bounds = np.percentile(np.concatenate(replicates), [2.5, 97.5], axis=0)
    return [
        dict(
            mean=float(np.mean(t)),
            lower=float(lo),
            upper=float(hi),
            wins=t.count(1),
            losses=t.count(-1),
            ties=t.count(0),
            groups=g,
        )
        for t, (lo, hi) in zip(targets, bounds.T, strict=True)
    ]


def difference(rows, arm):
    pairs = {}
    for alt in s.METHODS:
        if alt == "inline":
            continue
        for measure in ("exact", "initial"):
            pairs[f"inline-{alt}/{measure}"] = [
                int(e["outcomes"][arm]["inline"][measure])
                - int(e["outcomes"][arm][alt][measure])
                for e in rows
            ]
    metrics = comparisons([e["group"] for e in rows], list(pairs.values()))
    return dict(zip(pairs, metrics, strict=True))


def summary(rows):
    report = {}
    for a in s.READERS:
        totals = {}
        speed = {}
        split = defaultdict(list)
        for x in rows:
            for k in (
                x["subject"],
                "one" if x["pictures"] == 1 else "several",
                "changed_order" if x["moved"] else "same_order",
                "pictured_options" if x["pictured_options"] else "text_options",
            ):
                split[k].append(x)
        details = {}
        for key, part in split.items():
            details[key] = dict(
                n=len(part),
                metrics={
                    v: tally([r["outcomes"][a][v] for r in part]) for v in s.METHODS
                },
            )
        for v in s.METHODS:
            q = [r["outcomes"][a][v] for r in rows]
            totals[v] = tally(q)
            elapsed = {
                k: timing(q, k)
                for k in (
                    "wall_s",
                    "first_s",
                    "read_s",
                    "model_s",
                    "projection_s",
                    "generation_s",
                )
            }
            views = [e["view"] for e in q if e["view"] is not None]
            speed[v] = dict(
                positions=sum(d["positions"] for d in views),
                picture_positions=sum(sum(d["pictures"]) for d in views),
                routes=Counter(d["route"] for d in views),
                elapsed=elapsed,
            )
        paired = difference(rows, a)
        check = {
            v: paired[f"inline-{v}/exact"]["lower"] > 0
            for v in s.METHODS
            if v != "inline"
        }
        criteria = dict(
            checks=check,
            mixed=all(check[v] for v in ("compact", "large", "donor")),
            location=check["front"],
        )
        report[a] = dict(
            metrics=totals,
            speed=speed,
            by_group=details,
            paired=paired,
            decision=criteria,
        )
    return report


def score(pin):
    t = c.start()
    destination = s.fresh("result")
    bundle = s.verified("freeze", pin)
    rows = list(items(pin))
    results = summary(rows)
    ledger = c.rows(W / "scores.jsonl.gz", rows)
    assert list(c.consume(W / "scores.jsonl.gz", ledger)) == rows
    bindings = {
        str(E / "freeze.json"): pin,
        **c.pins([R / "grade.py"]),
        **bundle["bindings"],
    }
    c.verify(bindings)
    for name, table in results.items():
        print(
            name,
            table["decision"],
            {k: u["exact"] for k, u in table["metrics"].items()},
        )
    print(
        c.save(
            destination,
            dict(
                bindings=bindings,
                n=len(rows),
                ledger=ledger,
                freeze=pin,
                results=results,
                seed=SEED,
                replicates=DRAWS,
                candidate=results["predict"]["decision"]["mixed"],
                deployed=False,
                cost=c.cost(t),
            ),
        )
    )


if __name__ == "__main__":
    score(*sys.argv[1:])
