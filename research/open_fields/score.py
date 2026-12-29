"""Evaluate location, exactness and absence after the joint release."""

from collections import Counter, defaultdict
from itertools import product
import sys
import numpy as np

from research.printed_fields import grade as earlier, reserve
from . import study as h
from .study import c, base as f
from equisymbol.document_eye import field_station

TABLE = "credit.gz"
SEED = 512131


def load(pin):
    joint = h.get("seal", pin)
    assert joint["checked"] and joint["counts"]["decisions"] > 0
    issued = h.get("responses", joint["responses"])
    panel = h.get("sources", joint["sources"])
    assert issued["sources"] == joint["sources"] and issued["check"] == h.CHECK
    assert joint["counts"]["decisions"] == issued["delivered"] == 3 * panel["questions"]
    h.private(issued, h.PIXELS)
    h.private(panel, h.PICTURES)
    results = h.rows(issued, h.ANSWERS)
    inputs = h.rows(panel, h.QUESTIONS)
    assert [v["q"] for v in results] == inputs
    assert len(inputs) == panel["questions"]
    return panel, results, h.rows(panel, h.KEY)


def sizes():
    active, idx, state = field_station.records(h.CHECK)
    assert all(active["entry"].values()) and active["date"]
    return {
        k: [
            item["size"]
            for item in field_station.d.Directory.load(
                field_station.PRIVATE / (k + ".eqfields"),
                idx["files"][k + ".eqfields"],
                item["pdf"],
                state,
            ).details
        ]
        for k, item in idx["books"].items()
    }


def response(answer, ref, size, task):
    has = answer["entry"] is not None
    real = ref["group"] == "real"
    tag = (answer["output"] or {}).get("tag")
    value = tag["text"] if tag else None
    if not real:
        return dict(
            returned=has, success=not has, complete=answer["stop"] == "complete"
        )
    hit = earlier.native_stats({**answer, "value": value}, ref, size, task == "date")
    return dict(
        returned=has,
        success=hit["grounded" if task == "date" else "head"],
        complete=hit["complete"],
        page=hit["page"],
        head=hit["head"],
        **(dict(exact=hit["answer"], mark=hit["label"]) if task == "date" else {}),
    )


def grade(source, answers, labels, dims):
    records = []
    for i, (output, r) in enumerate(zip(answers, labels, strict=True)):
        q = output["q"]
        k, task = q["book"], q["task"]
        assert q["id"] == r["id"] == i and k == r["key"]
        assert r["face"] in h.FORM and r["group"] in h.GROUP
        assert q["picture"] == c.digest(
            reserve.png(reserve.render(r["text"], r["damage"]))
        )
        sid = r["page"]
        values = {
            m: response(a, r, dims[k][sid - 1], task)
            for m, a in output["answers"].items()
        }
        records.append(
            dict(
                id=i,
                book=k,
                task=task,
                face=r["face"],
                slot=r["slot"],
                group=r["group"],
                page=sid,
                arms=values,
                variant=r["variant"],
                seconds={m: a["elapsed"] for m, a in output["answers"].items()},
            )
        )
    assert len(records) == source["questions"]
    return records


def comparison(a, b, rng):
    delta = a.mean(1) - b.mean(1)
    scores = delta[rng].mean(1)
    return dict(
        difference=float(delta.mean()),
        lower=float(np.quantile(scores, 0.025)),
        upper=float(np.quantile(scores, 0.975)),
    )


def summarize(items):
    t = Counter()
    for item in items:
        t.update({k: int(v) for k, v in item.items()})
    return dict(n=len(items), **dict(t))


def evaluate(rows):
    assert rows
    pages = sorted({r["page"] for r in rows})
    size = 2 if rows[0]["book"] == "ayto" else 1
    cube = {(r["page"], r["slot"], r["group"]): r for r in rows}
    assert len(rows) == len(cube) == len(pages) * len(h.GROUP) * size
    board = list(product(pages, range(size), h.GROUP))
    ranks = np.random.default_rng(SEED).integers(len(pages), size=(10000, len(pages)))
    report, mass = {}, {}
    for name in h.METHOD:
        chosen = [cube[place]["arms"][name] for place in board]
        valid = np.array([a["success"] for a in chosen], dtype=np.float64).reshape(
            len(pages), -1
        )
        r = {}
        for group in h.GROUP:
            outcomes = [cube[key]["arms"][name] for key in board if key[-1] == group]
            r[group] = summarize(outcomes)
            r[group]["all_on_page"] = sum(
                all(a["success"] for a in outcomes[i : i + size])
                for i in range(0, len(outcomes), size)
            )
        if rows[0]["task"] == "date":
            labels = [cube[key]["arms"][name] for key in board if key[-1] == "real"]
            r["pairs_exact"] = sum(
                x["exact"] and y["exact"]
                for x, y in zip(labels[::2], labels[1::2], strict=True)
            )
        timing = np.asarray([r["seconds"][name] for r in rows])
        r["wall"] = dict(
            total=float(timing.sum()),
            median=float(np.median(timing)),
            p95=float(np.quantile(timing, 0.95)),
        )
        r["balanced"] = float(valid.mean())
        report[name] = r
        mass[name] = valid
    diff = {
        a + "-" + b: comparison(mass[a], mass[b], ranks)
        for a, b in (("unique", "agreement"), ("unique", "edit"), ("edit", "agreement"))
    }
    x = report["unique"]
    positive = x["real"]
    required = dict(
        coverage=10 * positive["success"] >= 7 * positive["n"],
        precision=positive["returned"] > 0
        and 20 * positive["success"] >= 19 * positive["returned"],
        other=10 * x["other_book"]["returned"] <= x["other_book"]["n"],
        near=10 * x["near"]["returned"] <= x["near"]["n"],
        advantage=diff["unique-agreement"]["lower"] > 0,
    )
    return dict(
        pages=len(pages),
        counts=report,
        paired=diff,
        conditions=required,
        pass_all=all(required.values()),
    )


def result(source, graded):
    cells = defaultdict(list)
    for r in graded:
        cells[(r["book"], r["task"], r["face"])].append(r)
    panels, decisions = {}, {}
    for k, x in source["books"].items():
        panels[k], decisions[k] = {}, {}
        for task in ("entry", "date") if k == "ayto" else ("entry",):
            panel = {}
            for name in h.FORM:
                part = cells.pop((k, task, name), [])
                if x["real"]:
                    assert len(part) == x["real"] * 3
                    panel[name] = evaluate(part)
                else:
                    assert not part
                    panel[name] = dict(pass_all=False, pages=0)
            panels[k][task] = panel
            decisions[k][task] = x["qualified"] and all(
                b["pass_all"] for b in panel.values()
            )
    assert not cells
    return panels, decisions


def main(pin):
    tick, bind = h.open_stage(
        "result",
        h.R / "score.py",
        h.path("seal"),
        h.path("sources"),
        h.path("responses"),
        h.R / "reserve.py",
        f.R / "grade.py",
        f.R / "reserve.py",
        f.path("check"),
        f.S / "field_station.py",
    )
    source, answers, keys = load(pin)
    rows = grade(source, answers, keys, sizes())
    panels, decision = result(source, rows)
    h.publish(
        "result",
        tick,
        bind,
        seal=pin,
        panels=panels,
        decision=decision,
        seed=SEED,
        replicates=10000,
        files={TABLE: c.rows(h.W / TABLE, rows)},
    )
    print("initial choice", decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
