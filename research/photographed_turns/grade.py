"""Paired story estimates from closed photographs. No model is restored here."""

from collections import defaultdict
import math
import runpy
import sys
from zipfile import ZipFile
import numpy as np
from research.stream_camera.grade import errors
from research.turn_memory import census
from . import emit as m, study as s, reserve
from .study import c

SCORES = "turns.jsonl.gz"
CONTRASTS = {
    "joint": (-1, 0, 0, 1, 0, 0),
    "passage": (-0.5, 0.5, -0.5, 0.5, 0, 0),
    "question": (-0.5, -0.5, 0.5, 0.5, 0, 0),
    "interaction": (1, -1, -1, 1, 0, 0),
    "matched": (0, 0, 0, 1, -1, 0),
    "keyboard_gap": (0, 0, 0, -1, 0, 1),
    "passage_first": (-1, 1, 0, 0, 0, 0),
    "question_first": (-1, 0, 1, 0, 0, 0),
}


def judge(e, score, key, turn):
    txt = e.get("answer", {}).get("text")
    if not txt or not txt.strip():
        return dict(valid=False, f1=0.0, em=0.0)
    v = score.compute_turn_score(key, turn, txt)
    return dict(valid=True, f1=float(v["f1"]), em=float(v["em"]))


def annotations(ledger, rows, score):
    with ZipFile(s.file(ledger, m.Z)) as z:
        for case in c.consume(s.W / m.RECORD, ledger["files"][m.RECORD]):
            row = rows[case["index"]]
            passage = reserve.texts(rows[case["source"]])[0]
            qs = reserve.texts(row)[1]
            for j, (e, q) in enumerate(zip(case["events"], qs, strict=True)):
                perr, pn = errors(e.get("page"), passage, z) if not j else (0, 0)
                qerr, qn = errors(e.get("question"), q, z)
                yield dict(
                    index=row["index"],
                    domain=row["domain"],
                    group=row["group"],
                    arm=case["arm"],
                    turn=j,
                    source=case["source"],
                    key=e.get("answer", {}).get("sha"),
                    status=e["stop"],
                    kind=("bank" if e.get("word") is not None else "excerpt")
                    if e["stop"] == "complete"
                    else "missing",
                    prior=bool(e.get("previous")),
                    capture=case["capture"] if not j else 0.0,
                    seconds=e["seconds"],
                    reply_time=e.get("reply_time", e["seconds"]),
                    page_errors=perr,
                    page_symbols=pn,
                    question_errors=qerr,
                    question_symbols=qn,
                    **judge(e, score, row["id"], j + 1),
                )


def weights(stories, reps=10000):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    w = np.zeros((reps, len(stories)), np.float64)
    for domain in sorted(set(r["domain"] for r in stories)):
        i = np.array([i for i, r in enumerate(stories) if r["domain"] == domain])
        n = len(i)
        p = rng.integers(n, size=(reps, n)) + n * np.arange(reps)[:, None]
        w[:, i] = np.bincount(p.ravel(), minlength=reps * n).reshape(reps, n)
    assert (w.sum(1) == len(stories)).all()
    return w


def paired(a, index, w, names=CONTRASTS):
    n = len(a)
    # Accumulate weighted contrasts on a common set of responses first.
    # A family of shorter dialogues contributes fewer turns in each resample.
    assert a.shape == (n, len(s.ARMS), 2)
    width = w.shape[1]
    frequency = np.bincount(index, minlength=width)
    assert len(frequency) == width
    pair = np.einsum("ca,tak->tck", np.array(list(names.values())), a)
    sums = np.zeros((width, len(names), 2))
    np.add.at(sums, index, pair)
    den = w @ frequency
    assert den.min() > 0
    sample = (w @ sums.reshape(width, -1)).reshape(len(w), len(names), 2) / den[
        :, None, None
    ]
    limits = np.percentile(sample, [2.5, 97.5], axis=0)
    return {
        title: {
            key: dict(
                delta=float(pair[:, j, k].mean()),
                ci=limits[:, j, k].tolist(),
                gains=int((pair[:, j, k] > 1e-12).sum()),
                losses=int((pair[:, j, k] < -1e-12).sum()),
            )
            for k, key in enumerate(("f1", "em"))
        }
        for j, title in enumerate(names)
    }


def summarize(seq):
    n = len(seq)
    assert n

    def total(key):
        return sum(v[key] for v in seq)

    return dict(
        n=n,
        valid=total("valid"),
        coverage=total("valid") / n,
        history=total("prior"),
        missing=sum(x["status"] != "complete" for x in seq),
        bank=sum(x["kind"] == "bank" for x in seq),
        f1=total("f1") / n,
        em=total("em") / n,
        capture=total("capture"),
        full=total("seconds"),
        predict=total("reply_time"),
        page_errors=total("page_errors"),
        page_symbols=total("page_symbols"),
        question_errors=total("question_errors"),
        question_symbols=total("question_symbols"),
    )


def estimate(group, retained, records):
    stories = [r for r in retained if r["group"] == group]
    ranks = {r["index"]: k for k, r in enumerate(stories)}
    w = weights(stories)
    by = defaultdict(list)
    for item in records:
        if item["group"] == group:
            by[item["arm"]].append(item)
    keys = [(r["index"], j) for r in stories for j in range(len(r["pictures"]))]
    assert all([(x["index"], x["turn"]) for x in by[arm]] == keys for arm in s.ARMS)
    draws = np.array(
        [[[x["f1"], x["em"]] for x in by[arm]] for arm in s.ARMS]
    ).transpose(1, 0, 2)
    index = np.array([ranks[i] for i, j in keys])
    t = np.array([j for i, j in keys])
    out = {}
    for phase, ix in (("first", t == 0), ("later", t > 0), ("all", t >= 0)):
        effects = paired(draws[ix], index[ix], w)
        for key in ("f1", "em"):
            j, p, q = [
                effects[k][key]["delta"] for k in ("joint", "passage", "question")
            ]
            assert abs(j - p - q) < 1e-12
        kept = {
            arm: [x for x, keep in zip(by[arm], ix, strict=True) if keep]
            for arm in s.ARMS
        }
        out[phase] = dict(
            arms={arm: summarize(v) for arm, v in kept.items()}, contrasts=effects
        )
        if phase == "later":
            out[phase]["domains"] = {
                d: {
                    arm: summarize([x for x in seq if x["domain"] == d])
                    for arm, seq in kept.items()
                }
                for d in sorted(set(v["domain"] for v in stories))
            }
    return out


def decide(group, drift):
    c = group["later"]["contrasts"]
    gates = dict(
        coverage=group["all"]["arms"]["lines"]["coverage"] >= 0.95,
        archive=not drift["text_drift"] and not drift["status_drift"],
        superiority=c["joint"]["f1"]["ci"][0] > 0,
        displaced_control=c["matched"]["f1"]["ci"][0] > 0,
    )
    return dict(required=gates, application=all(gates.values()))


def main(pin):
    start = s.start(
        "result",
        s.path("read"),
        s.path("sources"),
        s.path("seal"),
        s.R / "grade.py",
        "research/stream_camera/grade.py",
        c.check(census.SCORER, census.PIN),
    )
    seal = s.read("seal", pin)
    assert seal["verified"]
    ledger = s.read("read", seal["read"])
    inputs = s.read("sources", seal["source"])
    assert ledger["source"] == seal["source"]
    rows = reserve.roster(inputs)
    official = c.check(census.DEV, census.d.DEV)
    scorer = runpy.run_path(str(census.SCORER))["CoQAEvaluator"](str(official))
    expected = {(r["id"], j + 1) for r in rows for j in range(len(r["questions"]))}
    assert expected == set(scorer.gold_data) and len(expected) == 7983
    records = list(annotations(ledger, rows, scorer))
    assert len(records) == len(s.ARMS) * sum(
        x["turns"] for x in inputs["stats"].values()
    )
    groups = {k: estimate(k, rows, records) for k in s.GROUPS}
    decision = decide(groups["remaining"], seal["stats"]["regions"])
    out = groups["remaining"]["later"]
    for arm in s.ARMS:
        print(arm, out["arms"][arm]["f1"], flush=True)
    print(decision, flush=True)
    assert all(math.isfinite(x[k]) for x in records for k in ("f1", "em"))
    files = {SCORES: c.rows(s.W / SCORES, records)}
    s.finish(
        "result",
        start,
        seal=pin,
        source=seal["source"],
        read=seal["read"],
        references=census.d.DEV,
        groups=groups,
        decision=decision,
        files=files,
        seed=s.SEED,
        draws=10000,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
