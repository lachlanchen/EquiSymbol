"""Paired evaluation of bounded selection on the original detector's proposal ledger."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from time import perf_counter
import sys
from zipfile import ZipFile
import numpy as np

from radial.stream_exchange import loads
from research import emit_stream_local_signs as trial
from research import grade_stream_neighbors as ref
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

SEED = 8123224
DRAWS = 10_000
OUT = trial.OUT / "result.json"
SCORES = trial.HOME / "scores.jsonl.gz"
REF = "7b2aef2085f73374e10f15740eec8e0e1027e91ffef41f57866b9cb13d511ee6"
MODES = trial.MODES


def check(images, joint, im, proposals, arm):
    indices = arm["indices"]
    if not indices:
        assert arm["ink"] is None
        return []
    raw = images.read(arm["ink"])
    assert sha256(raw).hexdigest() == arm["ink"]
    item = joint.read(loads(raw, joint))
    assert not any(a or b for a, b in item.errors)
    boxes = [proposals[i].box for i in indices]
    for g, b in zip(item.cells.cells, boxes, strict=True):
        assert g.rgba == im.crop(b).convert("RGBA").tobytes()
    return boxes


def results(pin):
    f = trial.verify(pin)
    records = load_rows(trial.RUN / "choices.jsonl.gz", f["files"]["choices.jsonl.gz"])
    _, joint = trial.old.language()
    seen = set()
    with ZipFile(trial.RUN / "ink.zip") as z:
        for (group, truth), (im, meta, base, t), r in zip(
            ref.sources(), trial.material(), records, strict=True
        ):
            assert r["key"] == truth["key"] == meta["key"] and r["id"] == truth["id"] == meta["id"]
            close = [ref.adjacent(truth["ink"], i) for i in range(len(truth["ink"]))]
            row = dict(
                group=truth["group"],
                id=r["id"],
                kind=group,
                key=r["key"],
                close=close,
                ink=[a["bitmap"] for a in truth["art"]],
                arms={},
            )
            props = trial.proposed(base)
            assert len(row["ink"]) == len(close)
            last = None
            for name in ("ordinary", "local", "global"):
                arm = r["arms"][name]
                boxes = check(z, joint, im, props, arm)
                if boxes:
                    seen.add(arm["ink"])
                # Use the same annotation convention and assignment criteria as the first study.
                emission = dict(pooled=[], proposed=[], images=len(boxes), elapsed=arm["seconds"])
                scores = ref.grade(
                    im, truth, emission, boxes, np.empty((0, 7)), t, r["series"] == "english"
                )
                del scores["where"]
                if last:
                    assert all(len(last[k]) <= len(scores[k]) for k in ("clean", "hit"))
                row["arms"][name] = last = scores
            yield row
        assert set(z.namelist()) == seen and len(seen) == f["streams"]


def uncertainty(groups):
    keys = sorted(groups)
    # One block per originating CBETA file.
    values = np.asarray(
        [[groups[g]["ordinary"]["close"]] + [groups[g][a]["close_clean"] for a in MODES] for g in keys]
    )
    rng = np.random.default_rng(SEED)
    t = rng.integers(len(keys), size=(DRAWS, len(keys)))
    gathered = values[t].sum(1)
    rows = gathered[gathered[:, 0] > 0]
    rates = rows[:, 1:] / rows[:, :1]

    def interval(v):
        return np.percentile(v, [2.5, 97.5]).tolist()

    return dict(
        files=len(keys),
        draws=len(rows),
        absolute={a: interval(rates[:, i]) for i, a in enumerate(MODES)},
        contrasts={
            b + "-" + a: interval(rates[:, MODES.index(b)] - rates[:, MODES.index(a)])
            for a, b in (("ordinary", "local"), ("ordinary", "global"), ("global", "local"))
        },
    )


def summary(rows, reference, primary):
    files = defaultdict(lambda: {k: Counter() for k in MODES})
    types = set()
    for r in rows:
        near = r["close"]
        first = set()
        for i, flag in enumerate(near):
            x = r["ink"][i]
            if flag and x not in types:
                first.add(i)
                types.add(x)
        for a in MODES:
            p = r["arms"][a]
            hit = set(p["hit"])
            clean = set(p["clean"])
            n = files[r["group"]][a]
            n.update(
                dict(
                    pages=1,
                    positive=bool(near),
                    negative=not near,
                    alarm=int(not near and p["proposed"] > 0),
                    proposed=p["proposed"],
                    hit=len(hit),
                    clean=len(clean),
                    target=len(near),
                    exact=bool(near) and p["exact"],
                    inorder=bool(near) and p["inorder"],
                    close=sum(near),
                    close_hit=sum(near[i] for i in hit),
                    close_clean=sum(near[i] for i in clean),
                    apart=len(near) - sum(near),
                    apart_hit=sum(not near[i] for i in hit),
                    apart_clean=sum(not near[i] for i in clean),
                    unique=len(first),
                    unique_clean=len(first & clean),
                )
            )

    def combined(k):
        c = Counter()
        for g in files.values():
            c.update(g[k])
        v = dict(c)
        for m, key in (("f1", "hit"), ("clean_f1", "clean")):
            d = c["target"] + c["proposed"]
            v[m] = 2 * c[key] / d if d else None
        return v

    table = {a: combined(a) for a in MODES}
    raw = table["ordinary"]
    previous = reference["arms"]["parent"]["counts"]
    for name, v in previous.items():
        if name != "dynamic":
            assert raw[name] == v, (name, raw[name], v)
    for m in ("local", "global"):
        entries = table[m]
        more = entries["proposed"] - raw["proposed"]
        saved = entries["clean"] - raw["clean"]
        entries.update(
            additional=more,
            gain=saved,
            new_alarms=entries["alarm"] - raw["alarm"],
            gain_per_region=saved / more if more else None,
        )
    return dict(arms=table, interval=uncertainty(files) if primary else None, files=len(files))


def decide(groups):
    main = groups["fresh"]["arms"]
    ordinary, global_rule, local = [main[a] for a in MODES]
    serif = groups["serif"]["arms"]
    return dict(
        lower=groups["fresh"]["interval"]["contrasts"]["local-ordinary"][0] > 0,
        f1=local["f1"] >= ordinary["f1"],
        clean_f1=local["clean_f1"] >= ordinary["clean_f1"],
        exact=local["inorder"] >= ordinary["inorder"],
        unique=local["unique_clean"] > ordinary["unique_clean"],
        alarms=all(g["arms"]["local"]["new_alarms"] == 0 for g in groups.values()),
        serif=serif["local"]["f1"] >= serif["ordinary"]["f1"] - 0.02,
        smaller=local["proposed"] < global_rule["proposed"],
        vs_global=local["f1"] >= global_rule["f1"],
    )


def main(pin):
    cg = cpu()
    t = perf_counter()
    assert sha(ref.OUT) == REF and not SCORES.exists() and not OUT.exists()
    refdata = read(ref.OUT)
    rows = list(results(pin))
    assert len(rows) == 1932
    groups = {
        k: summary([r for r in rows if r["kind"] == k], v, k == "fresh")
        for k, v in refdata["groups"].items()
    }
    checks = decide(groups)
    ledger = save_rows(SCORES, rows)
    stats = receipt(cg, t)
    assert stats["seconds"] < 2700
    code = {
        p: sha(p)
        for p in (
            "research/grade_stream_local_signs.py",
            ref.HERE,
            "research/grade_stream_inline.py",
            "research/grade_stream_open_print.py",
        )
    }
    write(
        OUT,
        dict(
            code=code,
            source=pin,
            prior=REF,
            ledger=ledger,
            groups=groups,
            checks=checks,
            eligible=all(checks.values()),
            seed=SEED,
            draws=DRAWS,
            cost=stats,
        ),
    )
    print(sha(OUT), checks, stats, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
