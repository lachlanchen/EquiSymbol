"""A single key join after the complete seven-model release. Publish aggregates only."""

from __future__ import annotations
from collections import Counter
import sys
import time
import numpy as np

from research import stream_stust as st
from research import prepare_stream_calligraphy as hc
from research.stream_heritage import roster, TEMP, TARGET
from research.stream_brush_data import LETTERS
from research.stream_writing_inventory import previous, training
from research.stream_writing_faces import PUB, LOCAL
from research.emit_stream_writing import ALL, readout, answers
from research.prepare_stream_writing_test import SETS
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

SEED = 841037
DRAWS = 10000
RESULT = PUB / "result.json"
ARCHIVE = LOCAL / "judgments.jsonl.gz"


def references():
    for row, source in zip(
        load_rows(st.TRUTH, read(st.STORE)["key"]),
        load_rows(st.VIEW, read(st.STORE)["source"]),
        strict=True,
    ):
        assert row["i"] == source["i"]
        yield (
            "stust",
            source["raw"],
            row["label"],
            str(row["writer"]),
            row["reason"] == "retain",
            row["reason"],
        )
    for a in load_rows(hc.LOCAL, read(hc.PREP)["ledger"]):
        assert a["clean"] == (not any(a["flags"].values()))
        yield (
            a["corpus"],
            a["sha"],
            a["c"],
            str(a["hand"]),
            a["clean"],
            "retain" if a["clean"] else "excluded",
        )
    assert sha(TARGET / "test.jsonl") == read(TEMP)["files"]["test.jsonl"]
    for a in roster("test"):
        yield "history", a["sha"], a["c"], a["source"], True, "retain"


def matches(guess, id_):
    raw = guess["top"]
    return dict(
        hit=bool(raw and raw[0] == id_),
        top5=id_ in raw,
        accepted=guess["accepted"],
        correct=bool(guess["accepted"] and raw[0] == id_),
    )


def joined(release, items, pin):
    names, old, cal = previous()
    assert names == read(LETTERS)
    vocab = {c: i for i, c in enumerate(names)}
    added = {r["shape"] for r in training(pin)[0]}
    assert added.isdisjoint(old) and added.isdisjoint(cal)
    rows = []
    for v, (corpus, ink, c, speaker, eligible, reason) in zip(items, references(), strict=True):
        assert (v["corpus"], v["source"]) == (corpus, ink)
        shape = v["shape"]
        prior = shape in old
        new = shape in added
        clean = eligible and not (prior or new)
        rows.append(
            dict(
                i=v["i"],
                corpus=corpus,
                writer=speaker,
                label=c,
                code=vocab.get(c, -1),
                empty=shape is None,
                source=ink,
                reason=reason,
                qualified=eligible,
                old=prior,
                drawings=new,
                calibration=shape in cal,
                clean=clean,
                donor=v["exchange"],
                values={},
            )
        )
    for k in ALL:
        out = list(load_rows(answers(k), release["models"][k]["file"]))
        for i, r in enumerate(rows):
            j = r["donor"]
            assert r["corpus"] == rows[j]["corpus"]
            assert items[i]["shape"] != items[j]["shape"]
            own = matches(out[i], r["code"])
            other = matches(out[j], r["code"])
            r["values"][k] = dict(**own, exchange=other["hit"])
            if r["empty"] or r["code"] < 0:
                assert not own["hit"]
    return rows


def reports(rows):
    summary = dict(
        n=len(rows),
        eligible=sum(r["qualified"] for r in rows),
        vocabulary=sum(r["code"] >= 0 for r in rows),
        distinct=len({r["label"] for r in rows}),
        clusters=len({r["writer"] for r in rows}),
        empty=sum(r["empty"] for r in rows),
        old=sum(r["old"] for r in rows),
        additional=sum(r["drawings"] for r in rows),
        calibration=sum(r["calibration"] for r in rows),
        reasons=Counter(r["reason"] for r in rows),
        models={},
    )
    for arm in ALL:
        a = Counter()
        for r in rows:
            a.update(r["values"][arm])
        summary["models"][arm] = dict(
            **a, precision=a["correct"] / a["accepted"] if a["accepted"] else None
        )
    return summary


def differences(rows, chosen):
    # Use the exact same draws for every model in a group, including donor controls.
    val = {m: np.array([int(r["values"][m]["hit"]) for r in rows], dtype=np.int32) for m in ALL}
    swaps = {
        m: np.array([int(r["values"][m]["exchange"]) for r in rows], dtype=np.int32)
        for m in (chosen, "refit")
    }
    compare = {
        "faces_repeat": val["faces"] - val["repeat"],
        "vision_faces": val["vision"] - val["faces"],
        "selected_parent": val[chosen] - val["parent"],
        "selected_exchange": val[chosen] - swaps[chosen],
        "refit_selected": val["refit"] - val[chosen],
        "refit_dense": val["refit"] - val["dense"],
        "refit_exchange": val["refit"] - swaps["refit"],
        "refit_direct": val["refit"] - val["direct"],
        "dense_selected": val["dense"] - val[chosen],
        "direct_selected": val["direct"] - val[chosen],
        "vision_parent": val["vision"] - val["parent"],
        "faces_parent": val["faces"] - val["parent"],
    }
    out = {
        k: dict(delta=float(d.mean()), wins=int((d > 0).sum()), losses=int((d < 0).sum()))
        for k, d in compare.items()
    }
    return out, np.stack(list(compare.values()), axis=1)


def intervals(rows, d, by):
    # Aggregate wins, losses and cluster lengths, never sample individual rows.
    if by == "writer":
        keys = [r["writer"] for r in rows]
    else:
        keys = [r["label"] for r in rows]
    groups, index = np.unique(keys, return_inverse=True)
    n = len(groups)
    table = np.zeros((n, d.shape[1]), dtype=np.float64)
    np.add.at(table, index, d)
    length = np.bincount(index)
    rng = np.random.Generator(np.random.PCG64(SEED))
    parts = []
    for j in range(0, DRAWS, 100):
        draws = rng.integers(n, size=(100, n))
        freq = (
            np.bincount((draws + np.arange(100)[:, None] * n).ravel(), minlength=100 * n)
            .reshape(100, n)
            .astype(np.float64)
        )
        parts.append((freq @ table) / (freq @ length)[:, None])
    return np.percentile(np.vstack(parts), [2.5, 97.5], axis=0).T


def comparisons(rows, chosen, corpus):
    out, d = differences(rows, chosen)
    axes = ["label"] if corpus == "history" else ["writer", "label"]
    for axis in axes:
        bounds = intervals(rows, d, axis)
        for stats, ci in zip(out.values(), bounds, strict=True):
            stats[axis] = ci.tolist()
    raw = []
    if corpus == "stust":
        for j, g in enumerate(sorted({r["writer"] for r in rows})):
            subset = [x for x in rows if x["writer"] == g]
            v, _ = differences(subset, chosen)
            raw.append(
                dict(
                    cluster=j + 1,
                    n=len(subset),
                    hits={k: sum(x["values"][k]["hit"] for x in subset) for k in ALL},
                    paired=v,
                )
            )
    return dict(contrasts=out, by_id=raw)


def gate(out):
    def lower(key, cut):
        return all(out[key][axis][0] > cut for axis in ("writer", "label"))

    return dict(
        added=lower("faces_repeat", 0.0),
        knowledge=lower("vision_faces", 0.0),
        selected=lower("selected_parent", 0.0),
        retention=lower("refit_selected", -0.015) and lower("refit_dense", -0.015),
    )


def run(pin):
    t = time.perf_counter()
    root = cpu()
    assert not RESULT.exists() and not ARCHIVE.exists()
    release, items = readout(pin)
    print("confirmed all seven, now scoring", round(time.perf_counter() - t, 2), flush=True)
    from research.train_stream_writing import FIT

    source = read(FIT)["pins"]["inputs"]["supplement"]
    complete = joined(release, items, source)
    assert len(complete) == 76252
    chosen = release["pins"]["decision"]
    metrics = {}
    for name in SETS:
        full = [r for r in complete if r["corpus"] == name]
        kept = [r for r in full if r["clean"]]
        if name == "stust":
            assert sum(r["qualified"] for r in full) == 55514
            assert len({r["writer"] for r in kept}) == 6
        results = comparisons(kept, chosen, name)
        vote = gate(results["contrasts"]) if name != "history" else None
        metrics[name] = dict(all=reports(full), clean=reports(kept), **results, decision=vote)
        print(
            name,
            len(kept),
            [x["hit"] for x in metrics[name]["clean"]["models"].values()],
            vote,
            flush=True,
        )
    write(
        RESULT,
        dict(
            freeze=pin,
            selection=chosen,
            packed=release["pins"]["compact"],
            program=sha(__file__),
            draws=DRAWS,
            seed=SEED,
            sets=metrics,
            ledger=save_rows(ARCHIVE, complete),
            cost=receipt(root, t),
        ),
    )
    print("verified", sha(RESULT))


if __name__ == "__main__":
    run(*sys.argv[1:])
