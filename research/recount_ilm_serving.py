"""Independently rejoin the completed device records, labels and CPU top two."""

from pathlib import Path
from collections import Counter
from time import perf_counter
import math
import sys

import numpy as np
from research import serve_ilm_relations as run
from research.stream_legend import sha, read, write

OUT = run.PUB / "verification.json"
ORDER = ("detached", "native", "qwen", "half")
LAYOUT = dict(single=(64, 1), batch=(2048, 256), base=(6729, 256), extended=(13144, 256))
FACES = {"base": ("kai", "jason", "liu", "ming"), "extended": ("hana", "serif-tc")}


def check(frozen, report):
    pred = read(run.data.BANK / "intended.json")
    assert set(pred) == set(report["faces"]) == set(sum(FACES.values(), ()))
    assert set(report["panels"]) == set(report["times"]) == set(frozen["timings"]) == set(LAYOUT)
    assert len(frozen["files"]) == 16
    references = {}
    for arm in ORDER[:2]:
        f = run.emit.ROOT / f"604223-{arm}.npz"
        with np.load(f, allow_pickle=False) as z:
            references[arm] = {
                k: list(
                    zip(
                        z["rank_" + k][:, 0].tolist(),
                        (z["score_" + k][:, 0] == z["score_" + k][:, 1]).tolist(),
                        strict=True,
                    )
                )
                for k in pred
            }
    decisions = 0
    pooled = Counter()
    fidelity = {k: True for k in ("native", "half")}
    for panel, (n, batch) in LAYOUT.items():
        cohort = "extended" if panel == "extended" else "base"
        enrolled = {"extended": 27547, "base": 20975}[cohort]
        timing = frozen["timings"][panel]
        assert [timing[k] for k in ("n", "batch", "keys")] == [n, batch, enrolled]
        assert timing["passes"] == [[ORDER[(s + j) % 4] for j in range(4)] for s in range(8)]
        medians = {}
        work = {}
        for name in ORDER:
            times = timing["measurements"][name]
            seq = sorted(times["seconds"])
            assert len(seq) == 8 and seq[0] > 0 and all(map(math.isfinite, seq))
            medians[name] = (seq[3] + seq[4]) / 2
            assert times["median"] == medians[name]
            f = run.BASE / f"{panel}_{name}.npy"
            assert sha(f) == frozen["files"][f.name]
            winners = np.load(f, allow_pickle=False)
            assert winners.shape == (n,) and winners.dtype == np.int32
            work[name] = winners.tolist()
            decisions += n
        for name, m in medians.items():
            assert report["times"][panel][name] == dict(
                median=m, rate=n / m, vs_qwen=medians["qwen"] / m, vs_detached=medians["detached"] / m
            )

        def summarize(rows):
            c = Counter()
            for j, (face, ordinal) in enumerate(rows):
                label = pred[face][ordinal]
                assert 0 <= label < enrolled
                c["n"] += 1
                for name in ORDER:
                    win = work[name][base + j]
                    assert 0 <= win < enrolled
                    c[name, "correct"] += int(win == label)
                    if name == "qwen":
                        continue
                    old, tied = references["native" if name == "half" else name][face][ordinal]
                    if win != old:
                        c[name, "changed"] += 1
                        c[name, "won"] += int(win == label)
                        c[name, "lost"] += int(old == label)
                        c[name, "changed_from_tie"] += int(tied)
            out = dict(n=len(rows), qwen=c["qwen", "correct"])
            for k in ("native", "half", "detached"):
                out[k] = {f: c[k, f] for f in ("correct", "changed", "won", "lost", "changed_from_tie")}
                out[k]["match"] = (len(rows) - c[k, "changed"]) / len(rows)
                if k in fidelity and c[k, "changed"] * 1000 > len(rows):
                    fidelity[k] = False
            return out, c

        base = 0
        records = [(face, i) for face in FACES[cohort] for i in range(len(pred[face]))][:n]
        assert len(records) == n
        recomputed, c = summarize(records)
        assert recomputed == report["panels"][panel]
        if cohort == panel:
            pooled.update(c)
            for h in FACES[cohort]:
                block = [x for x in records if x[0] == h]
                assert summarize(block)[0] == report["faces"][h]
                base += len(block)
            assert base == n
    assert pooled["n"] == report["pooled"]["n"] == 19873
    assert pooled["qwen", "correct"] == report["pooled"]["qwen"]
    for arm in ("native", "half", "detached"):
        assert report["pooled"][arm] == {
            k: pooled[arm, k] for k in ("correct", "changed", "won", "lost")
        }
    verdict = {}
    for arm, faithful in fidelity.items():
        better = pooled[arm, "correct"] > pooled["qwen", "correct"]
        verdict[arm] = dict(
            faithful=faithful,
            higher_pooled=better,
            hundred={
                k: faithful and better and r["qwen"]["median"] >= 100 * r[arm]["median"]
                for k, r in report["times"].items()
            },
        )
    assert verdict == report["decision"]
    begin, end = (r["boards"][0] for r in frozen["energy_mJ"])
    assert begin["uuid"] == end["uuid"] and end["millijoules"] > begin["millijoules"]
    return dict(
        arrays=16,
        decisions=decisions,
        time_samples=128,
        panel_queries=pooled["n"],
        decision=verdict,
        whole_board_mJ=end["millijoules"] - begin["millijoules"],
    )


def main(pin):
    if not __debug__ or OUT.exists():
        raise ValueError("New verification only")
    t = perf_counter()
    root = run.data.data.cpu()
    result = run.PUB / "result.json"
    assert sha(result) == pin
    report = read(result)
    assert sha(run.FREEZE) == report["freeze"]
    f = read(run.FREEZE)
    assert f["bindings"] == run.bind(f["bindings"]["audit"])
    run.data.validate(f["bindings"]["preparation"], labels=True)
    status = check(f, report)
    cost = run.data.data.receipt(root, t)
    assert cost["seconds"] < 2700 and cost["swap_bytes"] == 0
    write(OUT, dict(result=pin, recount=sha(Path(__file__)), cost=cost, **status))
    print(sha(OUT), status)


if __name__ == "__main__":
    main(*sys.argv[1:])
