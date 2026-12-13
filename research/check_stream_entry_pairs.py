"""Recount exact value and two-question decisions from private archived outputs."""

import gzip
import json
import sys
import time
import unicodedata
import numpy as np
from collections import Counter
from research.emit_stream_entry_pairs import (
    HERE,
    PARTS,
    ROSTER,
    paths,
    freeze,
    enrolled,
    digest,
    read,
    sha,
    write,
)
from research.emit_stream_inline import cpu, receipt


def normalized(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def tally(groups, models, data, paired):
    values = {}
    gen = np.random.default_rng(3560123)
    sorted_order = np.argsort(groups)
    assert len(set(groups)) == len(sorted_order) == 64
    idx = sorted_order[gen.integers(0, 64, size=(10000, 64))]
    for k, z in models.items():
        flags = np.array([a[0] for a in z], dtype=int).reshape(64, 2)
        values[k] = flags.min(1) if paired else flags.mean(1)
    for pair, rec in data.items():
        a, b = pair.split("-")
        diff = values[a] - values[b]
        ci = np.quantile(diff[idx].mean(1), [0.025, 0.975])
        assert float(diff.mean()) == rec["mean"] and np.allclose(ci, rec["ci95"], atol=1e-12, rtol=0)
    return len(data)


def audit(part, roster, out, signed):
    report = {}
    models = {}
    for engine in ("native", "with_partner"):
        name = "native" if engine == "native" else "combined"
        rr = read(freeze(engine))["records"][part]
        assert sha(freeze(engine)) == signed[engine]
        t = Counter()
        scores = {}
        for i, ref in enumerate(roster):
            assert ref["ordinal"] == i
            file, card = paths(engine, part, i)
            assert sha(card) == rr["records"][str(i)] and sha(file) == read(card)["sha256"]
            with gzip.open(file) as fp:
                items = [json.loads(s) for s in fp]
            for j, (row, task) in enumerate(zip(items, ref["questions"], strict=True)):
                assert row["id"] == [i, j] and digest(task["question"]) == row["question_sha"]
                expected = normalized(task["reference"])
                assert expected
                addressed = bool(
                    row["call"] and row["call"]["found"] and row["call"]["evidence"] == ref["page_sha"]
                )
                assert addressed == row["interrupted"]
                t["intact"] += row["seconds"]["intact"]
                for cond, log in row["replies"].items():
                    k = (
                        cond
                        if cond in ("stock", "disabled")
                        else name
                        if cond == "intact"
                        else name + "_" + cond
                    )
                    if "reuse" in log:
                        assert not addressed and cond in ("exchanged", "missing")
                        log = row["replies"]["intact"]
                        t["reused"] += 1
                    else:
                        t["physical"] += 1
                    y = log["output"]
                    clean = y["stop"] == "eos" and y["valid_utf8"]
                    raw = bytes.fromhex(y["utf8_hex"])
                    if clean:
                        assert raw.decode() == (y["generated_text"] or "")
                    a = normalized(raw.decode()) if clean else ""
                    hit = bool(addressed and cond not in ("stock", "disabled"))
                    scores.setdefault(k, []).append(
                        (
                            int(a == expected),
                            int(expected in a),
                            int(hit),
                            int(y["stop"] == "eos"),
                            int(a == normalized(ref["questions"][1 - j]["reference"])),
                        )
                    )
        assert t["physical"] == rr["counts"]["responses"] and t["reused"] + t["physical"] == 512
        for k, seq in scores.items():
            g = out["total"][k]
            metrics = np.array(seq).reshape(64, 2, 5)
            assert [g[key] for key in ("exact", "contains", "addressed", "eos", "other")] == list(
                metrics.sum((0, 1))
            )
            dual = metrics.min(1).sum(0)
            assert int(dual[0]) == g["pairs"] and int(dual[2]) == g["both_addressed"]
            t[k + "_either"] = int(metrics[:, :, 0].max(1).sum())
            t[k + "_contains_both"] = int(dual[1])
            t[k + "_neither_when_both_consulted"] = int(
                ((metrics[:, :, 0].max(1) == 0) & (metrics[:, :, 2].min(1) == 1)).sum()
            )
        models.update(scores)
        report[name] = dict(t)
    assert len(models) == 8
    groups = [r["family"] for r in roster]
    report["intervals"] = tally(groups, models, out["paired"], True) + tally(
        groups, models, out["individual"], False
    )
    return report


def run(pin):
    start = time.perf_counter()
    env = cpu()
    assert __debug__ and not (HERE / "replay.json").exists() and sha(HERE / "result.json") == pin
    r = read(HERE / "result.json")
    q = enrolled(ROSTER)
    assert r["roster"] == ROSTER
    ans = {k: audit(k, q[k], r["results"][k], r) for k in PARTS}
    write(
        HERE / "replay.json",
        dict(program=sha(__file__), source=pin, statistics=ans, resources=receipt(env, start)),
    )
    print("verified", sha(HERE / "replay.json"))


if __name__ == "__main__":
    run(sys.argv[1])
