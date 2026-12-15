"""End-to-end accounting from the original fitting sessions on each physical device."""

from __future__ import annotations
from pathlib import Path
from time import perf_counter
from statistics import median
import sys

from research import train_ilm_prediction as train
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

BASE = Path("evidence/stream-v1/page-encoder/glance/parallel/together.json")
OUT = train.PUB / "costs.json"


def difference(a, b):
    left, right = a["boards"], b["boards"]
    assert len(left) == len(right) == 1
    u, v = left[0], right[0]
    if (
        u["uuid"] != v["uuid"]
        or u["id"] != v["id"]
        or v["millijoules"] < u["millijoules"]
        or b["time"] <= a["time"]
    ):
        raise ValueError("Use monotone samples from one board")
    return dict(
        device=u["id"],
        joules=(v["millijoules"] - u["millijoules"]) / 1000,
        elapsed=b["time"] - a["time"],
    )


def entry(x, base=False):
    assert len(x["runs"]) == 1 and x["runs"][0]["start"] == 0 and x["cost"]["swap"] == 0
    trial = x["runs"][0]
    power = (
        difference(trial["energy"], x["last_energy"])
        if base
        else difference(trial["board_before"], trial["board_after"])
    )
    return dict(
        power,
        step_seconds=x["train_seconds"],
        wall=x["cost"]["wall_seconds"],
        allocated=x["cost"]["allocated"],
        reserved=x["cost"]["reserved"],
        group_peak=x["cost"]["cgroup_peak"],
        file_bytes=x["bytes"],
        invocation=trial["invocation"],
    )


def collect(pin, base, terminals):
    assert sha(train.REG) == pin and sha(BASE) == base
    old = read(BASE)
    reg = read(train.REG)
    assert old["registration"] == reg["course"] and old["initial"] == reg["tensors"]
    assert old["parameters"] == reg["reader"]
    assert old["steps"] == reg["schedule"]["steps"] == old["total"]
    reference = entry(old, True)
    results = {}
    probes = {}
    for name, digest in zip(train.FITS, terminals, strict=True):
        complete = train.authenticate(pin, name, digest)
        assert complete["parameters"]["total"] == reg["reader"] and complete["steps"] == old["steps"]
        measured = entry(complete)
        assert measured["file_bytes"] == reference["file_bytes"]
        folder = train.paths(name)[1]
        stats = read(folder / "history.json")
        assert sum(v["masked"] for v in stats) == complete["masks"]
        q = sum(v["questions"] for v in stats)
        assert q == reg["schedule"]["presentations"]
        prev = 0
        for row in stats:
            assert row["first"] == prev + 1 and row["step"] > prev
            prev = row["step"]
        assert prev == old["total"]
        assert abs(sum(v["seconds"] for v in stats) - measured["step_seconds"]) < 1.0e-5
        probes[name] = {}
        for group, r in complete["probe"].items():
            assert r["invariant"] and r["prediction"]["n"] == r["effect"]["n"]
            probes[name][group] = dict(
                count=r["effect"]["n"],
                prediction_rank=r["prediction"]["effective_rank"],
                effect_rank=r["effect"]["effective_rank"],
                cosine=r["true"],
                control=r["displaced"],
                gap=r["true"] - r["displaced"],
            )
        results[name] = dict(
            measured,
            questions=q,
            masked=complete["masks"],
            below_floor=sum(v["below_floor"] for v in stats),
            fit=digest,
        )
    for seed in reg["seeds"]:
        assert len({v["masked"] for k, v in results.items() if k.endswith(str(seed))}) == 1
    times = {}
    for k in ("step_seconds", "wall", "allocated", "joules", "file_bytes"):
        values = [s[k] for s in results.values()]
        times[k] = dict(
            minimum=min(values),
            median=median(values),
            maximum=max(values),
            together=reference[k],
            median_ratio=median(values) / reference[k],
        )
    delta = {}
    for m in reg["modes"]:
        chunk = {k: v for k, v in probes.items() if k.startswith(m + "-")}
        assert len(chunk) == 3
        delta[m] = {
            lang: {
                kind: sum(r[lang][kind] for r in chunk.values()) / len(chunk)
                for kind in ("prediction_rank", "effect_rank", "gap", "cosine", "control")
            }
            for lang in ("english", "paired")
        }
    return dict(
        script=sha(__file__),
        jobs=pin,
        together=base,
        control=reference,
        dimensions={k: reg[k] for k in ("reader", "training", "predictor")},
        present=sum(r["questions"] for r in results.values()),
        masks=sum(r["masked"] for r in results.values()),
        steps=sum(read(train.paths(k)[0])["steps"] for k in results),
        runs=results,
        costs=times,
        probes=probes,
        mean=delta,
        total=dict(
            board_joules=sum(r["joules"] for r in results.values()),
            rank_seconds=sum(r["step_seconds"] for r in results.values()),
            rank_wall=sum(r["wall"] for r in results.values()),
            jobs=len(set(r["invocation"] for r in results.values())),
        ),
    )


def main(pin, base, *terminals):
    start = perf_counter()
    assert __debug__ and not OUT.exists()
    mark = cpu()
    info = collect(pin, base, terminals)
    write(OUT, dict(info, cost=receipt(mark, start)))
    print(sha(OUT), info["total"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
