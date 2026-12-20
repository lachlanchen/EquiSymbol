"""Verify complete receipts, mark streams and the retained spatial order before scoring."""

from zipfile import ZipFile
import sys

from research.mixed_reading import seal as baseline
from research.visual_dialogue import responses
from equisymbol.visual_dialogue import residual_grid as g
from . import sources as s, collect
from .sources import E, R, W, c


def entries(pin):
    info = s.verified("sources", pin)
    c.check(s.PACKETS, info["packets"])
    charts = list(c.consume(s.QUESTIONS, info["questions"]))
    assert [r["id"] for r in charts] == list(range(s.BENCHMARKS["charts"]))
    for i, r in enumerate(charts):
        j = s.donor(charts, i)
        assert j == r["donor_id"] and r["donor_group"] == charts[j]["group"]
    return {"charts": charts, "mixed": baseline.panel_rows(info["mixed"])}


def verify_positions(v, proof, method):
    n = v["positions"]
    assert 0 < n <= 3072 and v["pictures"] == [p["n"] for p in proof["planes"]]
    hsum = 0
    for obs, grid, take, p in zip(
        v["original"], v["encoded"], v["locations"], proof["planes"], strict=True
    ):
        h, w = g.size(p["grid"])
        assert [h, w] == list(grid) and h * w == p["n"]
        wanted = g.smaller(*obs) if method == "small" else tuple(obs)
        assert (h, w) == wanted
        assert take == sorted(set(take)) and 0 <= take[0] <= take[-1] < h * w
        if method in ("full", "small") or h * w <= 64:
            assert take == list(range(h * w))
        else:
            assert len(take) == (h * w + 1) // 2
            if method == "grid":
                assert take == [i for i in range(h * w) if (i // w + i % w) % 2 == 0]
            else:
                assert set(take).issuperset(
                    r * w + col for r in range(0, h, 2) for col in range(0, w, 2)
                )
        hsum += len(take)
    assert (
        0 < hsum == v["kept"] and v["model_positions"] == n - sum(v["pictures"]) + hsum
    )


def replay_fixed(archive, row, visited):
    """The producer records one common horizon in sources.py and collect.py."""
    if row.get("limit", s.DECISIONS) != s.DECISIONS or collect.DECISIONS != s.DECISIONS:
        raise ValueError("Mismatched answer limit")
    return responses.replay(archive, {**row, "limit": s.DECISIONS}, visited)


def outputs(trial, info, items, name, mode, key, replay):
    tag = collect.receipt(name, mode)
    record = s.verified(tag, key)
    assert (
        record["trial"],
        record["source"],
        record["fit"],
        record["reference"],
        record["name"],
        record["mode"],
    ) == (trial, info["source"], info["fit"], info["reference"], name, mode)
    path = W / tag
    rows = list(c.consume(path / "rows.jsonl.gz", record["ledger"]))
    assert (
        len(items) == len(rows) == s.BENCHMARKS[name]
        and collect.summary(rows) == record["summary"]
    )
    visited = set()
    with ZipFile(c.check(path / "pixels.zip", record["pixels"])) as z:
        for r, q in zip(rows, items, strict=True):
            src = q["donor" if mode == "displaced" else "original"]
            assert (r["id"], r["request"], r["mode"]) == (q["id"], src.get("sha"), mode)
            if r["status"] == "emitted":
                assert src["status"] == "ok"
                if replay:
                    replay_fixed(z, r, visited)
                assert r["wall_s"] >= r["model_s"] > 0
                assert len(r["record"]["feedback"]) <= s.DECISIONS
                verify_positions(r["view"], r["proof"], mode)
            elif r["status"] == "no_packet":
                assert src["status"] != "ok"
            else:
                assert (
                    r["status"] == "unprojectable"
                    and src["status"] == "ok"
                    and r["reason"]
                )
        if replay:
            assert len(visited) == len(z.infolist())
    return rows


def compatible(base, row, method):
    if base["status"] != "emitted" or row["status"] != "emitted":
        return
    assert base["proof"]["writing"] == row["proof"]["writing"]
    if method == "displaced":
        return
    assert base["request"] == row["request"]
    assert base["view"]["original"] == row["view"]["original"]
    if method != "small":
        assert base["proof"] == row["proof"]
    assert row["view"]["positions"] - sum(row["view"]["pictures"]) == base["view"][
        "positions"
    ] - sum(base["view"]["pictures"])


def read(trial, table, old, replay):
    upstream = s.verified("trial", trial)
    sources = entries(upstream["source"])
    previous = s.verified("sources", upstream["source"])["mixed"]
    original, _ = baseline.outputs(
        "predict", "inline", old, previous, sources["mixed"], replay=False
    )
    series = {}
    assert set(table) == set(s.BENCHMARKS)
    for name, items in sources.items():
        assert set(table[name]) == set(s.MODES)
        sets = {}
        for mode in s.MODES:
            rows = outputs(
                trial, upstream, items, name, mode, table[name][mode], replay
            )
            if mode != "full":
                for b, r in zip(sets["full"], rows, strict=True):
                    compatible(b, r, mode)
            elif name == "mixed":
                for b, r in zip(original, rows, strict=True):
                    for k in (
                        "id",
                        "request",
                        "status",
                        "proof",
                        "record",
                        "marks",
                        "packet",
                    ):
                        if b.get(k) != r.get(k):
                            raise ValueError(f"Full grid failed prior replay for {k}")
            sets[mode] = rows
            print(name, mode, len(rows), flush=True)
        series[name] = sets
    return sources, series


def freeze(trial, old, *pins):
    tick = c.start()
    meta = s.verified("trial", trial)
    out = E / "freeze.json"
    s.check_new(out)
    files = dict(meta["bindings"])
    files.update(c.pins([R / "seal.py", s.previous.R / "seal.py"]))
    files[str(E / "trial.json")] = trial
    files[str(s.previous.E / "replies/predict-inline.json")] = old
    table = {n: {} for n in s.BENCHMARKS}
    entries = [(n, k) for n in s.BENCHMARKS for k in s.MODES]
    for (n, k), pin in zip(entries, pins, strict=True):
        table[n][k] = pin
        files[str(E / (collect.receipt(n, k) + ".json"))] = pin
    c.verify(files)
    sources, series = read(trial, table, old, True)
    c.verify(files)
    count = sum(len(v) for r in series.values() for v in r.values())
    assert count == sum(s.BENCHMARKS.values()) * len(s.MODES)
    record = dict(
        bindings=files,
        trial=trial,
        mixed=old,
        source=meta["source"],
        table=table,
        slots=count,
        prior_replayed=len(sources["mixed"]),
        cost=c.cost(tick),
    )
    print("sealed", count, c.save(out, record), flush=True)


def authorized(pin):
    manifest = s.verified("freeze", pin)
    inputs, series = read(
        manifest["trial"], manifest["table"], manifest["mixed"], False
    )
    return manifest, inputs, series


if __name__ == "__main__":
    freeze(*sys.argv[1:])
