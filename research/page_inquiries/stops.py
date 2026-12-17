"""Describe numerical differences and the effect of decoding limits on the original clocks."""

import gzip
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys

HOME = Path(".local/stream-v1/page-inquiries")
PUB = Path("evidence/stream-v1/page-inquiries")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path, key):
    assert digest(path) == key
    return list(map(json.loads, gzip.open(path, "rt", encoding="utf-8")))


def clock(sweeps, take):
    times = [[] for _ in range(3)]
    for x in sweeps:
        if x["index"] in take:
            times[x["sweep"]].append(x["ns"]["total"])
    assert len(take) > 0 and all(len(w) == len(take) for w in times)
    return dict(sum_ns=median([sum(w) for w in times]), session_ns=median([z for w in times for z in w]))


def outcome(path, key):
    assert digest(path) == key
    return json.loads(path.read_bytes())


def contrast(images, timings, group):
    result = {}
    for view in ("sans", "serif"):
        chosen = {
            i
            for i, row in enumerate(images)
            if row["clock"] and row["key"] in group and row["format"] == view
        }
        assert len(chosen) == 32
        capped = {i for i in chosen if any(z["stop"] == "limit" for z in images[i]["replies"])}

        def study(take):
            times = {k: clock(sw, take) for k, sw in timings.items()}
            return dict(
                n=len(take),
                times=times,
                ratio={k: times["qwen"][k] / times["retained"][k] for k in times["qwen"]},
            )

        result[view] = dict(all=study(chosen), capped=len(capped), ended=study(chosen - capped))
    return result


def audit(pin):
    result = outcome(PUB / "result.json", pin)
    keys = result["bindings"]
    qwen = outcome(PUB / "generator.json", keys["qwen"])
    obs = rows(HOME / "generator.gz", qwen["sessions"])
    times = {"qwen": rows(HOME / "generator-clock.gz", qwen["samples"])}
    assert len(obs) == 714 and all(z["verified"] for z in times["qwen"])
    assert {a["stop"] for r in obs for a in r["replies"]} == {"eos", "limit"}
    repeat = {}
    for kind in ("serial", "open", "retained"):
        item = outcome(PUB / (kind + ".json"), keys[kind])
        base = rows(HOME / kind / "sessions.gz", item["files"]["sessions.gz"])
        times[kind] = rows(HOME / kind / "sweeps.gz", item["files"]["sweeps.gz"])
        assert all(
            all(x[k] == y[k] for k in ("questions", "format", "clock", "id", "raster", "key"))
            for x, y in zip(obs, base, strict=True)
        )
        diffs = []
        for x in times[kind]:
            if x["verified"]:
                continue
            a = base[x["index"]]["replies"]
            b = x["change"]["replies"]
            for u, v in zip(a, b, strict=True):
                if u == v:
                    continue
                delta = abs(u["score"] - v["score"])
                assert delta > 0 and u == dict(v, score=u["score"])
                diffs.append(delta)
        assert len(diffs) == item["timed"] - item["repeat"]
        repeat[kind] = dict(
            calls=item["timed"], probability_only=len(diffs), max_delta=max(diffs, default=0.0)
        )
    strata = contrast(obs, times, {"en-reddit", "zh-writing"})
    for k, r in strata.items():
        assert (
            abs(
                r["all"]["ratio"]["sum_ns"]
                - result["decision"]["views"][k]["speed"]["qwen"]["total"]["median_pass_seconds"]
            )
            < 1e-9
        )
    return dict(original=pin, code=digest(Path(__file__)), changes=repeat, views=strata)


if __name__ == "__main__":
    file = PUB / "stops.json"
    answer = audit(*sys.argv[1:])
    with file.open("x") as out:
        json.dump(answer, out, indent=2, allow_nan=False)
        out.write("\n")
    print(digest(file))
