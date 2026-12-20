"""Read the terminal SafeTensors file and update log without constructing a model."""

from collections import Counter
from hashlib import sha256
import json
from math import isfinite, prod, isclose
from pathlib import Path
from struct import unpack
import sys

E = Path("evidence/stream-v1/tied-writing")
W = Path(".local/stream-v1/tied-writing/trained")


def read(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"Changed file {path}")
    return json.loads(raw)


def verify(pin):
    fit = read(E / "fit.json", pin)
    trial = read(E / "trial.json", fit["trial"])
    curve = read(E / "curve.json", fit["history"])
    body = trial["runs"][-1]["schedule"]
    assert fit["initial"]["state"] != fit["variant"]["state"]
    with (W / "writer.safetensors").open("rb") as f:
        h = sha256()
        prefix = f.read(8)
        h.update(prefix)
        (size,) = unpack("<Q", prefix)
        head = f.read(size)
        h.update(head)
        tables = json.loads(head)
        meta = tables.pop("__metadata__")
        assert (
            meta["schema"] == "equisymbol/tied-writing/1"
            and meta["teacher"] == fit["teacher"]
        )
        counts = Counter()
        for k, x in sorted(tables.items(), key=lambda kv: kv[1]["data_offsets"]):
            start, stop = x["data_offsets"]
            assert start == f.tell() - size - 8
            assert x["dtype"] == "F32" and stop - start == 4 * prod(x["shape"])
            counts[k.split(".")[0]] += prod(x["shape"])
            while f.tell() < 8 + size + stop:
                blob = f.read(min(1 << 20, 8 + size + stop - f.tell()))
                if not blob:
                    raise EOFError(k)
                h.update(blob)
        assert not f.read(1) and h.hexdigest() == fit["weights"]
        assert sum(counts.values()) == fit["variant"]["parameters"] == 18959718
        assert counts["page"] == 2335872 and counts["layers"] == 15343104
        length = f.tell()
    accum = Counter()
    peak = 0
    for x in curve:
        assert all(isfinite(a) for a in x.values())
        for k in (
            "updates",
            "active",
            "draws",
            "clip_events",
            "seconds",
            "supervised",
            "hint",
            "stroke",
            "page",
        ):
            accum[k] += x[k]
        assert accum["updates"] == x["step"] and 0 < x["updates"] <= 128
        assert isclose(x["supervised"] / x["active"], x["mean"], rel_tol=1e-12)
        peak = max(peak, x["peak"])
    assert all(isclose(v, fit["totals"][k], rel_tol=1e-12) for k, v in accum.items())
    assert (
        body["actions"] == accum["active"]
        and body["updates"] == accum["updates"] == fit["steps"]
    )
    assert body["requests"] == fit["totals"]["requests"]
    (run,) = fit["sessions"]
    assert (
        run["after"] == 0 and run["until"] == fit["steps"] and run["cost"]["swap"] == 0
    )
    b, e = (run[k]["boards"][0] for k in ("begin", "end"))
    assert b["uuid"] == e["uuid"] and b["id"] == e["id"] == 0
    wall = run["cost"]["wall_seconds"]
    assert peak == run["cost"]["allocated"] and peak < 19 << 30 and 0 < wall < 26100
    return dict(
        release=pin,
        measurements=len(curve),
        peak=peak,
        tensors=len(tables),
        bytes=length,
        by_module=counts,
        totals=accum,
        schedule=body["ordered"],
        seconds=wall,
        decisions_per_s=accum["active"] / wall,
        board_j=(e["millijoules"] - b["millijoules"]) / 1000,
        code=sha256(Path(__file__).read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    record = verify(*sys.argv[1:])
    raw = (
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + chr(10)
    ).encode()
    out = E / "terminal_check.json"
    if out.exists():
        assert out.read_bytes() == raw
    else:
        with out.open("xb") as f:
            f.write(raw)
    print(
        record["measurements"],
        record["seconds"],
        record["board_j"],
        record["decisions_per_s"],
        sha256(raw).hexdigest(),
    )
