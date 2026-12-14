"""Read-only checks of exposure, training identity, final tensors and cost.

Uses only the training metadata, snapshots and optimizer checkpoints.
"""

from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from research.stream_legend import sha, read, write

DOCUMENT = Path("evidence/stream-v1/page-encoder/writing")
LOCAL = Path(".local/stream-v1/page-encoder/writing")
SOURCE = Path("research/audit_stream_pens.py")


def collect(manifest, selection):
    n = selection["stages"]
    if n == 0:
        raise ValueError("Only entire training layers are supported")
    selected = manifest["stages"][:n]
    assert len(selected) == n
    sums = Counter()
    views = {}
    for stage in selected:
        sums.update(stage["totals"])
        for source, stats in stage["collections"].items():
            views.setdefault(source, Counter()).update(stats)
    for key in ("inputs", "outputs", "actions", "requests"):
        assert sum(x[key] for x in views.values()) == sums[key]
    assert all(selection[k] == v for k, v in sums.items())
    return dict(views), dict(sums)


def accounting(fit, curve, plan):
    n = fit["steps"]
    assert n == fit["corpus"]["updates"] == curve["step"] == plan["selection"]["updates"]
    assert curve["assessments"][0] == fit["initial"] and curve["assessments"][-1] == fit["final"]
    assert [a["step"] for a in curve["assessments"]] == plan["checks"]
    assert [a["step"] for a in curve["exports"]] == plan["retained"]
    assert fit["selected"] == curve["exports"][-1] and fit["selected"]["step"] == n
    batches = curve["batches"]
    assert [x["step"] for x in batches] == [*range(128, n, 128), n]
    assert sum(x["seconds"] for x in batches) == fit["elapsed_train"]
    totals = Counter()
    events = Counter()
    for row in batches:
        x = row["train"]["observations"]
        size = row["rows"]
        totals.update(size)
        assert x["valid"] == size["actions"] and x["examples"] == x["closes"] == size["requests"]
        assert x["valid"] - x["labels"] - x["selections"] + x["glyphs"] == size["outputs"]
        assert x["accurate_steps"] <= x["valid"]
        assert 0 <= row["train"]["loss"] < math.inf and 0 <= row["train"]["clip_before"] < math.inf
        events.update(
            {key: int(x[key]) for key in ("labels", "selections", "closes", "glyphs", "valid")}
        )
    assert dict(totals) == fit["corpus"]
    assert curve["sessions"] == fit["sessions"]
    end = 0
    meters = []
    for session in curve["sessions"]:
        assert session["start"] == end
        end = session["step"]
        assert all(
            c["swap"] == 0 and c["cgroup_peak"] <= 18 * 2**30 and c["allocated"] <= 19 * 2**30
            for c in session["cost"]
        )
        opening = session["begin"]
        last = session["end"]
        energy = []
        for a, b in zip(opening["boards"], last["boards"], strict=True):
            assert a["id"] == b["id"] and a["uuid"] == b["uuid"]
            assert a["millijoules"] <= b["millijoules"]
            energy.append((b["millijoules"] - a["millijoules"]) / 1e3)
        meters.append(
            dict(
                seconds=last["time"] - opening["time"],
                whole_board_joules=energy,
                kwh=sum(energy) / 3600000,
            )
        )
    assert end == n
    return dict(events), meters


def weights(home, fit, curve):
    last = read(home / "latest.json")
    assert last == fit["latest"] and last["step"] == fit["steps"] and last["schedule"] == fit["schedule"]
    folder = home / f"recovery-{last['step']:06}"
    file = folder / "checkpoint.pt"
    assert read(folder / "receipt.json") == last and sha(file) == last["sha256"]
    for record in curve["exports"]:
        assert sha(home / record["file"]) == record["weights"]
    state = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
    # The final public meter sample follows the last optimizer save.
    prior = state["state"]["sessions"][-1]
    later = curve["sessions"][-1]
    assert prior["end"]["time"] <= later["end"]["time"]
    for key in ("end", "cost"):
        prior[key] = later[key]
    assert state["state"] == curve and len(state["optimizer"]["state"]) == len(state["model"])
    h = sha256()
    count = 0
    path = home / fit["selected"]["file"]
    with safe_open(path, framework="pt", device="cpu") as reader:
        assert set(reader.keys()) == set(state["model"])
        for name, t in state["model"].items():
            assert torch.equal(t, reader.get_tensor(name)) and torch.isfinite(t).all()
            h.update(name.encode())
            h.update(memoryview(t.numpy()).cast("B"))
            count += t.numel()
    for slot in state["optimizer"]["state"].values():
        assert int(slot["step"].item()) == fit["steps"]
        assert all(torch.isfinite(x).all() for x in slot.values())
    assert count == fit["parameters"]["total"] and h.hexdigest() == fit["selected"]["tensors"]
    return dict(
        groups=len(state["model"]),
        parameters=count,
        artifact_bytes=path.stat().st_size,
        optimizer_bytes=file.stat().st_size,
        exports=len(curve["exports"]),
    )


def main(arm, pin):
    if not __debug__ or arm not in ("large", "tied", "separate"):
        raise ValueError("Supply a writer")
    relative = Path("reciprocal") / arm
    doc, home = (
        (DOCUMENT, LOCAL / "writer") if arm == "large" else (DOCUMENT / relative, LOCAL / relative)
    )
    target = doc / "fit-audit.json"
    if target.exists():
        raise FileExistsError(target)
    if sha(doc / "fit.json") != pin:
        raise ValueError("Need the terminal external weight receipt")
    fit = read(doc / "fit.json")
    assert sha(doc / "schedule.json") == fit["schedule"] and sha(doc / "curve.json") == fit["curve"]
    assert sha(DOCUMENT / "batches.json") == fit["batches"]
    schedule = read(doc / "schedule.json")
    curve = read(doc / "curve.json")
    assert curve["schedule"] == fit["schedule"] and schedule["parameters"] == fit["parameters"]
    assert schedule["batches"] == fit["batches"] and schedule["replay"] == fit["replay"]
    for filename, expected in schedule["code"].items():
        assert sha(filename) == expected
    views, total = collect(read(DOCUMENT / "batches.json"), schedule["selection"])
    assert total == fit["corpus"]
    events, meters = accounting(fit, curve, schedule)
    terminal = weights(home, fit, curve)
    record = dict(
        arm=arm,
        fit=pin,
        checker=sha(SOURCE),
        exposure=views,
        totals=total,
        observed=events,
        measurement_intervals=meters,
        terminal=terminal,
        blocks=len(curve["batches"]),
        monitors=len(curve["assessments"]),
    )
    write(target, record)
    print(sha(target), terminal, meters)


if __name__ == "__main__":
    main(*sys.argv[1:])
