"""Choose a directional veto using only first calibration scans and the contents-page failure."""

from pathlib import Path
import time
from collections import Counter
from research.check_stream_folio_gate import (
    ROOT,
    TEMP,
    FREEZE,
    load_rows,
    checked,
    development,
    sha,
    write,
    pages,
    receipt,
    cpu,
    sources,
    acquire,
)
from radial.stream_read_direction import ratio

AXIS = "8b070716e5311e35756f9f24d34b062e11bf9db652c12928e6c9581a2d6a064f"
PRIOR = "e35b109c66a72b2a335185f037ed4d3e83667ecf87213cb981b55095247a17f8"
TRIAL = ROOT / "axis-choice.json"
SENSOR = Path("radial/stream_read_direction.py")
MAXIMA = (0.80, 0.95, 1.10, 1.25, 1.40, 1.55)


def earlier():
    if sha(ROOT / "axis.md") != AXIS:
        raise ValueError("Unexpected change to the proposal")
    priority = checked(ROOT / "priority.json", PRIOR)
    result = checked(FREEZE, priority["source"])
    dev = development(result["selection"])
    threshold = dev["choice"]["selected"]["level"]
    assert threshold is not None and dev["choice"]["admitted"]
    return priority, result, dev, threshold


def decide(training):
    trials = []
    for limit in MAXIMA:
        counts = Counter(
            row["role"]
            for row in training
            if row["base"] and row["ratio"] is not None and row["ratio"] <= limit
        )
        trials.append(
            dict(limit=limit, positive=counts["dev"], error=counts["error"], control=counts["control"])
        )
    winner = next((r for r in reversed(trials) if not r["error"] and not r["control"]), None)
    return dict(trials=trials, winner=winner, qualified=bool(winner and winner["positive"] >= 18))


def bindings():
    return {p.name: sha(p) for p in (ROOT / "axis.md", ROOT / "priority.json", SENSOR, Path(__file__))}


def calibrate():
    t = time.perf_counter()
    cg = cpu()
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    settings = bindings()
    earlier_result, _, dev, threshold = earlier()
    old = load_rows(TEMP / "development.jsonl.gz", dev["rows"])
    training = []
    for row, (src, page) in zip(old, pages("dev"), strict=True):
        if row["sha"] != src["sha"]:
            raise ValueError("different source image")
        base = row["layout"]["strength"] >= threshold
        kind = "dev" if row["positive"] else "control"
        training.append(
            dict(role=kind, source=src["sha"], base=base, ratio=ratio(page) if base else None)
        )
    (specific,) = earlier_result["result"]["unexpected"]
    fail = sources()[specific["domain"]][specific["ordinal"]]
    if fail["png"] != specific["sha"] or len(training) != 302:
        raise ValueError("unexpected earlier group")
    training.append(dict(role="error", source=specific["sha"], base=True, ratio=ratio(acquire(fail))))
    choice = decide(training)
    assert bindings() == settings
    write(
        TRIAL,
        dict(
            settings=settings,
            prior_threshold=threshold,
            training=[r for r in training if r["base"]],
            examined=len(training),
            choice=choice,
            resources=receipt(cg, t),
        ),
    )
    print(sha(TRIAL), choice, training[-1])


def qualify(pin):
    earlier()
    spec = checked(TRIAL, pin)
    if (
        spec["settings"] != bindings()
        or decide(spec["training"]) != spec["choice"]
        or not spec["choice"]["qualified"]
    ):
        raise ValueError("no setting qualifies")
    return spec["prior_threshold"], spec["choice"]["winner"]["limit"]


if __name__ == "__main__":
    calibrate()
