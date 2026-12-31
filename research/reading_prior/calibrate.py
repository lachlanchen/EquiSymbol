"""Choose a cutoff without access to development queries or any F1 scores."""

from collections import Counter
import sys
from time import perf_counter
import numpy as np
import torch

from equisymbol.reading_prior import Prefix, thresholds
from research.conditional_reading import project
from research.question_policy import fit
from research.reading_windows import study as windows
from . import study as s
from .study import c

BANK = "calibration.npz"


def cuts():
    inv = c.read(windows.path("course"), s.COURSE)["counts"]["train"]["inventory"]
    counts = Counter()
    for k, v in inv.items():
        counts[k.split("_")[0]] += v
    assert windows.LANG == ("en", "zh") and counts == dict(
        CJRC=32225, DuReader=2470, QuAC=47176, SQuAD=80678
    )
    assert project.census.s.read("course", project.s.MEMORY)["order"]
    return (
        ("story", 107434),
        ("independent", counts["SQuAD"] + counts["DuReader"]),
        ("quac", counts["QuAC"]),
        ("cjrc", counts["CJRC"]),
    )


def readings(index, marks, model, strata):
    base = 0
    dummy = torch.zeros((1, 1), dtype=torch.long)
    for k, n in strata:
        last = None
        for j, (p, _, q, length, y, check) in enumerate(index[base : base + n]):
            assert y == (k == "story")
            if not check:
                last = None
                continue
            current = marks[q : q + length]
            key = torch.from_numpy(current.astype(np.int64, copy=True)).unsqueeze(0)
            if k not in ("quac", "story") or last != p:
                record = Prefix()
            last = p
            v = float(model(dummy, key).item())
            record = record.see(v)
            yield base + j, k, int(y), record.size, v, record.mean
        base += n
    assert base == len(index)


@torch.inference_mode()
def main(plan):
    assert s.PLAN == plan
    tic, b = s.begin(
        "fit",
        s.R / "calibrate.py",
        s.old.R / "project.py",
        s.policy.R / "fit.py",
        windows.path("course"),
        windows.R / "study.py",
        windows.R / "build.py",
        project.census.s.path("course"),
    )
    torch.set_num_threads(1)
    doc = s.old.read("project", s.PROJECT)
    assert doc["verified"] and doc["stats"]["check_pages"] == 1783
    with np.load(s.old.file(doc, project.DATA), allow_pickle=False) as z:
        idx = z["index"]
        marks = z["marks"]
    net = fit.restore(s.policy.read("fit", s.TRAIN))
    strata = cuts()
    start = perf_counter()
    rows = list(readings(idx, marks, net, strata))
    seconds = perf_counter() - start
    assert len(rows) == 13490 and sum(r[2] for r in rows) == 5189
    assert np.array_equal(np.where(idx[:, 5] == 1)[0], [r[0] for r in rows])
    data = [(mean, k, y) for j, k, y, num, v, mean in rows]
    result = thresholds(data)
    for name, rule in [("balanced", result["balanced"]), ("pooled", result["pooled"])]:
        assert rule["total"] == sum((x > rule["threshold"]) != y for x, k, y in data)
    table = s.W / BANK
    assert not table.exists()
    names = "id tag y size value mean".split()
    np.savez_compressed(
        table, **{k: np.array(v) for k, v in zip(names, zip(*rows), strict=True)}
    )
    baseline = {k: sum((x > 0) != y for x, z, y in data if z == k) for k, n in strata}
    s.finish(
        "fit",
        tic,
        b,
        selector=s.TRAIN,
        project=s.PROJECT,
        allocation=strata,
        calls=len(data),
        seconds=seconds,
        prefixes=dict(Counter(str(r[3]) for r in rows)),
        baseline=baseline,
        choice=result,
        files={BANK: c.sha(table)},
    )


if __name__ == "__main__":
    main(sys.argv[1])
