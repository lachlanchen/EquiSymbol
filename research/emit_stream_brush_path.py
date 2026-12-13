"""Run the single calibration-selected candidate on the archived unlabeled recordings."""

from __future__ import annotations
import sys
import time
import torch
import numpy as np
from research import emit_stream_shared_brush as trial
from research import select_stream_brush_path as choice
from research.select_stream_brush_path import ROOT, PUB
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows

OUT = ROOT / "predictions.jsonl.gz"
FREEZE = PUB / "freeze.json"


def inputs(pin):
    r = choice.verify(pin)
    if not r["selected"]:
        raise ValueError("No eligible camera")
    z = r["paths"][r["selected"]]
    items, data = trial.ref.check_label_free(trial.ref.IMAGES)
    pins = dict(
        option=pin,
        model=r["weights"],
        code=sha(__file__),
        scoring=sha(trial.__file__),
        reference=sha(trial.ref.__file__),
        images=trial.ref.IMAGES,
        selected=r["selected"],
        family=z["family"],
        threshold=z["scores"]["threshold"],
    )
    return pins, items, data


def sealed(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Expected a complete release")
    r = read(FREEZE)
    ref, items, _ = inputs(r["pins"]["option"])
    rows = list(load_rows(OUT, r["rows"]))
    assert r["pins"] == ref and trial.ref.verify(items, rows, ref["threshold"]) == 76252
    return r, items, rows


def main(pin):
    assert not FREEZE.exists() and not OUT.exists()
    start = time.perf_counter()
    pins, items, array = inputs(pin)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with trial.gpu() as (run, cg):
        net = choice.network(pins["family"], choice.MODEL).to(run.device)
        rows, check = trial.collect(
            net, torch.from_numpy(np.array(array)).to(run.device), items, pins["threshold"]
        )
        assert pins == inputs(pin)[0] and time.perf_counter() - start < 3600
        write(
            FREEZE,
            dict(pins=pins, rows=save_rows(OUT, rows), **check, cost=trial.resources(run, cg, start)),
        )
        sealed(sha(FREEZE))
        print("sealed", sha(FREEZE), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
