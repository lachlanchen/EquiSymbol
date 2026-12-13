"""One sealed output per new reader input, with no evaluation-label join."""

from __future__ import annotations
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from radial.stream_brush import confidence, SCALE
from radial.stream_field import walsh
from radial.stream_shared_brush import restore
from research.select_stream_shared_brush import verify
from research.train_stream_shared_brush import ROOT, PUB
from research import emit_stream_writing as ref
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from research.stream_writing_draws import gpu, resources

OUTPUT = ROOT / "emissions.jsonl.gz"
FREEZE = PUB / "freeze.json"


def inputs(pin):
    model, report = verify(pin)
    threshold = report["small"]["refit"]["threshold"]
    items, data = ref.check_label_free(ref.IMAGES)
    pins = dict(
        option=pin,
        program=sha(__file__),
        reference_program=sha("research/emit_stream_writing.py"),
        weights=sha(model),
        threshold=threshold,
        images=ref.IMAGES,
    )
    return pins, model, items, data


def sealed(pin):
    if not pin or not __debug__ or sha(FREEZE) != pin:
        raise ValueError("joint seal required")
    info = read(FREEZE)
    pins, _, items, _ = inputs(info["pins"]["option"])
    assert info["pins"] == pins
    values = list(load_rows(OUTPUT, info["predictions"]))
    assert ref.verify(items, values, pins["threshold"]) == info["rows"] == 76252
    return info, items, values


@torch.inference_mode()
def collect(net, x, items, threshold):
    out = []
    table = ref.exact_names(net)
    checked = 0
    drift = 0.0
    for k, b in enumerate(x.split(ref.BATCH)):
        z, style = net.features(b[:, None].float() / 255.0)
        scores = SCALE * F.linear(F.normalize(z.double(), dim=1), table)
        top = ref.ids(scores)
        lab, mass, group, probability = confidence(scores, style.double())
        assert torch.equal(lab, top[:, 0])
        if k % 64 == 0:
            field = walsh(F.pad(scores, (0, 65536 - scores.size(1))))
            back = walsh(field)[:, : scores.size(1)]
            drift = max(drift, float(abs(scores - back).max()))
            assert drift < 1e-9 and torch.equal(top, ref.ids(back))
            checked += len(b)
        steps = zip(
            top.tolist(),
            scores.softmax(-1).gather(1, top).tolist(),
            mass.tolist(),
            group.tolist(),
            probability.tolist(),
            strict=True,
        )
        for p in steps:
            i = len(out)
            out.append(ref.shorten(p, items[i], threshold, i))
    assert ref.verify(items, out, threshold) == 76252
    return out, dict(field_checks=checked, maximum=drift)


def run(pin):
    assert not OUTPUT.exists() and not FREEZE.exists()
    start = time.perf_counter()
    pins, path, items, data = inputs(pin)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with gpu() as (owner, cg):
        net = restore(path, 24956).eval().requires_grad_(False).to(owner.device)
        out, checks = collect(
            net, torch.from_numpy(np.array(data)).to(owner.device), items, pins["threshold"]
        )
        sig = save_rows(OUTPUT, out)
        assert pins == inputs(pin)[0] and sha(OUTPUT) == sig
        write(
            FREEZE,
            dict(pins=pins, predictions=sig, rows=len(out), **checks, cost=resources(owner, cg, start)),
        )
        sealed(sha(FREEZE))
        print("sealed", sha(FREEZE), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
