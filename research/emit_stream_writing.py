"""Freeze exact top hypotheses for all seven readers. No held answers or reference bank."""

from __future__ import annotations

import gc
import math
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

from radial.stream_brush import GROUP, SCALE, confidence
from radial.stream_field import walsh
from research.prepare_stream_writing_test import check_label_free
from research.select_stream_packed import frozen
from research.select_stream_writing import restore_net, exact_names, ROUTES
from research.stream_writing_draws import gpu, resources
from research.stream_writing_faces import PUB, LOCAL
from research.train_stream_packed_brush import GROUP as SMALL
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows

IMAGES = "041e1c96941a6c10b7952660b18a60fccc40ee7a85fafdfc2f3e2569a83e095b"
FREEZE = PUB / "freeze.json"
ALL = ROUTES + SMALL
BATCH = 96


def ids(logits):
    scores, labels = logits.topk(6, dim=1)
    ties = (scores[:, 1:] == scores[:, :-1]).any(dim=1)
    if ties.any():
        # Return the earliest index when top-k truncation would make ties arbitrary.
        labels[ties] = logits[ties].argsort(dim=1, descending=True, stable=True)[:, :6]
    return labels[:, :5]


def answers(name):
    assert name in ALL
    return LOCAL / (name + "-read.jsonl.gz")


def source(option):
    paths, metrics, choice = frozen(option)
    items, data = check_label_free(IMAGES)
    assert tuple(paths) == tuple(metrics) == ALL
    pins = dict(
        program=sha(__file__),
        option=option,
        decision=choice[0],
        compact=choice[1],
        thresholds={k: v["threshold"] for k, v in metrics.items()},
        images=IMAGES,
        weights={k: sha(v) for k, v in paths.items()},
    )
    return pins, paths, items, data


def verify(items, rows, t):
    n = 0
    for j, (item, p) in enumerate(zip(items, rows, strict=True)):
        assert j == p["i"] and p["code"] == item["normalized"]
        if item["shape"] is None:
            assert p["top"] == [] and not p["accepted"] and p["empty"]
        else:
            assert not p["empty"] and len(p["top"]) == len(set(p["top"])) == len(p["probabilities"]) == 5
            assert min(p["top"]) >= 0 and max(p["top"]) < 24956
            assert 0 <= p["group_probability"] <= 1 and 0 <= p["style"] <= GROUP
            assert p["probabilities"] == sorted(p["probabilities"], reverse=True)
            assert 0 <= min(p["probabilities"]) <= max(p["probabilities"]) <= 1
            assert math.isclose(
                p["confidence"], p["probabilities"][0] * (1 - p["group_probability"]), abs_tol=1e-13
            )
            assert p["accepted"] == (t is not None and p["style"] != GROUP and p["confidence"] >= t)
        n += 1
    return n


def readout(issued):
    if not __debug__ or not issued or sha(FREEZE) != issued:
        raise ValueError("wrong or incomplete seal")
    header = read(FREEZE)
    pins, _, items, _ = source(header["pins"]["option"])
    assert pins == header["pins"] and tuple(header["models"]) == ALL
    for k, r in header["models"].items():
        assert r["n"] == verify(items, load_rows(answers(k), r["file"]), pins["thresholds"][k])
    return header, items


def shorten(proposal, source, tau, offset):
    blank = source["shape"] is None
    if blank:
        return dict(i=offset, code=source["normalized"], top=[], empty=True, accepted=False)
    top, posterior, mass, detector, p = proposal
    take = tau is not None and detector != GROUP and mass >= tau
    return dict(
        i=offset,
        code=source["normalized"],
        top=top,
        empty=False,
        accepted=take,
        probabilities=posterior,
        group_probability=p,
        confidence=mass,
        style=detector,
    )


@torch.inference_mode()
def run(net, threshold, tiles, items, arm):
    table = exact_names(net)
    checks = 0
    drift = 0.0
    out = []
    for k, b in enumerate(tiles.split(BATCH)):
        start = k * BATCH
        z, style = net.features(b[:, None].float() / 255.0)
        scores = SCALE * F.linear(F.normalize(z.double(), dim=1), table)
        top = ids(scores)
        lab, certainty, group, multiple = confidence(scores, style.double())
        if not torch.equal(lab, top[:, 0]):
            raise ValueError("tie order mismatch")
        if k % 64 == 0:
            field = walsh(F.pad(scores, (0, 65536 - scores.size(1))))
            recovered = walsh(field)[:, : scores.size(1)]
            drift = max(drift, float(abs(scores - recovered).max()))
            assert drift < 1e-9 and torch.equal(ids(recovered), top)
            checks += len(b)
        probability = scores.softmax(-1).gather(1, top)
        for j, proposal in enumerate(
            zip(
                top.tolist(),
                probability.tolist(),
                certainty.tolist(),
                group.tolist(),
                multiple.tolist(),
                strict=True,
            )
        ):
            out.append(shorten(proposal, items[start + j], threshold, start + j))
    n = verify(items, out, threshold)
    return dict(n=n, file=save_rows(answers(arm), out), field_checks=checks, drift=drift)


def emit(option):
    start = time.perf_counter()
    assert not FREEZE.exists() and not any(answers(k).exists() for k in ALL)
    pins, paths, items, data = source(option)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    results = {}
    with gpu() as (owner, cg):
        tiles = torch.from_numpy(np.array(data)).to(owner.device)
        for arm in ALL:
            now = time.perf_counter()
            assert sha(paths[arm]) == pins["weights"][arm]
            net = restore_net(arm, paths[arm]).to(owner.device)
            report = run(net, pins["thresholds"][arm], tiles, items, arm)
            assert verify(
                items, load_rows(answers(arm), report["file"]), pins["thresholds"][arm]
            ) == len(items)
            results[arm] = report | dict(seconds=time.perf_counter() - now)
            print(arm, results[arm], flush=True)
            del net
            gc.collect()
            torch.cuda.empty_cache()
        assert source(option)[0] == pins
        write(FREEZE, dict(pins=pins, models=results, resources=resources(owner, cg, start)))
        print("sealed", sha(FREEZE))


if __name__ == "__main__":
    emit(*sys.argv[1:])
