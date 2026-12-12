"""Fit the physical-response likelihood at two widths on an unchanged schedule."""

import argparse
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from safetensors.torch import save_file

from radial.stream_answers import Answers, Narrow
from radial.stream_drawing import Question, resolve
from research.train_stream_drawing import (
    Batches,
    BATCH,
    STEPS,
    SEED,
    DEV,
    FILE,
    expense,
    verify,
    SCHEDULE,
)
from research.seal_stream_whole import checked, STUDY
from research.stream_whole_sources import D, P, write, read, sha
from research.stream_address_objective import labels, log_address

FITTED = P / "fit.json"
ARM = ("original", "narrow")
BASE = "cd73de523d59f8ede9833c14fdedd65428f58a8e5fd00e22c1ac8edd8cc5744f"
SCHED = "99ecc41321b11e8a355118f5b10ef6e908f6c4e207cd671c57b40ae698c4a9df"
ROSTER = "b7a96acf78dc33ebf1950694c9a40f77835551dca0094be1a788af422f996eae"


def sources():
    checked(ROSTER)
    if (
        sha(FILE) != BASE
        or sha(SCHEDULE) != SCHED
        or verify(SCHED)["bindings"] != read(FILE)["bindings"]
    ):
        raise ValueError("Wrong baseline")
    return {
        str(p): sha(p)
        for p in (
            FILE,
            STUDY,
            SCHEDULE,
            P / "plan.md",
            Path("research/train_stream_whole.py"),
            Path("radial/stream_answers.py"),
            Path("research/stream_address_objective.py"),
            Path("tests/test_stream_answers.py"),
            Path("research/train_stream_drawing.py"),
        )
    }


class Ordered(Batches):
    def __init__(self):
        self.supervision = {}
        self.checks = 0
        self.unreachable = 0
        super().__init__(verify(SCHED))

    def create(self, keys, lookup, controls):
        row = super().create(keys, lookup, controls)
        orders = [s[2] for s in keys]
        task = labels(row[-1], orders, row[1].tolist())
        self.checks += len(orders)
        self.unreachable += int((~task.reachable).sum())
        self.supervision[id(row)] = (task, orders)
        return row

    def restart(self):
        self.rng = np.random.default_rng(SEED + 3)


def model(arm, dim):
    if arm not in ARM:
        raise ValueError(arm)
    return Question("ink", dim) if arm == ARM[0] else Narrow(dim)


@torch.inference_mode()
def grade(net, b):
    net.eval()
    correct = 0
    unresolved = 0
    worst = 0
    for row in b.tables["dev"]:
        scores = b.forward(net, row, True).double()
        _, orders = b.supervision[id(row)]
        for j, (n, order, desired) in enumerate(zip(row[1].tolist(), orders, row[-1], strict=True)):
            p = scores[j, :n, : len(order) + 2].softmax(-1).numpy()
            ids = tuple(sorted(order))
            expected = resolve(desired, ids, order)
            guess = Answers(p, ids, order).search()
            worst = max(worst, guess.expanded)
            unresolved += int(not guess.resolved)
            correct += int(guess.resolved and guess.ids == expected)
    return dict(correct=correct, count=DEV, unresolved=unresolved, worst=worst)


def train(b, arm):
    b.restart()
    start, cpu = time.perf_counter(), time.process_time()
    torch.manual_seed(SEED)
    net = model(arm, b.dim)
    torch.manual_seed(SEED + 1)
    for module in (net.scale, net.blocks, net.final):
        for layer in module.modules():
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
    with torch.no_grad():
        net.final[-1].bias[0] = 2.5
    opt = torch.optim.AdamW(net.parameters(), weight_decay=0.015, foreach=True)
    loss = []
    checks = []
    best = None
    dest = D / (arm + ".safetensors")
    if dest.exists():
        raise FileExistsError(dest)
    for j, row in enumerate(b.tables["fit"], 1):
        net.train()
        opt.param_groups[0]["lr"] = (
            0.003 * min(1.0, j / 128) * (0.10 + 0.90 * 0.5 * (1 + math.cos(j * math.pi / STEPS)))
        )
        opt.zero_grad(set_to_none=True)
        scores = b.forward(net, row, False)
        tgt, _ = b.supervision[id(row)]
        nll = -log_address(scores, row[1], tgt).sum() / BATCH
        if not torch.isfinite(nll):
            raise ArithmeticError(f"Bad loss at {j}")
        nll.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        loss.append(float(nll.detach()))
        if j % 256 == 0:
            print(
                arm,
                j,
                round(float(np.mean(loss[-256:])), 6),
                round(time.perf_counter() - start, 2),
                flush=True,
            )
        if j % 1024 == 0:
            step = dict(step=j, nats=float(np.mean(loss[-1024:])), **grade(net, b))
            checks.append(step)
            print(arm, "dev", step, flush=True)
            if best is None or step["correct"] > best["correct"]:
                best = step
                tmp = dest.with_suffix(".part")
                save_file(net.state_dict(), tmp)
                tmp.replace(dest)
    assert j == STEPS and len(checks) == 4
    return dict(
        arm=arm,
        checks=checks,
        best=best,
        dim=b.dim,
        state=sha(dest),
        bytes=dest.stat().st_size,
        count=sum(p.numel() for p in net.parameters()),
        cost=expense(start, cpu),
    )


def main(external):
    if external != ROSTER or FITTED.exists() or any((D / (a + ".safetensors")).exists() for a in ARM):
        raise ValueError("Missing confirmation or existing fit")
    first, cpu = time.perf_counter(), time.process_time()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    binds = sources()
    b = Ordered()
    assert b.checks == STEPS * BATCH + DEV
    arms = {}
    for a in ARM:
        arms[a] = train(b, a)
        write(D / (a + ".json"), arms[a])
    assert binds == sources()
    write(
        FITTED,
        dict(
            arms=arms,
            bindings=binds,
            examples=b.checks,
            only_global=b.unreachable,
            cost=expense(first, cpu),
        ),
    )
    print("Fit", sha(FITTED))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roster")
    main(p.parse_args().roster)
