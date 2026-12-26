"""A four-request branch measurement. Use only after the free run and its recount."""

from __future__ import annotations
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from time import perf_counter
import sys

import numpy as np
import torch

from equisymbol.visual_dialogue import (
    ink_writer,
    prompt,
    question_contrast as paths,
    surface,
    reading_rotation,
    visual_values,
)
from research.ink_prediction import emit, learner, study as old
from research.printed_language import write as pilot
from research.reading_field import study as device
from research.reading_rotation import study as rotations, trial
from research.visual_dialogue import prepare, learn
from . import study as s, grade, project, seal
from .study import c

PROOF = "b8eb980932e55813a2f233376e0c91a430bf2fee6d227c17426390979f64405a"
PLAN = "53a201ef9aade5461bfc4fd2915bd74d9e783414c2afdbfb2844c2e7dd6f2bd0"
THEOREM = "research/formal/FourReadings.lean"
PREFIX = "contrast-"
VIEWS = ("intact", "swap", "type", "type_swap")
DEN = (1 << 149) * surface.SIZE


def ledger(arm):
    if arm not in s.ARMS:
        raise ValueError(arm)
    return s.W / "contrast" / arm


def word(score, address):
    """Exact rank including signed subnormals, on *finite* native f32 scores."""
    if not 0 <= address < surface.SIZE or not np.isfinite(score):
        raise ValueError("Address or score outside physical alphabet")
    a, b = float(score).as_integer_ratio()
    if (1 << 149) % b or float(np.float32(score)) != float(score):
        raise ValueError("Not a binary32 score")
    return a * (DEN // b) - address


def best(row, ids):
    values = row[list(ids)]
    peak = values.max()
    if not np.isfinite(peak):
        raise ValueError("Invalid branch")
    subset = [ids[j] for j in np.flatnonzero(values == peak)]
    return int(min(subset))


def compare(row, fork):
    assert row.dtype == np.dtype("<f4") and row.shape == (surface.SIZE,)
    if (
        not np.isfinite(row[: surface.CONTENT]).all()
        or not np.isfinite(row[list(surface.STOPS)]).all()
    ):
        raise ArithmeticError("Nonfinite legal score")
    x, y = best(row, fork.x), best(row, fork.y)
    g = int(row[: surface.CONTENT].argmax())
    for stop in surface.STOPS:
        if row[stop] > row[g]:
            g = stop
    gap = word(row[x], x) - word(row[y], y)
    assert gap and (gap > 0) == ((row[x], -x) > (row[y], -y))
    return dict(
        x=x,
        y=y,
        g=g,
        rank=str(gap),
        gap=float(row[x]) - float(row[y]),
        tie=bool(row[x] == row[y]),
    )


def clamped(net, request, delta, common):
    """Keep a real singleton causal pass. Earlier forces still use the optical read-back."""
    seen = []

    def inspect(t, logits):
        assert logits.shape == (1, surface.SIZE) and logits.dtype == torch.float32
        if t < len(common):
            logits.fill_(-torch.inf)
            logits[0, common[t]] = 0
        else:
            assert t == len(common) and not seen
            seen.append(logits[0].cpu().numpy().copy())

    (answer,) = ink_writer.write(
        net, [request], delta, limit=len(common) + 1, inspect=inspect
    )
    assert len(seen) == 1 and tuple(answer.feedback[:-1]) == common
    return seen[0], int(answer.feedback[-1])


def open_run(pin):
    recount = s.read("recount", pin)
    assert recount["passed"]
    gradefile = s.read("result", recount["result"])
    recorded = s.read("sealed", gradefile["sealed"])
    arms, data = seal.verified(recorded["arms"])
    panel = s.read("panel", data["panel"])
    rows = list(c.consume(grade.LEDGER, gradefile["private"]))
    labels = c.read(s.W / "annotations.json", panel["annotations"])
    gold = {}
    alphabet = surface.partner().joint.alphabet
    for source in labels:
        if len(source) == 5:
            k, q, a, r, b = source
            replies = tuple(alphabet.encode(z) + (prompt.END,) for z in (a, b))
            assert all(1 < len(z) <= 128 for z in replies)
            assert replies[0] != replies[1] and int(k) not in gold
            gold[int(k)] = replies
    assert list(gold) == [r["id"] for r in panel["cases"]]
    assert len(rows) == recount["responses"] == len(gold) * 12 * len(s.ARMS)
    return recount, arms, data, rows, gold


def selected(cache, arm, output, rows, gold):
    index = {
        (r["article"], r["view"], r["question"]): r for r in rows if r["arm"] == arm
    }
    assert len(index) == len(gold) * 12
    for turn, (addr, ans) in zip(
        cache.turns, seal.walk(cache, arm, output), strict=True
    ):
        v = turn["view"]
        if v not in VIEWS:
            continue
        k = turn["article"]
        q = turn["question"]
        assert addr["id"] == turn["id"]
        r = index[k, v, q]
        assert r["visible"] == addr["record"]["visible"]
        j = q ^ (v in ("swap", "type_swap"))
        target = gold[k]
        pair = paths.branches().pair(target)
        assert pair is not None
        record = dict(
            row=turn["row"],
            article=k,
            view=v,
            q=q,
            expect=j,
            exact=r["exact"],
            t=pair.time,
            depth=pair.depth,
        )
        yield record, turn, target, pair, tuple(ans.feedback)


def probe(net, delta, cache, arm, output, rows, gold, dest):
    wall = perf_counter()
    seen = []
    with ZipFile(
        dest / "branches.zip", "x", compression=ZIP_DEFLATED, compresslevel=1
    ) as z:
        for info, turn, target, fork, actual in selected(
            cache, arm, output, rows, gold
        ):
            ctx = target[0][: fork.time]
            assert ctx == target[1][: fork.time]
            scores, g = clamped(
                net, cache.prompt(turn["variants"]["intact"]), delta, ctx
            )
            choice = compare(scores, fork)
            assert g == choice["g"]
            reach = actual[: fork.time] == ctx
            if reach:
                assert actual[fork.time] == g
            want = info["expect"]
            in_branch = g in (fork.x, fork.y)[want]
            leaf = g == target[want][fork.time]
            assert not leaf or in_branch
            prefer = (int(choice["rank"]) > 0) == (want == 0)
            assert not in_branch or prefer
            encoded = scores.astype("<f4", copy=False).tobytes()
            z.writestr(str(info["row"]), encoded)
            seen.append(
                info
                | choice
                | dict(
                    reached=reach,
                    branch=in_branch,
                    leaf=leaf,
                    prefer=prefer,
                    digest=c.digest(encoded),
                )
            )
            if len(seen) % 32 == 0:
                print(
                    "contrasts",
                    arm,
                    len(seen),
                    round(perf_counter() - wall, 2),
                    flush=True,
                )
    assert len(seen) == len(gold) * 8
    private = c.rows(dest / "forks.jsonl.gz", seen)
    return dict(
        files={"forks.jsonl.gz": private, "branches.zip": c.sha(dest / "branches.zip")},
        requests=len(seen),
        decisions=sum(r["t"] + 1 for r in seen),
        common=max(r["t"] for r in seen),
        reached=sum(r["reached"] for r in seen),
    )


def main(arm, pin):
    dest = ledger(arm)
    if dest.exists():
        raise FileExistsError(dest)
    stage = PREFIX + arm
    t = s.begin(stage, True)
    c.check(s.A / "contrast.md", PLAN)
    module = c.read(s.A / "proof.json", PROOF)["modules"][THEOREM]
    assert module["count"] == 12
    c.check(THEOREM, module["source"])
    rc, arms, data, rows, gold = open_run(pin)
    current = arms[arm]
    bound = rc["bindings"] | s.bind(
        s.path("recount"),
        s.R / "interaction.py",
        s.A / "contrast.md",
        s.A / "proof.json",
        THEOREM,
        c.M / "question_contrast.py",
        c.M / "ink_writer.py",
        c.M / "network.py",
    )
    plane, ink, detail = pilot.checked(current["rotations"], current["values"])
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    gpu = {}
    with TemporaryDirectory(dir=dest.parent) as tmp, project.Cache(data) as cache:
        save = Path(tmp)
        with device.restore(old.FOLDER, gpu) as (net, proc):
            prepare.address(proc)
            learner.classifier(net)
            trial.check_clean(net, plane["base"])
            manager = nullcontext()
            if arm == "plane":
                rotation = reading_rotation.read(
                    "plane", file=rotations.trained("plane"), digest=plane["weights"]
                )
                assert learn.digest(rotation.state_dict()) == plane["terminal"]
                manager = reading_rotation.install(
                    net.model, rotation, origin=plane["base"]
                )
                delta = None
            elif arm == "detail":
                delta = visual_values.read(
                    "detail", detail["weights"], net.lm_head.weight.device
                )
                assert learn.digest(delta.state_dict()) == detail["terminal"]
            else:
                delta = emit.activate(net, arm, ink if arm == "ink" else {})
            with manager:
                report = probe(net, delta, cache, arm, current, rows, gold, save)
            trial.check_clean(net, plane["base"])
        save.rename(dest)
    s.publish(stage, t, bound, arm=arm, recount=pin, gpu=gpu, **report)


if __name__ == "__main__":
    main(*sys.argv[1:])
