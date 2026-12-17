"""Fit the four-layer reader on paired ordinary and contracted writing grids."""

from __future__ import annotations
import gc
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import math

import torch
from safetensors.torch import load_file
from equisymbol.evidence_reader import EvidenceReader
from research.evidence_geometry import train as previous, selection, release, learning as objective
from research.glyph_law.inputs import bounds
from research.question_change import paths as d
from research.reading_transfer import interaction
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.train_stream_glance import signature
from research.stream_legend import sha
from research.visual_phrases import initialize as init, learning as base
from research.visual_support.train import measured
from . import batches as b, course as c, transport as t, audit

PREP = "e9b0e921d04629e17b919b7db39fd4f2dbc16f29862632a6566753df50ede819"
SEAL = "690705418c0bbd7433d3d863e37ed5048c70aa147e4b1623e870c39afdf56bd7"
TRIAL = c.PUBLIC / "trial.json"
ARMS = ("repeat", "contract", "predict")
RATES = (1e-5, 5e-5)
FACTORS = (
    "requests",
    "joint",
    "correct",
    "NLL",
    "divergence",
    "hidden",
    "paired",
    "loss",
    "norm",
    "joint_ok",
    "moved",
)
FILES = ("train", "transport", "course", "audit", "batches")


def paths(arm):
    if arm not in ARMS:
        raise ValueError("Unknown update")
    return c.LOCAL / arm, c.PUBLIC / (arm + ".json")


def bind(chosen):
    check = d.read(audit.OUT, PREP)
    for k, v in check["bindings"].items():
        d.check(Path("research/mark_transport") / k, v)
    assert check["course"] == b.COURSE
    d.check(c.PUBLIC.parent / "inline-reading/sources.json", SEAL)
    short = selection.verify(chosen)
    rel = release.verify(short["release"])
    models = rel["bindings"]["training"]
    teacher = models["deep"]
    current = short["short"]
    assert (
        current in ("posterior", "forecast") and models[current]["assignment"] == teacher["assignment"]
    )
    return dict(
        protocol=c.RULE,
        course=b.COURSE,
        audit=PREP,
        selection=chosen,
        release=short["release"],
        student=current,
        parents={k: models[k] for k in ("deep", current)},
        source=SEAL,
        terms=dict(
            interval=1.0,
            paired=objective.PAIR,
            geometry=objective.IMPROVE,
            divergence=objective.DISTILL,
            temperature=t.g.TEMPERATURE,
            language=objective.LANGUAGE,
        ),
        code={
            str(x): sha(x)
            for x in (
                ["research/mark_transport/" + k + ".py" for k in FILES]
                + [
                    "research/evidence_geometry/geometry.py",
                    "research/evidence_geometry/learning.py",
                    "research/evidence_geometry/selection.py",
                    "research/evidence_geometry/train.py",
                    "research/visual_support/train.py",
                    "research/reading_transfer/interaction.py",
                    "research/visual_phrases/learning.py",
                    "equisymbol/evidence_reader.py",
                    "equisymbol/phrase_reader.py",
                ]
            )
        },
        rates=list(RATES),
        seed=c.SEED,
    )


def restore(meta, arm, device):
    files = meta["parents"][arm]
    raw = d.check(release.header(arm).parent / "reader.safetensors", files["weights"])
    count = d.read(init.OUT, previous.START)["size"]
    model = EvidenceReader(count, depth=release.depth(arm))
    model.load_state_dict(load_file(str(raw)))
    assert (
        signature(model) == files["signature"]
        and init.digest(model.book.codes.cpu()) == files["assignment"]
    )
    return model.to(device)


def pair(meta, device):
    torch.manual_seed(c.SEED)
    teacher = restore(meta, "deep", device).eval().requires_grad_(False)
    learner = restore(meta, meta["student"], device).train()
    opt = base.optimizer(learner)
    for g in opt.param_groups:
        assert g["peak"] in (base.TUNE, base.NEW)
        g["peak"] = RATES[0 if g["peak"] == base.TUNE else 1]
    return teacher, learner, opt


def learn(name, student, teacher, opt, lesson, i):
    clean, view, correct, n, weight, mapping = lesson.batch(i, name != "repeat")
    scale = base.rate(i + 1, len(lesson.sequence))
    for g in opt.param_groups:
        g["lr"] = scale * g["peak"]
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", torch.bfloat16, enabled=correct.is_cuda):
        target, features = teacher.targets(clean)
        predicted = student(view)
    nll, binding, diff = interaction.losses(predicted, view.sizes, correct, n)
    kl, distance = t.transport(predicted, target, features, clean.sizes, mapping, name == "predict")
    per = nll + objective.DISTILL * t.g.TEMPERATURE**2 * kl + objective.IMPROVE * distance
    assert len(weight) == 2 * n
    loss = (weight * per).mean() + objective.PAIR * (weight.reshape(n, 2).mean(-1) * binding).mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
    torch._assert_async(torch.isfinite(loss) & torch.isfinite(norm), "Nonfinite transported objective")
    opt.step()
    with torch.no_grad():
        index = predicted.argmax(-1) - view.sizes[:, 0] * d.SPAN
        eq = ((correct >= 0) & (index[:, None] == correct)).any(1)
        return (
            torch.stack(
                (
                    loss.new_tensor(len(index)),
                    loss.new_tensor(n),
                    eq.sum(),
                    nll.sum(),
                    kl.sum(),
                    distance.sum(),
                    binding.sum(),
                    loss,
                    norm,
                    eq.reshape(n, 2).all(1).sum(),
                    loss.new_tensor(len(index) if mapping is not None else 0),
                )
            )
            .detach()
            .double()
        )


def summary(totals):
    values = dict(zip(FACTORS, totals.cpu().tolist(), strict=True))
    assert all(math.isfinite(x) for x in values.values())
    for key in ("requests", "joint", "correct", "joint_ok", "moved"):
        assert values[key] == int(values[key])
        values[key] = int(values[key])
    return values


def check_batch(course, index):
    """Real collapsed endpoints, padding and all alternative sets against a scalar calculation."""
    clean, altered, labels, n, _, pi = course.batch(index, True)
    regular, _, gold, _, _, identity = course.batch(index, False)
    assert pi is not None and identity is None and torch.equal(regular.marks, clean.marks)
    for q, (start, old), (prompt, new), m, answers in zip(
        gold.tolist(),
        clean.sizes.tolist(),
        altered.sizes.tolist(),
        pi.tolist(),
        labels.tolist(),
        strict=True,
    ):
        assert prompt == start and m[:start] == list(range(start))
        f = m[start : start + old]
        assert f[0] == start and f[-1] == start + new - 1 and new <= old
        assert all(0 <= j - i <= 1 for i, j in zip(f, f[1:]))
        truth = set()
        for a in q:
            if a >= 0:
                i, j = divmod(a, d.SPAN)
                x, y = f[i], f[i + j]
                truth.add((x - start) * d.SPAN + y - x)
        assert {v for v in answers if v >= 0} == truth
    return dict(rows=2 * n, old=int(clean.sizes.sum()), new=int(altered.sizes.sum()), index=index)


def trial(decision):
    tick = perf_counter()
    root = bounds(20, True)
    meta = bind(decision)
    if TRIAL.exists():
        raise FileExistsError("Preserve trial")
    with job(0.79) as run:
        begin = energy(run.gpus)
        course = b.Course(run.device)
        blocks = course.sequence
        # First altered group, longest active page, most lexical sites and most alternate labels.
        ids = [i for i, (_, m) in enumerate(blocks) if m]
        probes = sorted(
            set(
                [ids[0]]
                + [
                    max(ids, key=lambda i: getattr(blocks[i][0], k))
                    for k in ("tokens", "width", "labels")
                ]
                + [max(ids, key=lambda i: len(blocks[i][0].ids) * blocks[i][0].width)]
            )
        )
        real = [check_batch(course, i) for i in probes]
        costs = {}
        steps = len(blocks)
        sampled = sorted(
            set(
                [0, 1, *probes]
                + [i for j in range(20) for i in (2 * (j * steps // 40), 2 * (j * steps // 40) + 1)]
            )
        )
        for name in ARMS:
            base_model, model, opt = pair(meta, run.device)
            first = signature(model)
            learn(name, model, base_model, opt, course, 0)
            torch.cuda.synchronize()
            wall = perf_counter()
            totals = torch.zeros(len(FACTORS), device=run.device, dtype=torch.double)
            for i in sampled:
                totals += learn(name, model, base_model, opt, course, i)
            torch.cuda.synchronize()
            elapsed = perf_counter() - wall
            with TemporaryDirectory(dir=c.LOCAL) as sandbox:
                recorded = previous.export(model, Path(sandbox) / "probe.safetensors")
                assert signature(recorded) == signature(model) != first
            result = summary(totals)
            assert (result["hidden"] > 0) == (name == "predict") and (result["moved"] > 0) == (
                name != "repeat"
            )
            assert (
                signature(base_model) == meta["parents"]["deep"]["signature"]
                and init.digest(model.book.codes.cpu()) == meta["parents"][meta["student"]]["assignment"]
            )
            costs[name] = dict(totals=result, elapsed=elapsed, expected=steps * elapsed / len(sampled))
            del base_model, model, opt, recorded
            gc.collect()
        count = measured(root, tick, run, begin)
        admitted = (
            max(v["expected"] for v in costs.values()) * 1.35 + count["seconds"] < 5200
            and count["allocated"] <= 19 * 2**30
        )
        record = dict(
            bindings=meta,
            roster=course.roster,
            probe=real,
            checks=costs,
            batches=len(sampled),
            cost=count,
            admitted=admitted,
        )
    d.save(TRIAL, record)
    print(admitted, sha(TRIAL), flush=True)


def fit(arm, pin):
    tick = perf_counter()
    root = bounds(20, True)
    trial = d.read(TRIAL, pin)
    meta = trial["bindings"]
    folder, path = paths(arm)
    if not trial["admitted"] or folder.exists() or path.exists() or bind(meta["selection"]) != meta:
        raise ValueError("Require the successful trial and a new destination")
    with job(0.79) as run, TemporaryDirectory(dir=c.LOCAL) as tmp:
        begin = energy(run.gpus)
        course = b.Course(run.device)
        assert course.roster == trial["roster"]
        teacher, model, opt = pair(meta, run.device)
        rounds = len(course.sequence)
        progress = []
        totals = torch.zeros(2, len(FACTORS), device=run.device, dtype=torch.float64)
        for i, (_, edited) in enumerate(course.sequence):
            totals[int(edited)] += learn(arm, model, teacher, opt, course, i)
            if (i + 1) % 500 == 0 or i + 1 == rounds:
                progress.append(
                    dict(
                        step=i + 1,
                        plain=summary(totals[0]),
                        second=summary(totals[1]),
                        seconds=perf_counter() - tick,
                    )
                )
                print(
                    arm,
                    i + 1,
                    progress[-1]["second"]["correct"],
                    round(perf_counter() - tick, 2),
                    flush=True,
                )
        for v in ("plain", "second"):
            x = progress[-1][v]
            assert x["requests"] == 2 * d.PAIRS and x["joint"] == d.PAIRS
            assert (x["hidden"] > 0) == (v == "second" and arm == "predict")
            assert x["moved"] == (2 * d.PAIRS if (v == "second" and arm != "repeat") else 0)
        stage = Path(tmp) / "export"
        stage.mkdir()
        file = stage / "reader.safetensors"
        saved = previous.export(model, file)
        assert signature(teacher) == meta["parents"]["deep"]["signature"]
        assert signature(saved) == signature(model) != meta["parents"][meta["student"]]["signature"]
        codes = init.digest(saved.book.codes)
        assert codes == meta["parents"][meta["student"]]["assignment"]
        report = dict(
            arm=arm,
            trial=pin,
            student=meta["student"],
            steps=rounds,
            roster=course.roster,
            weights=sha(file),
            parameters=saved.inventory(),
            assignment=codes,
            signature=signature(saved),
            checkpoints=progress,
            cost=measured(root, tick, run, begin),
        )
        stage.rename(folder)
    d.save(path, report)
    print(arm, sha(path), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "trial":
        trial(sys.argv[2])
    else:
        fit(*sys.argv[1:])
