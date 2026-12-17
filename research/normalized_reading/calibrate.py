"""Reduce only training activations. Freeze both starts before either fit."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file

from equisymbol.normalized_reader import Reader, HEADS, WIDTH, INNER
from equisymbol.evidence_reader import EvidenceReader
from research.evidence_geometry import train as old, release as parent, learning
from research.glyph_law.inputs import bounds
from research.question_change import paths as d
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.train_stream_glance import signature
from research.visual_phrases import initialize as init, learning as base
from . import project as p

ROOT = Path("research/normalized_reading/")
PUBLIC = Path("evidence/stream-v1/normalized-reading/")
PRIVATE = Path(".local/stream-v1/normalized-reading/")
DESIGN = "c959916f6a91afba36cbba7471ebaba08535b5a4444243a2d2464b09f4bd9214"
ORIGINAL = "e6cae33ad54cf7efcd3b33b104993a0d1ac26dfa4da30e8baacf7d4314e58314"
ARMS = ("mean", "project")
OUT = PUBLIC / "reduction.json"
BATCHES = 128


def guard(start):
    cost = init.guard(start)
    if cost["allocated"] > 19 * 2**30:
        raise RuntimeError("Device allocation")
    return cost


def binding():
    d.check(PUBLIC / "protocol.md", DESIGN)
    ancestor = parent.verify(ORIGINAL)
    frozen = ancestor["bindings"]["training"]["deep"]
    files = (
        *old.CODE,
        str(ROOT / "project.py"),
        str(ROOT / "calibrate.py"),
        "equisymbol/normalized_reader.py",
    )
    return dict(
        protocol=DESIGN,
        release=ORIGINAL,
        deep=frozen["fit"],
        teacher=frozen["signature"],
        batch_count=BATCHES,
        code={f: d.digest(f) for f in sorted(set(files))},
    )


def teacher(b, device):
    root, path = old.paths("deep")
    state = d.read(path, b["deep"])
    model = EvidenceReader(d.read(init.OUT, old.START)["size"], depth=12)
    model.load_state_dict(load_file(str(d.check(root / "reader.safetensors", state["weights"]))))
    assert signature(model) == state["final"] == b["teacher"]
    return model.eval().requires_grad_(False).to(device)


def seed_path(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return PRIVATE / ("seed-" + arm + ".safetensors")


def starts(old_model, device):
    nets = {}
    base = old_model.state_dict()
    for arm in ARMS:
        net = Reader(len(old_model.book.codes)).to(device)
        state = net.state_dict()
        same = {k: v for k, v in base.items() if v.shape == state[k].shape}
        missing, extra = net.load_state_dict(same, strict=False)
        assert len(missing) == 12 * 6 and not extra
        nets[arm] = net.eval().requires_grad_(False)
    return nets


def quality(model_output, reference, batch):
    field, gold, n = batch
    index = model_output.argmax(-1)
    local = index - learning.g.WIDTH * field.sizes[:, 0]
    hit = ((gold == local[:, None]) & (gold >= 0)).any(-1)
    return torch.stack(
        (
            hit.sum(),
            hit[: 2 * n].reshape(n, 2).all(1).sum(),
            (index == reference.argmax(-1)).sum(),
            torch.isfinite(model_output.max(-1).values).sum(),
        )
    )


def replay(course, teacher, observe, nets, indices, sequence):
    report = {}
    checks = {}
    terms = []
    tot = pairs = 0
    for i in sequence:
        batch = course[i]
        field, gold, n = batch
        valid = field.words != 1
        tot += len(gold)
        pairs += n
        terms.append(valid.sum())
        a = teacher(field)
        for key, projection, norm in p.branches(teacher):
            x, z = observe.activations[key]
            approx = [s.get_submodule(key) for s in nets.values()]
            batch_errors = p.post_error(projection, norm, x, z, valid, indices[key], approx)
            report[key] = report.get(key, 0) + batch_errors
        for k, model in (("deep", teacher), *nets.items()):
            score = model(field) if k != "deep" else a
            checks[k] = checks.get(k, 0) + quality(score, a, batch)
    phrases = int(torch.stack(terms).sum())
    branch = {}
    for k, t in report.items():
        values = t.view(len(nets), 3).tolist()
        assert all(f == 0 and 0 <= error <= upper + 1e-7 for error, upper, f in values)
        branch[k] = {
            a: dict(squared_error=u / phrases, bound=v / phrases)
            for a, (u, v, _) in zip(nets, values, strict=True)
        }
    models = {}
    for k, t in checks.items():
        exact, both, agree, finite = t.tolist()
        assert finite == tot
        models[k] = dict(locations=exact, both=both, teacher_agreement=agree)
    return dict(questions=tot, pairs=pairs, phrases=phrases, models=models, local=branch)


@torch.no_grad()
def calibrate():
    started = perf_counter()
    bounds(20, True)
    if OUT.exists() or any(seed_path(k).exists() for k in ARMS):
        raise FileExistsError("Keep existing starts")
    b = binding()
    with job(0.8) as run:
        before = energy(run.gpus)
        device = run.device
        torch.manual_seed(learning.SEED)
        net = teacher(b, device)
        course = base.Course(old.START, device)
        assert course.roster == d.read(old.paths("deep")[1], b["deep"])["job"]["data"]
        nets = starts(net, device)
        observe = p.Local(net)
        moments = {key: p.Moments(layer.in_features, device) for key, layer, _ in p.branches(net)}
        mass = []
        for i in range(BATCHES):
            field = course[i][0]
            net(field)
            valid = field.words != 1
            mass.append(valid.sum())
            for key, layer, norm in p.branches(net):
                x, z = observe.activations[key]
                moments[key].add(x, z, norm.eps, valid)
        count = int(torch.stack(mass).sum())
        print("positions", count, flush=True)
        indices = {}
        details = {}
        for key, layer, norm in p.branches(net):
            config = (WIDTH, HEADS) if key.endswith("out") else (1, INNER)
            mu, cov = moments[key].covariance()
            keep, maps, info = p.solve(layer.weight, layer.bias, mu, cov, *config)
            p.transplant(net, nets, key, keep, maps)
            details[key] = info
            indices[key] = keep
        PRIVATE.mkdir(parents=True, exist_ok=True)
        raw = PRIVATE / "moments.safetensors"
        if raw.exists():
            raise FileExistsError(raw)
        save_file({k: v.cross.cpu() for k, v in moments.items()}, str(raw))
        files = {}
        for k, m in nets.items():
            path = seed_path(k)
            state = {key: t.detach().cpu().contiguous() for key, t in m.state_dict().items()}
            save_file(state, str(path))
            check = Reader(len(m.book.codes))
            check.load_state_dict(load_file(str(path)))
            assert signature(m) == signature(check)
            assert m.inventory()["floating"] == 11698148 and torch.equal(net.book.codes, m.book.codes)
            files[k] = dict(sha256=d.digest(path), signature=signature(check), bytes=path.stat().st_size)
        print("reduced", flush=True)
        verify = replay(course, net, observe, nets, indices, range(BATCHES, 2 * BATCHES))
        observe.close()
        assert signature(net) == b["teacher"]
        d.save(
            OUT,
            dict(
                bindings=b,
                roster=course.roster,
                active=count,
                batches=[0, BATCHES, 2 * BATCHES],
                moments=d.digest(raw),
                branches=details,
                seeds=files,
                validation=verify,
                before=before,
                after=energy(run.gpus),
                cost=guard(started),
            ),
        )


if __name__ == "__main__":
    calibrate()
