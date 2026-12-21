"""Teach a decision on actual visual proposals and calibrate only on qualified hits."""

from __future__ import annotations
from hashlib import sha256
from time import perf_counter
import math
import sys
import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
from equisymbol import quote_or_silence as s
from equisymbol.geometry_system import reconstruct
from equisymbol.phrase_runs import Lexicon
from research.stream_runtime import job
from research.stream_legend import read, sha, write
from research.train_stream_corpus import energy
from research.visual_support.read import Course
from . import source as c


STEPS = 4096
METHOD = "4d8ed8184b7f04f644e601375d0956da3cdbed5b439e3c6e3cac400d32cabb6c"
RATES = (3e-5, 3e-4)
BASE_SIZE = 31165916
MODELS = c.PRIVATE / "models"
CAL = c.PRIVATE / "calibration.npz"
SCORES = ("confidence", "all", "separated", "all_presence", "separated_presence")


def settings(source, method):
    assert method == c.PIN(c.OUT / "method.md", METHOD)
    c.verify(source)
    return dict(
        source=source,
        method=method,
        reader=c.READER,
        seed=c.SEED,
        rates=list(RATES),
        steps=STEPS,
        code=c.ENGINE(
            c.HERE / "train.py",
            c.HERE / "source.py",
            c.MODEL,
            "research/visual_support/read.py",
            "equisymbol/evidence_reader.py",
            "equisymbol/geometry_system.py",
            "equisymbol/phrase_reader.py",
            "equisymbol/phrase_system.py",
            "equisymbol/phrase_execution.py",
            "equisymbol/phrase_runs.py",
            "equisymbol/phrase_runs.cpp",
            "radial/stream_image_pointer.py",
            "research/stream_runtime.py",
            "research/train_stream_corpus.py",
            "research/glyph_law/inputs.py",
        ),
    )


def usage(cg, t0, work, opened):
    torch.cuda.synchronize()
    after = energy(work.gpus)
    report = c.receipt(cg, t0)
    report.update(
        gpu=work.usage(),
        before=opened,
        after=after,
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )
    if "boards" in opened and "boards" in after:
        a, b = opened["boards"][0], after["boards"][0]
        assert a["uuid"] == b["uuid"] and b["millijoules"] >= a["millijoules"]
        report["board_joules"] = (b["millijoules"] - a["millijoules"]) / 1000
    assert (
        work.world == 1
        and report["swap_bytes"] == 0
        and report["allocated"] <= 22.8 * 2**30
        and report["seconds"] < 7200
    )
    return report


def core(device):
    spec = c.admit(s.DEEP, s.READER)

    def asset(key):
        d = spec["files"][key]
        file = s.DEEP.parent / d["path"]
        c.PIN(file, d["sha256"])
        return file

    info = read(asset("phrases"))
    lexicon = Lexicon(info["keys"], info["scores"])
    reader = reconstruct(len(info["scores"]), load_file(str(asset("reader")))).to(
        device
    )
    assert len(reader.layers) == 12 and spec["parameters"] == BASE_SIZE
    return reader, lexicon


def load(device, part):
    reader, lexicon = core(device)
    data = Course(part, c.base.dataset(c.COURSE), lexicon, device)
    assert data.n == {"train": 83148, "calibration": 658}[part]
    return reader, data


def signature(model):
    stamp = sha256()
    for name, x in sorted(model.state_dict().items()):
        stamp.update(repr((name, tuple(x.shape), str(x.dtype))).encode())
        stamp.update(x.detach().cpu().contiguous().numpy().tobytes())
    return stamp.hexdigest()


def create(reader, device):
    torch.manual_seed(c.SEED)
    head = s.Decision().initialize(reader).to(device)
    groups = [list(head.tail.parameters()), [head.mark, *head.readout.parameters()]]
    size = sum(p.numel() for p in head.parameters())
    assert size == sum(p.numel() for g in groups for p in g) and all(
        p.requires_grad for g in groups for p in g
    )
    opt = torch.optim.AdamW(
        [dict(params=g, lr=lr) for g, lr in zip(groups, RATES, strict=True)],
        weight_decay=0.01,
        fused=device.type == "cuda",
    )
    return (
        head,
        opt,
        dict(
            initial=signature(head),
            trainable=size,
            frozen=BASE_SIZE,
            total=BASE_SIZE + size,
        ),
    )


def arrange(data, arm):
    with np.load(c.PRIVATE / "schedule.npz", allow_pickle=False) as bank:
        ids = bank[arm].astype(np.int64)
    assert ids.shape == (STEPS, 32) and 0 <= ids.min() <= ids.max() < data.n
    lengths = data.queries["q"] + data.queries["p"]
    n = data.words.shape[1]
    used = torch.arange(1, n + 1, device=data.device)
    width = ((data.words != 1) * used).amax(1).cpu().numpy()
    data.plan = [
        (row, int(t), int(w))
        for row, t, w in zip(ids, lengths[ids].max(1), width[ids].max(1), strict=True)
    ]
    return dict(
        order=sha256(ids.tobytes()).hexdigest(),
        rows=ids.size,
        distinct=len(np.unique(ids)),
        marks=int(lengths[ids].sum()),
        runs=int(width[ids].sum()),
        max_marks=int(lengths[ids].max()),
        max_runs=int(width[ids].max()),
    )


def labels(view, field, gold):
    relative = view.site - field.sizes[:, 0] * s.INTERVAL
    return torch.where(gold < 0, 2, (relative != gold).long())


def rate(k):
    if not 1 <= k <= STEPS:
        raise ValueError("Wrong update")
    return (
        k / 256
        if k <= 256
        else 0.55 + 0.45 * math.cos(math.pi * (k - 256) / (STEPS - 256))
    )


def step(reader, head, opt, batch, gold, index, *, check=False):
    view = s.locate(reader, batch)
    cuda = batch.words.is_cuda
    if check:
        with torch.no_grad(), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=cuda
        ):
            raw = reader(batch)
            j = raw.argmax(1)
            assert torch.equal(view.site, j)
            logp = raw.gather(1, j[:, None]) - raw.logsumexp(1, keepdim=True)
            torch.testing.assert_close(view.log_mass, logp, rtol=1e-5, atol=2e-5)
        assert (view.focus.sum(1) == (view.site % s.INTERVAL + 1)).all()
        assert (view.query.sum(1) == batch.sizes[:, 0]).all()
    y = labels(view, batch, gold)
    opt.zero_grad(set_to_none=True)
    for lr, group in zip(RATES, opt.param_groups, strict=True):
        group["lr"] = lr * rate(index)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
        prediction = head(view)
    loss = F.cross_entropy(prediction.float(), y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
    if check:
        assert (
            norm.isfinite()
            and norm > 0
            and all(p.grad is None for p in reader.parameters())
        )
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in head.parameters()
        )
    opt.step()
    wins = (prediction.detach().argmax(1) == y).sum()
    return torch.stack([loss.detach(), norm, wins, *[(y == i).sum() for i in range(3)]])


def verify_rows(rows):
    assert np.isfinite(rows).all() and (rows[:, 3:].sum(1) == 32).all()
    return dict(
        cross_entropy=float(rows[:, 0].mean()),
        max_gradient=float(rows[:, 1].max()),
        correct_class=int(rows[:, 2].sum()),
        truth=rows[:, 3:].sum(0).astype(int).tolist(),
    )


def trial(reader, data):
    before = signature(reader)
    trials = {}
    for arm in c.ARMS:
        schedule = arrange(data, arm)
        head, opt, initial = create(reader, data.device)
        checks = []
        # Stress the largest real run widths, then ordinary rows.
        for j, k in enumerate(
            [max(range(STEPS), key=lambda n: data.plan[n][2]), 0, 1, 2], 1
        ):
            ids, batch = data.batch(k)
            checks.append(step(reader, head, opt, batch, data.gold[ids], j, check=True))
        assert initial["initial"] != signature(head) and signature(reader) == before
        trials[arm] = dict(
            schedule=schedule,
            initial=initial,
            summary=verify_rows(torch.stack(checks).cpu().numpy()),
        )
        del opt, head
    restored, _, check = create(reader, data.device)
    assert (
        all(m["initial"] == check for m in trials.values())
        and signature(restored) == check["initial"]
    )
    return dict(trials=trials, initial=check, base=before, restored=True)


def trained(arm, pin, binding, trial_sha, first=None):
    release = c.admit(c.OUT / ("fit-" + arm + ".json"), pin)
    assert (
        release["bindings"] == binding
        and release["trial"] == trial_sha
        and release["arm"] == arm
    )
    assert release["before"] == release["after"] and release["steps"] == STEPS
    assert release["first"] == first
    c.PIN(MODELS / (arm + ".safetensors"), release["weights"])
    return release


def run_fit(reader, data, arm, bindings, pins):
    assert len(pins) == (1 if arm == "all" else 2)
    trial = c.admit(c.OUT / "trial.json", pins[0])
    assert (
        trial["bindings"] == bindings
        and trial["restored"]
        and trial["base"] == signature(reader)
    )
    if arm == "separated":
        first = trained("all", pins[1], bindings, pins[0])
        assert first["initial"] == trial["initial"]
    path = MODELS / (arm + ".safetensors")
    if path.exists():
        raise FileExistsError(path)
    schedule = arrange(data, arm)
    head, opt, initial = create(reader, data.device)
    assert schedule == trial["trials"][arm]["schedule"] and initial == trial["initial"]
    rows = []
    count = []
    start = perf_counter()
    for k in range(STEPS):
        ids, batch = data.batch(k)
        rows.append(step(reader, head, opt, batch, data.gold[ids], k + 1))
        if (k + 1) % 256 == 0:
            m = torch.stack(rows).cpu().numpy()
            count.append(
                dict(update=k + 1, seconds=perf_counter() - start, **verify_rows(m))
            )
            print(arm, count[-1], flush=True)
            rows = []
    assert not rows and len(count) == 16
    assert (
        all(x.isfinite().all() for x in head.parameters())
        and signature(reader) == trial["base"]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(head.state_dict(), str(path))
    weights = sha(path)
    final = signature(head)
    assert (
        final != initial["initial"]
        and signature(s.restore(path, weights, data.device)) == final
    )
    return dict(
        arm=arm,
        trial=pins[0],
        first=pins[1] if len(pins) > 1 else None,
        steps=STEPS,
        schedule=schedule,
        initial=initial,
        before=trial["base"],
        after=signature(reader),
        history=count,
        signature=final,
        weights=weights,
        bytes=path.stat().st_size,
    )


@torch.no_grad()
def calibration(reader, data, heads):
    stats = {k: torch.full((data.n,), float("nan"), device=data.device) for k in SCORES}
    truth = torch.full((data.n,), -1, device=data.device, dtype=torch.long)
    seen = torch.zeros_like(truth)
    for i in range(len(data.plan)):
        ids, batch = data.batch(i)
        view = s.locate(reader, batch)
        truth[ids] = labels(view, batch, data.gold[ids])
        seen[ids] += 1
        stats["confidence"][ids] = view.log_mass[:, 0].exp()
        for name, head in heads.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a, b = s.odds(head(view))
            stats[name][ids] = a
            stats[name + "_presence"][ids] = b
    assert truth.min() >= 0 and (seen == 1).all()
    languages = data.rows[:, 0]
    stats = {k: x.cpu().numpy() for k, x in stats.items()}
    t = truth.cpu().numpy()
    lang = languages.cpu().numpy()
    rules = {k: s.threshold(v, t, lang) for k, v in stats.items()}
    return dict(truth=t, languages=lang, **stats), rules


def fit_calibration(reader, data, bindings, pins):
    assert len(pins) == 3 and not CAL.exists()
    trial, all_pin, sep_pin = pins
    a = trained("all", all_pin, bindings, trial)
    b = trained("separated", sep_pin, bindings, trial, all_pin)
    assert (
        a["initial"] == b["initial"] and signature(reader) == a["after"] == b["after"]
    )
    heads = {
        name: s.restore(MODELS / (name + ".safetensors"), meta["weights"], data.device)
        for name, meta in zip(c.ARMS, (a, b), strict=True)
    }
    records, rules = calibration(reader, data, heads)
    with CAL.open("xb") as f:
        np.savez(f, **records)
    return dict(
        reader=c.READER,
        weights=b["weights"],
        control=a["weights"],
        stages=list(pins),
        rules=rules,
        observations=sha(CAL),
        parameters=b["initial"]["total"],
    )


def release(pin):
    book = c.admit(MODELS / "calibration.json", pin)
    b = book["bindings"]
    assert settings(b["source"], b["method"]) == b
    trial, first, second = book["stages"]
    a = trained("all", first, b, trial)
    z = trained("separated", second, b, trial, first)
    assert (
        book["reader"] == c.READER
        and book["weights"] == z["weights"]
        and book["control"] == a["weights"]
    )
    c.PIN(CAL, book["observations"])
    with np.load(CAL, allow_pickle=False) as f:
        assert book["rules"] == {
            k: s.threshold(f[k], f["truth"], f["languages"]) for k in SCORES
        }
    return book


def main(mode, src, method, *pins):
    start = perf_counter()
    cg = c.bounds(20, True)
    b = settings(src, method)
    out = c.OUT / (("fit-" + mode if mode in c.ARMS else mode) + ".json")
    if out.exists():
        raise FileExistsError(out)
    with job(0.94) as w:
        begin = energy(w.gpus)
        reader, data = load(
            w.device, "calibration" if mode == "calibration" else "train"
        )
        if mode == "trial":
            assert not pins
            result = trial(reader, data)
        elif mode in c.ARMS:
            result = run_fit(reader, data, mode, b, pins)
        elif mode == "calibration":
            result = fit_calibration(reader, data, b, pins)
        else:
            raise ValueError(mode)
        counts = usage(cg, start, w, begin)
    assert b == settings(src, method)
    result.update(bindings=b, cost=counts)
    if mode == "calibration":
        file = MODELS / out.name
        if file.exists():
            raise FileExistsError(file)
        write(file, result)
    write(out, result)
    if mode == "calibration":
        assert release(sha(out)) == result
    print(mode, sha(out), counts, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
