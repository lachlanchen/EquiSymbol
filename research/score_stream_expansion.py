"""Freeze the order, address and length of every language prediction before comparison."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from safetensors.torch import load_file

from radial.stream_expansion import GROUP, MODES, Expansion, directions
from radial.stream_codec import LIMIT
from research import train_stream_expansion as fit
from research.prepare_stream_expansion import LOCAL, PUBLIC, TABLE
from research.stream_legend import sha, read, write
from research.stream_runtime import job
from research.stream_foreign_features import resources

CARD = PUBLIC / "score.json"
OUTPUT = LOCAL / "scores"
ORDER = "research/score_stream_expansion.py"
EYE = 908352
N = 34840
PREVIOUS = 1371076
BANK = 128 * N


def bindings(pins):
    folds = {k: fit.check(k, pins[k]) for k in MODES}
    old = folds["ordinary"]
    assert all(
        item["draws"] == old["draws"]
        and item["order"] == old["order"]
        and item["addresses"] == old["addresses"]
        for item in folds.values()
    )
    return dict(
        implementation=sha(ORDER),
        corpus=fit.ALIGNED,
        camera=fit.OBS,
        assistant=fit.NATIVE,
        schedule=fit.base.SCHEDULE,
        models=pins,
        inputs=fit.bindings(),
    )


def restore(mode, device):
    _, p = fit.paths(mode)
    net = Expansion(mode)
    net.load_state_dict(load_file(str(p)), strict=True)
    return net.requires_grad_(False).eval().to(device)


@torch.inference_mode()
def emit(sequence, table, visible, model, frozen):
    count = len(sequence.corpus)
    device = sequence.device
    predictions = torch.full((count, GROUP), -1, device=device, dtype=torch.int16)
    present = torch.zeros(count, device=device, dtype=torch.bool)
    start = perf_counter()
    for width, batch in sequence.plan:
        ids, mask = sequence.read(width, batch)
        index = torch.where(ids < 0, N, ids)
        ink = table[index]
        n, pos, logits = model(ink, mask, frozen)
        y = torch.zeros((*n.shape, GROUP), device=device, dtype=torch.int16)
        assert logits.size(1) == LIMIT and torch.isfinite(logits).all()
        y[pos[:, 0], pos[:, 1], pos[:, 2]] = (logits.argmax(-1) + 1).short()
        slots = sequence.locations(width, batch)[mask]
        predictions[slots] = y[mask]
        present[slots] = visible[index[mask]]
        assert torch.equal(y.gt(0).sum(-1), n)
        del logits, y
    assert (predictions >= 0).all()
    return predictions.cpu().numpy().astype("<u2"), present.cpu().numpy(), perf_counter() - start


def fraction(cases, correct):
    return dict(total=int(cases.sum()), correct=int((correct & cases).sum()))


def evaluate(guess, truth, indices, seen, has_id):
    n = truth.shape[0]
    assert truth.shape == guess.shape == (n, GROUP)
    assert np.all(guess <= LIMIT) and np.all(guess[:, 1:].astype(bool) <= guess[:, :-1].astype(bool))
    real = (truth != 0).sum(1)
    slots = (guess != 0).sum(1)
    same = (truth == guess).all(1)
    confusion = np.bincount((5 * real + slots)[has_id], minlength=25).reshape(5, 5)
    strict = same & seen
    counts = (real == slots) & has_id
    accumulated = Counter()
    for i, m in zip(indices["offset"].tolist(), indices["n"].tolist(), strict=True):
        e = i + m
        a = guess[i:e].ravel()
        b = truth[i:e].ravel()
        a = a[a != 0].tolist()
        b = b[b != 0].tolist()
        accumulated.update(
            pieces=1,
            reference=len(b),
            hypothesis=len(a),
            empty=int(not a),
            length=int(len(a) == len(b)),
            edit=Levenshtein.distance(a, b),
            whole=int(a == b),
            exact_cells=int(same[i:e].all()),
            strict_exact=int(strict[i:e].all()),
            whole_on_visible=int(a == b and seen[i:e].all()),
            visible=int(seen[i:e].all()),
        )
    return dict(
        primary=fraction(has_id, same),
        all_visible_required=fraction(np.ones(n, bool), strict),
        with_picture=fraction(seen, same),
        without_picture=fraction(~seen, same),
        unavailable_id=fraction(~has_id, same),
        slots=fraction((truth > 0) & has_id[:, None], guess == truth),
        count=fraction(has_id, real == slots),
        identity_when_count_known=fraction(counts & real.astype(bool), same),
        nonempty=fraction((real > 0) & has_id, same),
        by_count=[fraction(has_id & (real == j), same) for j in range(GROUP + 1)],
        confusion=confusion.tolist(),
        pieces=dict(accumulated),
    )


def choose(metric, params):
    n = metric["ordinary"]["primary"]["total"]
    hits = {name: q["primary"]["correct"] for name, q in metric.items()}
    peak = max(hits.values())
    near = [m for m in MODES[1:] if 200 * (peak - hits[m]) <= n]
    choice = (
        min(near, key=lambda m: (params[m]["total"], -hits[m], MODES.index(m)))
        if near
        else max(MODES, key=hits.__getitem__)
    )
    checks = dict(
        coverage=100 * hits[choice] >= 95 * n, footprint=params[choice]["total"] < PREVIOUS + BANK
    )
    return dict(
        near=near,
        choice=choice,
        checks=checks,
        selected=all(checks.values()),
        camera=EYE,
        candidate=EYE + params[choice]["total"],
        prior_learned=EYE + PREVIOUS,
        prior_fixed=BANK,
        stage="entrance_only",
    )


def verify(pin):
    if not __debug__ or sha(CARD) != pin:
        raise ValueError("Require the terminal entrance scores")
    x = read(CARD)
    assert x["bindings"] == bindings(x["bindings"]["models"])
    assert all(sha(OUTPUT / name) == h for name, h in x["files"].items())
    assert x["decision"] == choose(x["metrics"], x["parameters"])
    return x


def main(*weights):
    t = perf_counter()
    if not __debug__ or OUTPUT.exists() or CARD.exists():
        raise ValueError("Use a first complete run")
    pins = dict(zip(MODES, weights, strict=True))
    identity = bindings(pins)
    data, _ = fit.verify_schedule()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with job(0.82) as run, TemporaryDirectory(dir=LOCAL) as d:
        if run.world != 1 or "4090" not in torch.cuda.get_device_name():
            raise RuntimeError("Use one 4090")
        dev = run.device
        folder = Path(d)
        vision = load_file(str(fit.base.FEATURES_DIR / "dev.safetensors"), device=str(dev))
        table = torch.zeros(N + 1, 384, device=dev)
        seen = torch.zeros(N + 1, dtype=torch.bool, device=dev)
        table[vision["indices"]] = vision["measurements"].float()
        seen[vision["indices"]] = True
        seq = fit.Batches(dev, fit=False)
        frozen = directions(fit.native("cpu").dic()).to(dev)
        params = {}
        times = {}
        for mode in MODES:
            net = restore(mode, dev)
            params[mode] = net.parameters_by_part()
            pred, mask, elapsed = emit(seq, table, seen, net, frozen if mode == "tied" else None)
            times[mode] = elapsed
            pred.tofile(folder / (mode + ".u16"))
            if mode == "ordinary":
                mask.tofile(folder / "visible.bool")
            else:
                assert np.array_equal(mask, np.fromfile(folder / "visible.bool", dtype=bool))
            print("emitted", mode, elapsed, flush=True)
        files = {k.name: sha(k) for k in sorted(folder.iterdir())}
        gold = np.fromfile(TABLE / "dev.u16", dtype="<u2").reshape(-1, GROUP)
        has_id = seq.corpus.cpu().numpy() != 65535
        assert has_id.sum() == sum(data["dev"]["starts"][1])
        metrics = {}
        for mode in MODES:
            guess = np.fromfile(folder / (mode + ".u16"), dtype="<u2").reshape(-1, GROUP)
            metrics[mode] = evaluate(guess, gold, seq.rows, mask, has_id)
        decision = choose(metrics, params)
        assert identity == bindings(pins) and files == {k.name: sha(k) for k in sorted(folder.iterdir())}
        cost = resources(t)
        assert (
            cost["wall_seconds"] < 14400
            and cost["cgroup_peak"] < 20 * 2**30
            and cost["allocated"] < 21 * 2**30
            and not cost["swap"]
        )
        folder.rename(OUTPUT)
        write(
            CARD,
            dict(
                bindings=identity,
                metrics=metrics,
                decision=decision,
                parameters=params,
                files=files,
                seconds=times,
                cost=cost,
            ),
        )
        print("score", sha(CARD), decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
