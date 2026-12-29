"""Matched exposure, single versus within-passage supervision, and fixed readout calibration."""

import math
from time import perf_counter
import sys
from safetensors.torch import save
import numpy as np
import torch
from . import roster, study as s, extract
from .study import c, model

STEPS = 4096
BATCH = 256
CHECK = "calibration.npz"
ORDER = "plan.npy"


def cycle(rng, rows, shape):
    total = math.prod(shape)
    if not len(rows):
        raise ValueError("Empty group")
    return np.concatenate(
        [rng.permutation(rows) for _ in range(math.ceil(total / len(rows)))]
    )[:total].reshape(shape)


def schedule(language, truth, page, kept, steps=STEPS):
    rng = np.random.default_rng(s.SEED)
    body = []
    count = []
    for lang in (0, 1):
        for flag in (False, True):
            subset = kept[(language[kept] == lang) & ((truth[kept] == 2) == flag)]
            body.append(cycle(rng, subset, (steps, 32)))
            count.append(len(subset))
    hits = {}
    misses = {}
    for i in kept:
        k = int(page[i])
        if truth[i] == 0:
            hits.setdefault(k, []).append(i)
        if truth[i] == 2:
            misses.setdefault(k, []).append(i)
    shared = sorted(set(hits) & set(misses))
    slot = cycle(rng, shared, (steps, 64))

    def member(options):
        # Uniform on the Cartesian product within each selected passage.
        return np.array(
            [options[x][rng.integers(len(options[x]))] for x in slot.ravel()]
        ).reshape(slot.shape)

    full = np.column_stack([*body, member(hits), member(misses)]).astype("<i4")
    assert (page[full[:, 128:192]] == page[full[:, 192:]]).all()
    assert (truth[full[:, 128:192]] == 0).all() and (truth[full[:, 192:]] == 2).all()
    assert np.isin(full, kept).all()
    observed = np.unique(full[:, 128:], axis=None)
    pairs = np.column_stack((full[:, 128:192].ravel(), full[:, 192:].ravel()))
    summary = {}
    for j, k in enumerate(("en", "zh")):
        same = [p for p in shared if language[hits[p][0]] == j]
        actual = pairs[language[pairs[:, 0]] == j]
        summary[k] = dict(
            passages=len(same),
            eligible=sum(len(hits[p]) * len(misses[p]) for p in same),
            exposures=len(actual),
            distinct=len(np.unique(actual, axis=0)),
        )
    return full, dict(
        population=count,
        paired=summary,
        distinct=int(len(observed)),
        updates=steps,
        single=128 * steps,
        pairs=len(pairs),
        plan=c.digest(full.tobytes()),
    )


def weight(arm):
    return arm + ".safetensors"


def inputs(pin):
    rec = s.read("extract", pin)
    corpus = s.read("roster", rec["roster"])
    with np.load(s.file(rec, s.OBS), allow_pickle=False) as states:
        data = {k: states[k] for k in states.files}
    with np.load(s.file(corpus, roster.TRAIN), allow_pickle=False) as sets:
        indices, info = schedule(
            sets["language"], data["truth"], sets["group"], sets["kept"]
        )
    device = {
        k: torch.from_numpy(v).to("cuda")
        for k, v in data.items()
        if "proposed" not in k
    }
    return device, indices, info


def train(arrays, order, arm):
    t = perf_counter()
    torch.manual_seed(s.SEED)
    net = model.Probe().to("cuda").train()
    size = sum(p.numel() for p in net.parameters())
    assert size < 1_000_000
    before = extract.prev.signature(net)
    optim = torch.optim.AdamW(
        net.parameters(), lr=0.0005, fused=True, weight_decay=0.01
    )
    beta = 0.0 if arm == "single" else 0.5
    steps = []
    for num, ids in enumerate(order.unbind(0), 1):
        scale = (
            num / 256
            if num <= 256
            else 0.55 + 0.45 * math.cos(math.pi * (num - 256) / (STEPS - 256))
        )
        optim.param_groups[0]["lr"] = 0.0005 * scale
        optim.zero_grad(set_to_none=True)
        y = arrays["truth"][ids[:128]]
        lang = arrays["lang"][ids[:128]]
        logits = net(arrays["x"][ids])
        loss, parts = model.objective(logits, y, lang, beta)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optim.step()
        steps.append(torch.cat((parts, torch.stack((loss.detach(), norm)))))
        if num % 1024 == 0:
            print(
                arm, num, round(perf_counter() - t, 2), float(steps[-1][-2]), flush=True
            )
    history = torch.stack(steps).cpu().numpy()
    assert (
        np.isfinite(history).all()
        and len(history) == STEPS
        and np.min(history[:, 4]) > 0
    )
    assert before != extract.prev.signature(net)
    log = dict(
        seconds=perf_counter() - t,
        initial=before,
        trainable=size,
        final=extract.prev.signature(net),
        history=[
            dict(
                single=float(g[:, 0].mean()),
                language=float(g[:, 1].mean()),
                ranking=float(g[:, 2].mean()),
                objective=float(g[:, 3].mean()),
                maximum_gradient=float(g[:, 4].max()),
            )
            for g in np.split(history, 8)
        ],
    )
    return net.requires_grad_(False).eval(), log


def calibrate(outputs, data):
    truth = data["cal_truth"].cpu().numpy()
    lang = data["cal_lang"].cpu().numpy()
    with extract.earlier() as old:
        assert np.array_equal(old["truth"], truth) and np.array_equal(
            old["languages"], lang
        )
        values = {k: old[k].astype("d") for k in ("confidence", "separated")}
    counts = {}
    for key, logits in outputs.items():
        z = np.array([model.score(x.tolist()) for x in logits])
        values[key] = z[:, 1]
        counts[key] = int((z[:, 0] == lang).sum())
    cuts = {k: model.calibrate(v, truth, lang) for k, v in values.items()}
    return cuts, counts


def main(pin):
    t, b = s.begin(
        "fit",
        s.R / "fit.py",
        s.R / "extract.py",
        s.R / "roster.py",
        *s.corpus(),
        s.path("extract"),
        s.path("roster"),
        gpu=True,
    )
    start = s.energy.energy()
    arrays, plan, summary = inputs(pin)
    files = {
        ORDER: c.install(s.W / ORDER, lambda f: np.save(f, plan, allow_pickle=False))
    }
    steps = torch.from_numpy(plan.astype("i8")).to("cuda")
    output = {}
    fit = {}
    weights = {}
    for arm in s.ARMS:
        net, fit[arm] = train(arrays, steps, arm)
        raw = save(net.state_dict())
        fname = weight(arm)
        files[fname] = weights[arm] = c.install(
            s.W / fname, lambda f, raw=raw: f.write(raw)
        )
        reloaded = model.restore(s.W / fname, weights[arm], "cuda")
        y = net(arrays["cal_x"])
        assert torch.equal(y, reloaded(arrays["cal_x"])) and torch.isfinite(y).all()
        output[arm] = y.cpu().numpy()
    assert len({v["initial"] for v in fit.values()}) == 1
    cuts, language = calibrate(output, arrays)
    files[CHECK] = c.install(s.W / CHECK, lambda f: np.savez(f, **output))
    files[s.PIN] = c.save(
        s.W / s.PIN,
        dict(
            reader=s.q.READER,
            weights=weights,
            cuts=cuts,
            extract=pin,
            method=s.PROTOCOL,
        ),
    )
    print(summary, cuts, flush=True)
    s.end(
        "fit",
        t,
        b,
        gpu=start,
        extract=pin,
        summary=summary,
        heads=fit,
        cuts=cuts,
        language_hits=language,
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
