"""Paired visible-ink, lost-name and context effects with readback from original bytes."""

import sys
from itertools import accumulate
from time import perf_counter
from statistics import median
from zipfile import ZipFile

import numpy as np
import torch
from radial import stream_small_canvas as paint
from radial import stream_page_fill as old
from research import emit_small_canvas as trial
from research import replay_stream_page_fill as prior
from research import reserve_stream_page_fill as source
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

SEED = 8122737
N = 10000
LEVEL = 0.8
OUT = trial.ROOT / "result.json"


def letters(replies, marks, groups):
    confident = np.exp(np.asarray([r["calls"]["hidden"]["logp"] for r in replies], dtype="d")) >= LEVEL
    assert confident.shape == marks.shape
    whole = np.stack(
        [
            confident[:, b - n : b].all(1)
            for n, b in zip(source.STEPS, accumulate(source.STEPS), strict=True)
        ],
        axis=1,
    )
    assert whole.shape == groups.shape

    def tally(offered, true):
        count = int(offered.sum())
        wrong = int((offered & ~true).sum())
        return dict(
            total=offered.size,
            offered=count,
            wrong=wrong,
            cover=count / offered.size,
            error=wrong / count if count else None,
        )

    return dict(site=tally(confident, marks), gap=tally(whole, groups))


def compare(groups, collections):
    a = groups["shift"]
    model = {k: v[:, 0] for k, v in groups.items()}
    diffs = {arm + "-original": (model[arm], model["original"]) for arm in trial.ARMS}
    diffs.update({"shift-" + k: (model["shift"], model[k]) for k in trial.ARMS[1:]})
    diffs.update({"shift-reverse": (a[:, 0], a[:, 1]), "shift-paper": (a[:, 0], a[:, 2])})
    matrices = list(diffs.values())
    means = np.stack([(x.astype(float) - y.astype(float)).mean(1) for x, y in matrices], axis=1)
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = np.zeros((N, len(diffs)))
    seen = 0
    for key in source.source.GROUPS:
        idx = np.flatnonzero(collections == key)
        if len(idx):
            # Integer counts per paragraph keep the same resamples for every contrast.
            chosen = rng.choice(idx, size=(N, len(idx)))
            draws += means[chosen].sum(1)
            seen += len(idx)
    if seen != len(collections) or not seen:
        raise ValueError("Wrong group stratum")
    ci = np.percentile(draws / seen, [2.5, 97.5], axis=0)

    def first(x):
        winners = np.argwhere(x)
        return winners[0].tolist() if len(winners) else None

    return {
        k: dict(
            difference=float(means[:, j].mean()),
            lower=float(ci[0, j]),
            upper=float(ci[1, j]),
            gains=int((x & ~y).sum()),
            losses=int((y & ~x).sum()),
            first_gain=first(x & ~y),
            first_loss=first(y & ~x),
        )
        for j, (k, (x, y)) in enumerate(diffs.items())
    }


def decision(reports):
    checks = {}
    for view, stat in reports.items():
        gains = stat["comparison"]
        data = stat["models"]
        proposed = data["shift"]["names"]["gap"]
        old = data["original"]["names"]["gap"]
        checks[view] = dict(
            context=all(gains["shift-" + k]["lower"] > 0 for k in ("reverse", "paper")),
            retained=gains["shift-original"]["lower"] > -0.02,
            offers=proposed["cover"] >= old["cover"] - 0.05,
            errors=old["error"] is not None
            and proposed["error"] is not None
            and proposed["error"] <= old["error"] + 0.01,
        )
    return dict(
        checks=checks, qualified=len(reports) == 2 and all(all(v.values()) for v in checks.values())
    )


def clocks(roster, replies):
    t = perf_counter()
    original = old.Restorer.load()
    s = perf_counter()
    proposed = paint.Restorer.load(compiled=True)
    loads = dict(original=s - t, shift=perf_counter() - s)
    readers = dict(original=original, shift=proposed)
    eye = original.eye
    params = {
        k: sum(p.numel() for p in m.parameters())
        for k, m in (
            ("eye", eye),
            ("context", original.context),
            ("canvas", original.canvas),
            ("compressed", proposed.net),
        )
    }
    stats = {k: [] for k in readers}
    with ZipFile(source.PACKET) as pages:
        visible = source.load_page(pages, roster[16], "standard")
        for obj in readers.values():
            obj.render(visible, [], sites=(0,))
        for i in range(32):
            view = source.VIEWS[i % 2]
            row = roster[i // 2]
            page = source.load_page(pages, row, view)
            holes = row["holes"][view]
            order = tuple(readers)
            if (i // 2 + i % 2) % 2:
                order = order[::-1]
            for key in order:
                start = perf_counter()
                image = readers[key].render(page, holes).marks
                elapsed = perf_counter() - start
                assert source.h(image) == replies[key][i]["calls"]["hidden"]["png"]
                stats[key].append(elapsed)
    loaded = {
        k: sum(p.numel() * p.element_size() for m in layers for p in m.parameters())
        for k, layers in (
            ("shift", [proposed.net, proposed.canvas]),
            ("original", [eye, original.context, original.canvas]),
        )
    }
    return dict(
        loads=loads,
        params=params,
        parameter_bytes=loaded,
        seconds=stats,
        median={k: median(a) for k, a in stats.items()},
        total={k: sum(a) for k, a in stats.items()},
        paired_speed=median(x / y for x, y in zip(stats["original"], stats["shift"], strict=True)),
    )


def main(pin):
    start = perf_counter()
    root = cpu()
    if OUT.exists():
        raise FileExistsError("One assessment per seal")
    _, roster, replies = trial.fetch(pin)
    previous, matching, answers = trial.old.validate(trial.OLD)
    assert matching == roster and previous["bindings"]["replay"] == old.RELEASE
    _, joint = source.source.lexicon()
    engine = paint.interpreter()
    names = old.Interpreter.load()
    assert all(torch.equal(v, names.net.state_dict()[k]) for k, v in engine.net.state_dict().items())
    checks = {}
    for arm, rows in replies.items():
        checks[arm] = prior.check(
            trial.LOCAL / "raw" / arm / trial.old.RAW[0], names, roster, rows, joint
        )
        print(arm, checks[arm], flush=True)
    replies["original"] = answers
    clock = clocks(roster, replies)
    assert sha(source.KEYS) == read(source.ROSTER)["references"] and sha(trial.FREEZE) == pin
    keys = prior.analyze_stimuli(roster, read(source.KEYS))
    collections = np.array([x["source"] for x in roster])
    data = {}
    for pos, face in enumerate(source.VIEWS):
        models = {}
        groups = {}
        for arm, rows in replies.items():
            sequence = rows[pos::2]
            marks, complete, counts = prior.grade(keys, sequence)
            groups[arm] = complete
            pooled = prior.summary(marks, complete, counts)
            if arm == "original":
                assert read(prior.OUT)["decisions"][face]["pooled"] == pooled
            models[arm] = dict(pooled=pooled, names=letters(sequence, marks[:, 0], complete[:, 0]))
        data[face] = dict(models=models, comparison=compare(groups, collections))
    r = dict(
        verification=checks,
        clocks=clock,
        level=LEVEL,
        seed=SEED,
        draws=N,
        views=data,
        decision=decision(data),
        freeze=pin,
        old=trial.OLD,
        cost=receipt(root, start),
    )
    assert sha(trial.FREEZE) == pin and not r["cost"]["swap_bytes"] and r["cost"]["seconds"] <= 3600
    write(OUT, r)
    print(sha(OUT), r["decision"], r["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
