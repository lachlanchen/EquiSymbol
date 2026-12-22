"""Paired group estimates for the two typefaces and two original collections."""

from __future__ import annotations
import sys
import numpy as np
from research.writing_phrases import result as before
from research.idiom_paths import assess as a
from . import study as s, free as e, frozen, seal

ARMS = (*e.ARMS, "old_table", "old_mixture", "old_letters")
SEEDS = (1200451, 1200452)
# Each comparison carries three paired intervals. Do not take their union.
CONTRASTS = (
    ("binding", "base"),
    ("binding", "post"),
    ("binding", "table"),
    ("binding", "old_table"),
    ("binding", "same"),
    ("binding", "other"),
    ("post", "base"),
    ("base", "opposite"),
    ("same", "other"),
    ("mixture", "old_mixture"),
    ("mixture", "binding"),
    ("mixture", "letters"),
    ("table", "old_table"),
)


def targets(pin):
    b, data = seal.admit(pin)
    earlier, pre = s.previous.load("result", s.FORMER)
    replay, post = s.previous.load("recount", s.FORMER_REPLAY)
    if earlier["seal"] != s.FORMER_SEAL or replay["result"] != s.FORMER:
        raise ValueError("Damaged comparison")
    return (
        b | pre | post | s.bind(s.R / "result.py", s.previous.D / "result.py"),
        data,
        earlier["tables"],
    )


def gathered(split, f):
    name = e.prior.name(split, f)
    fresh = frozen.read(name)
    option = seal.read(name)
    prior = before.frozen.read(name)
    prior_offer = before.seal.read(name)
    select = [1, 3, 0]

    def join(x, y, k):
        return np.concatenate([x[k], y[k][:, select]], 1)

    return (
        {k: join(fresh, prior, k) for k in ("marks", "spelling", "pixels")},
        {k: join(option, prior_offer, k) for k in ("index", "pictures", "scores")}
        | {k: option[k] for k in ("ids", "slots")},
        fresh["diagnostic"],
    )


def pooling(values, details):
    ok = np.isfinite(values[:, 2])
    rows = {}
    if not ok.any():
        raise ValueError("No known phrases")
    for j, (name, (u, v, m)) in enumerate((("updated", (4, 5, 2)), ("old", (7, 8, 6)))):
        vals = values[ok]
        # Negative log observations on precisely the same supported answers.
        left = -vals[:, u]
        right = -vals[:, v]
        comb = -vals[:, m]
        check = (left + right) / 2 - comb
        delta = np.abs(check - details[ok, j, 0])
        if not np.isfinite(delta).all() or (delta > details[ok, j, 2] + 1e-10).any():
            raise ValueError("Logarithmic pool check failed")
        rows[name] = dict(
            same_nats=float(left.mean()),
            other_nats=float(right.mean()),
            compiled_nats=float(comb.mean()),
            mean_saving=float(check.mean()),
            worst_negative_saving=float(check.min(initial=0)),
            max_discrepancy=float(delta.max()),
        )
    return dict(supported=int(ok.sum()), unsupported=int((~ok).sum()), **rows)


def table(split, sheet, f, labels, clean, seed, reference):
    free, menu, details = gathered(split, f)
    sizes = sheet["sizes"]
    group = np.repeat(np.arange(len(sizes)), sizes)
    answer = menu["ids"][group, labels]
    target = sheet["address_" + s.FACES[f]][group, labels]
    known = menu["slots"][group, labels] >= 0
    same = free["marks"] == answer[:, None]
    exact = same.all(-1)
    assert np.array_equal(exact, free["pixels"] == target[:, None])
    correct = menu["index"] == labels[:, None]
    spelled = free["spelling"] == sheet["phrases"][group, labels][:, None]
    cells = same.sum(-1)
    reports = {}
    for j, arm in enumerate(ARMS):
        issued = free["marks"][:, j, :]
        v = exact[:, j]
        w = correct[:, j]
        short = ~known
        reports[arm] = dict(
            hits=int(v.sum()),
            letters=int(cells[:, j].sum()),
            spellings=int(spelled[:, j].sum()),
            holes=int((issued == 0).sum()),
            choices=int(w.sum()),
            free_groups=int((a.by_group(sizes, v) == sizes).sum()),
            choice_groups=int((a.by_group(sizes, w) == sizes).sum()),
            clean_hits=int((v & clean).sum()),
            clean_choices=int((w & clean).sum()),
            unsupported_hits=int((v & short).sum()),
            unsupported_choices=int((w & short).sum()),
        )
        if arm.startswith("old_") or arm == "base":
            k = "binding" if arm == "base" else arm[4:]
            was = reference["free"][k]["all"]
            if (int(v.sum()), int(cells[:, j].sum()), int(w.sum())) != (
                was["hits"],
                was["positions"],
                reference["offered"][k]["exact"],
            ):
                raise ValueError("Different prior result")
    contrasts = {}
    stats = {}
    for u, v in CONTRASTS:
        i, j = ARMS.index(u), ARMS.index(v)
        tag = u + "-" + v
        contrasts[tag] = dict(
            free=before.transition(exact[:, i], exact[:, j], sizes),
            choice=before.transition(correct[:, i], correct[:, j], sizes),
            answers_changed=int((free["pixels"][:, i] != free["pixels"][:, j]).sum()),
            choices_changed=int((menu["index"][:, i] != menu["index"][:, j]).sum()),
        )
        stats[tag] = a.by_group(sizes, exact[:, i].astype(int) - exact[:, j])
        stats[tag + "/letters"] = a.by_group(sizes, cells[:, i] - cells[:, j]) / 4
        stats[tag + "/choices"] = a.by_group(
            sizes, correct[:, i].astype(int) - correct[:, j]
        )
    limits = a.limits(sizes, np.stack(list(stats.values()), 1), seed)
    values = np.take_along_axis(
        menu["scores"], labels[:, None, None].astype(np.int64), axis=-1
    ).squeeze(-1)
    geometry = pooling(values, details)
    return dict(
        n=len(group),
        groups=len(sizes),
        clean=int(clean.sum()),
        methods=reports,
        contrasts=contrasts,
        limits=dict(zip(stats, limits, strict=True)),
        geometry=geometry,
    )


def agreement(split, sheet):
    a, b = (gathered(split, f) for f in range(2))
    idx = (sheet["x"][0] == sheet["x"][1]).all(-1)

    def group(scope):
        marks = a[0]["spelling"][scope] == b[0]["spelling"][scope]
        ids = a[1]["index"][scope] == b[1]["index"][scope]
        return dict(
            n=int(scope.sum()),
            spellings=dict(zip(ARMS, marks.sum(0).tolist(), strict=True)),
            choices=dict(zip(ARMS, ids.sum(0).tolist(), strict=True)),
        )

    return dict(
        all=group(np.ones_like(idx)), same_window=group(idx), different=group(~idx)
    )


def decision(tables, parameters):
    assert set(tables) == {q + "_" + f for q in s.SPLITS for f in s.FACES}

    def passes(key, floor, col=1, faces=s.FACES, strict=True):
        values = [
            tables[q + "_" + f]["limits"][key][col] for q in s.SPLITS for f in faces
        ]
        return min(values) > floor if strict else min(values) >= floor

    def improve(key):
        return passes(key, 0, faces=("sans",)) and passes(key, -0.01, faces=("serif",))

    primary = improve("binding-base")
    learned = primary and passes("binding-post", 0, faces=("sans",))
    small = (
        parameters["binding"] < parameters["table"]
        and passes("binding-table", -0.02)
        and passes("binding-old_table", -0.02)
    )
    deployment = (
        improve("mixture-old_mixture")
        and passes("mixture-old_mixture/letters", 0, col=0, strict=False)
        and passes("mixture-old_mixture/choices", -0.01, strict=False)
    )
    return dict(
        primary=primary,
        learned=learned,
        parameters=small,
        deployment=deployment,
        offer=primary and small and deployment,
    )


def main(pin):
    t = s.begin("result")
    b, (models, bank, _, prior), earlier = targets(pin)
    results = {}
    pairs = {}
    for split, seed in zip(s.SPLITS, SEEDS, strict=True):
        sheet = e.prior.held.dataset(bank, split)
        clean, _ = before.usable(sheet, split)
        keys = before.targets(split, sheet, prior)
        for f, face in enumerate(s.FACES):
            k = split + "_" + face
            results[k] = table(split, sheet, f, keys, clean, seed, earlier[k])
            print(k, results[k]["limits"]["binding-base"], flush=True)
        pairs[split] = agreement(split, sheet)
    params = models[0]["parameters"]
    gates = decision(results, params)
    print(gates, flush=True)
    s.save(
        "result",
        t,
        b,
        seal=pin,
        prior=s.FORMER,
        seeds=SEEDS,
        draws=10000,
        parameters=params,
        tables=results,
        agreements=pairs,
        gates=gates,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
