"""Learn a one-line forecast from causal visual histories, on a single host core."""

from collections import Counter
from time import perf_counter
import sys

import numpy as np
from scipy.linalg import solve
import torch
from safetensors.torch import save

from equisymbol.visual_dialogue import ink, writing_span as span, prompt, surface
from research.visual_dialogue import common as c, corpus, blocks, prepare
from research.ink_prediction import learner as l, study as old, bank
from research.reading_rotation import study as rotation

from . import study as s


def fits(strip):
    if not len(strip):
        raise ValueError("Empty response")
    if sum(g.width for g in strip.cells) > 1120:
        return False
    return not any(
        g.width == g.height == 32 and g.rgba == ink.LINE.rgba for g in strip.cells[:-1]
    )


def cutoff(printed, lengths, positive):
    if not printed.any() or np.any(lengths <= 0):
        raise ValueError("Expected printed requests with nonempty answers")
    totals = np.cumsum(np.bincount(lengths[printed]))
    return int(np.abs(totals - positive).argmin())


def response(turns):
    raw = corpus.training(old.TRAIN)
    alpha = surface.partner().joint.alphabet
    obs = []
    for j, (row, turn) in enumerate(zip(raw, turns, strict=True)):
        y = turn["y"]
        if (
            turn["row"] != j
            or y[-1] != prompt.END
            or not row["answer"]
            or list(alpha.encode(row["answer"])) != y[:-1]
        ):
            raise ValueError("Wrong training answer")
        # Rejoin split bytes before measuring the actual display.
        data = b"".join(alpha.words[i] for i in y[:-1])
        folio = alpha.spelling.render(data)
        assert (
            data == row["answer"].encode("utf-8")
            and alpha.spelling.bytes(folio) == data
        )
        obs.append(
            dict(
                index=j,
                printed=bool(row["picture"]),
                tokens=len(y) - 1,
                cells=len(folio),
                one=fits(folio),
                hash=folio.fingerprint,
            )
        )
    assert len(obs) == 32768 and sum(r["tokens"] + 1 for r in obs) == 589192
    p, short, n = [np.array([r[k] for r in obs]) for k in ("printed", "one", "tokens")]
    a = p & short
    k = cutoff(p, n, a.sum())
    b = p & (n <= k)
    labels = dict(
        printed=int(p.sum()),
        count=len(p),
        physical=int(a.sum()),
        tokens=int(b.sum()),
        differing=int(np.sum(a != b)),
        cutoff=k,
        one=int(short.sum()),
        cells=sum(r["cells"] for r in obs),
    )
    return np.stack((a, b), 1).astype(np.float64), labels, obs


def design(turns, spec):
    groups, order = l.order(turns)
    assert order == spec["order"]
    x = torch.empty((len(turns), span.WIDTH), dtype=torch.bfloat16)
    seen = set()
    for j, event in zip(
        range(0, len(groups), blocks.STRIDE), spec["blocks"], strict=True
    ):
        steps = groups[j : j + blocks.STRIDE]
        with blocks.reader(bank.CACHE / blocks.file(j), event["block"], j, steps) as f:
            for t, sub in enumerate(steps, j):
                for b, group in enumerate(sub):
                    hidden, _, _, sizes, _ = bank.load(
                        f, turns, t, b, group, torch.device("cpu")
                    )
                    for i, (size, k) in enumerate(zip(sizes, group, strict=True)):
                        if (
                            k in seen
                            or size != len(turns[k]["student"]["ids"])
                            or size < 1
                        ):
                            raise ValueError("Incorrect training position")
                        seen.add(k)
                        x[k].copy_(hidden[i, size - 1])
        if j % 256 == 0:
            print("authenticated", len(seen), flush=True)
    assert len(seen) == len(turns) and bool(torch.isfinite(x).all())
    return x


def ridge(features, y):
    # Remove means and leave the intercept outside the unit ridge penalty.
    if not (features.ndim == 2 and y.ndim == 2 and len(features) == len(y) > 0):
        raise ValueError("Bad feature or label shape")
    x = np.asarray(features, dtype=np.float64)
    scale = np.linalg.norm(x, axis=1, keepdims=True)
    if not (np.isfinite(scale).all() and (scale > 0).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite or empty representation")
    x = x / scale
    mu = x.mean(0)
    avg = y.mean(0)
    d = x - mu
    g = d.T @ d
    g.flat[:: len(g) + 1] += 1.0
    b = d.T @ (y - avg)
    w = solve(g, b, assume_a="pos")
    p = avg - mu @ w
    raw = np.vstack((w, p)).T
    coeff = raw.astype(np.float32)
    error = x @ w + p - y
    quant = x @ coeff[:, :-1].T + coeff[:, -1] - y
    checks = {}
    for j, name in enumerate(span.FORECASTS):
        exact = d.T @ error[:, j] + w[:, j]
        gradient = d.T @ quant[:, j] + coeff[j, :-1]
        cost = float(gradient @ gradient + len(y) * quant[:, j].mean() ** 2)
        if np.max(np.abs(exact)) > 1e-6 or not np.isfinite(cost):
            raise ArithmeticError("Normal equation mismatch")
        score = y[:, j] + quant[:, j]
        checks[name] = dict(
            residual_max=float(np.max(np.abs(exact))),
            mean_residual=float(error[:, j].mean()),
            weights_l2=float(np.linalg.norm(w[:, j])),
            ridge_objective=float(error[:, j] @ error[:, j] + w[:, j] @ w[:, j]),
            rounded_gap_bound_estimate=cost,
            roundoff_max=float(np.abs(quant[:, j] - error[:, j]).max()),
            fp32_changes=int(np.sum((score > 0.5) != ((y[:, j] + error[:, j]) > 0.5))),
            train_mse=float((quant[:, j] ** 2).mean()),
            errors=int(np.sum((score > 0.5) != y[:, j])),
            positive=int(np.sum(score > 0.5)),
        )
    return torch.tensor(coeff), checks, y + quant


def main(replay_pin):
    t = s.begin("fit")
    prior = rotation.read("replay-plane", replay_pin)
    fit = rotation.read("fit-plane", prior["fit"])
    spec = old.read("prefix", fit["prefix"])
    assert prior["exact"] and prior["passed"] and prior["removed"]
    c.check(rotation.trained("plane"), fit["weights"])
    bind = s.bind(
        s.R / "fit.py",
        rotation.path("replay-plane"),
        rotation.path("fit-plane"),
        rotation.trained("plane"),
        old.path("prefix"),
        old.R / "bank.py",
        old.R / "learner.py",
        c.R / "blocks.py",
        c.R / "prepare.py",
        c.R / "corpus.py",
        c.M / "surface.py",
        c.M / "print_run.py",
        c.E / "training.json",
        c.E / "planes-fit.json",
        "radial/stream_actions.py",
    )
    with prepare.Planes("fit", old.FIT) as cache:
        y, labels, log = response(cache.turns)
        print("targets", labels, flush=True)
        x = design(cache.turns, spec)
    begin = perf_counter()
    coefficients, metrics, q = ridge(x.float().numpy(), y)
    clock = perf_counter() - begin
    scores = span.scores(x, coefficients).numpy()
    assert np.allclose(q, scores, rtol=0, atol=1e-9) and np.array_equal(
        q > 0.5, scores > 0.5
    )
    for i, r in enumerate(log):
        r.update(
            line=float(scores[i, 0]),
            token=float(scores[i, 1]),
            activation=c.digest(x[i].view(torch.uint8).numpy().tobytes()),
        )
    files = {}
    for j, k in enumerate(span.FORECASTS):
        raw = save({k: coefficients[j].clone()})
        files[k] = c.install(s.trained(k), lambda f: f.write(raw))
        assert torch.equal(span.read(k, files[k]), coefficients[j])
    ledger = c.rows(s.W / "fit.jsonl.gz", log)
    tally = Counter(
        "line"
        if a and not b
        else "token"
        if b and not a
        else "both"
        if a
        else "neither"
        for a, b in (scores > 0.5)
    )
    s.publish(
        "fit",
        t,
        bind,
        earlier=replay_pin,
        plane=prior["fit"],
        plane_sha256=fit["weights"],
        prefix=fit["prefix"],
        frozen=fit["frozen"],
        training=old.TRAIN,
        files=files,
        parameters=span.PARAMETERS,
        adaptive=span.PARAMETERS + fit["trainable"],
        metrics=metrics,
        labels=labels,
        choices=tally,
        solve_s=clock,
        ledger=ledger,
        bytes={k: s.trained(k).stat().st_size for k in files},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
