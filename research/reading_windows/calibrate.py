"""Select both release thresholds from disjoint training calibration questions."""

import sys

import numpy as np
import torch
from safetensors.torch import load_file

from . import learning as l
from . import study as s
from .learning import m
from .study import c


def threshold(score, hits, absent):
    """Exact integer objective. Ties travel together, including threshold ties."""
    score = np.asarray(score, "f8")
    hits = np.asarray(hits, bool)
    absent = np.asarray(absent, bool)
    if (
        not score.size
        or not score.ndim == 1
        or hits.shape != score.shape
        or absent.shape != score.shape
        or not np.isfinite(score).all()
        or (hits & absent).any()
    ):
        raise ValueError("Require finite aligned readings")
    n = int(absent.sum())
    p = len(score) - n
    h = int(hits.sum())
    if not h or not n:
        raise ValueError("Need at least one correct proposal and one absent answer")
    descending = np.argsort(-score, kind="stable")
    last = np.r_[np.diff(score[descending]) != 0, True]
    k = np.cumsum(hits[descending])
    z = n - np.cumsum(absent[descending])
    eligible = np.flatnonzero(last & (10 * k >= 9 * h))
    best = max(
        eligible, key=lambda i: (k[i] * n + z[i] * p, k[i], score[descending[i]])
    )
    cut = float(score[descending[best]])
    return dict(
        cutoff=cut,
        proposed=h,
        retained=int(k[best]),
        refusals=int(z[best]),
        absent=n,
        present=p,
        utility=(k[best] / p + z[best] / n) / 2,
        distinct=int(last.sum()),
    )


def evaluate(summary, data):
    if not np.isfinite(summary).all():
        raise ArithmeticError("Nonfinite calibration score")
    readings = []
    truth = []
    for lo, r, lang, q, n in data.pages.tolist():
        items = summary[lo : lo + r]
        proposal = m.combine(m.windows(n, q), q, items)
        gold = data.labels[lo : lo + r]
        source = lo + proposal.view
        address = int(items[proposal.view, 0])
        hit = address in gold[proposal.view]
        absent = int(gold.max()) < 0
        assert address + data.index[source, 0] >= 0
        truth.append([lang, int(hit), int(absent)])
        readings.append(proposal)
    truth = np.array(truth, dtype="i4")
    x = np.array([p.log_odds for p in readings])
    y = np.array([p.language for p in readings])
    cuts = []
    chosen = []
    for j in range(2):
        which = truth[:, 0] == j
        row = threshold(x[which], truth[which, 1], truth[which, 2])
        cuts.append(row["cutoff"])
        chosen.append(row)
    return dict(
        cutoffs=cuts,
        languages=chosen,
        language_correct=int((y == truth[:, 0]).sum()),
        questions=len(truth),
        labels=c.digest(truth.tobytes()),
        channels=c.digest(summary.tobytes()),
    )


@torch.inference_mode()
def observe(net, data):
    y = torch.zeros((data.views, 5), device=data.device)
    for batch in data.plan(0):
        inputs, _ = data.read(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            r = net(*inputs)
        value = m.summarize(r)
        y[torch.as_tensor(batch.windows, device=data.device, dtype=torch.long)] = value
    return y.cpu().numpy()


def main(local, joint):
    t, b = s.begin(
        "calibrate",
        s.R / "calibrate.py",
        s.path("local"),
        s.path("joint"),
        *l.files(),
        gpu=True,
    )
    board = s.energy.energy()
    fits = {k: s.read(k, pin) for k, pin in (("local", local), ("joint", joint))}
    assert fits["joint"]["other"] == local
    for k in ("parameters", "plan", "initial", "course", "pin"):
        assert fits["local"][k] == fits["joint"][k]
    data = l.Lesson(s.read("course", fits["joint"]["course"]), "calibrate")
    results = {}
    files = {}
    releases = {}
    for arm, auth in fits.items():
        net = l.init("cpu")
        state = arm + ".safetensors"
        net.load_state_dict(load_file(str(s.file(auth, state))), strict=True)
        assert l.signature(net) == auth["terminal"]
        values = observe(net.eval().to("cuda"), data)
        results[arm] = evaluate(values, data)
        name = arm + "-calibration.npy"
        files[name] = c.install(
            s.W / name, lambda f: np.save(f, values, allow_pickle=False)
        )
        releases[arm] = dict(state=auth["files"][state], cuts=results[arm]["cutoffs"])
    assert results["joint"]["questions"] == results["local"]["questions"]
    files["release.json"] = c.save(
        s.W / "release.json",
        dict(
            format="EquiSymbol/Windows/1",
            arms=releases,
            reader=s.READER,
            maximum=m.PAGE,
            question=m.QUESTION,
            parameters=fits["joint"]["parameters"],
            training=dict(local=local, joint=joint),
        ),
    )
    print(results, files, flush=True)
    s.finish(
        "calibrate",
        t,
        b,
        board=board,
        local=local,
        joint=joint,
        files=files,
        arms=results,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
