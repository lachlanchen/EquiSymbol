"""Direct dot products and identity bootstrap from the original terminal predictions."""

from __future__ import annotations
from time import perf_counter
from pathlib import Path
import sys
import numpy as np
from research import grade_ilm_relations as grade
from research.stream_legend import read, write, sha

emit = grade.emit
data = grade.data
REPORT = data.PUBLIC / "verification.json"


def exhaustive(emb, queries):
    """Accumulate feature by feature, then select greatest at five successive exclusions."""
    pos = np.zeros((len(queries), 5), np.int32)
    values = np.zeros(pos.shape, np.float32)
    k = np.ascontiguousarray(emb, dtype=np.float64)
    for offset in range(0, len(pos), 64):
        q = queries[offset : offset + 64].astype(np.float64)
        z = np.einsum("ik,jk->ij", q, k, optimize=False).astype(np.float32)
        for n, row in enumerate(z):
            for j in range(5):
                top = np.max(row)
                place = np.flatnonzero(row == top)[0]
                pos[n + offset, j] = place
                values[n + offset, j] = top
                row[place] = -np.inf
    return pos, values


def readback(net, images):
    import torch

    out = []
    with torch.inference_mode():
        for i in range(0, len(images), 256):
            x = torch.tensor(images[i : i + 256], dtype=torch.float32).div_(255.0)
            out.append(net(x).numpy())
    return np.concatenate(out)


def restore(names, sources, truth, joint):
    correct = {n: {} for n in data.PANELS}
    seen = 0
    for name in names:
        net = emit.restore(name)
        with np.load(emit.ROOT / (name + ".npz"), allow_pickle=False) as f:
            assert len(f.files) == len(sources) + 2 * len(data.PANELS)
            z = {k: readback(net, v) for k, v in sources.items()}
            assert all(np.array_equal(z[k], f[k]) for k in z)

            big = np.concatenate([z["base"], z["extra"]])
            for face, by_arm in correct.items():
                gallery = big if face in ("hana", "serif-tc") else z["base"]
                pos, val = exhaustive(gallery, z[face])
                assert np.array_equal(pos, f["rank_" + face]) and np.array_equal(val, f["score_" + face])
                seen += pos.shape[0] * len(gallery)
                g = np.asarray(truth[face])
                ok = pos[:, 0] == g
                assert joint[face]["width"] == len(gallery) and joint[face]["n"] == len(g)
                assert joint[face]["models"][name] == dict(
                    top1=int(ok.sum()),
                    top5=sum(t in row for t, row in zip(g, pos, strict=True)),
                    ties=int((val[:, 0] == val[:, 1]).sum()),
                )
                by_arm.setdefault(name.split("-")[1], []).append(ok)
        print(name, "ranks verified", flush=True)
    return correct, seen


def summary(by_arm, group):
    n = group["n"]
    assert all(len(v) == 3 for v in by_arm.values())
    arms = list(by_arm)
    totals = np.array([np.sum(by_arm[k], axis=0) for k in arms])
    np.testing.assert_allclose(totals.mean(1) / 3, [group["mean"][a] for a in arms], rtol=0, atol=3e-16)
    r = np.random.default_rng(604229)
    histories = []
    for _ in range(40):
        # Recount sampled multiplicities then compute all arm totals on those same draws.
        draws = r.integers(n, size=(250, n), dtype=np.int32)
        count = np.stack([np.bincount(j, minlength=n) for j in draws])
        histories.append(count @ totals.T)
    boot = np.vstack(histories)
    assert set(group["contrasts"]) == {
        "native-pairs",
        "native-moved",
        "qwen-pairs",
        "qwen-native",
        "pairs-detached",
        "native-detached",
        "moved-detached",
        "qwen-detached",
    }
    for tag, m in group["contrasts"].items():
        i, j = map(arms.index, tag.split("-"))
        sign = totals[i] - totals[j]
        assert (m["identity_won"], m["identity_tied"], m["identity_lost"]) == (
            (sign > 0).sum(),
            (sign == 0).sum(),
            (sign < 0).sum(),
        )
        assert abs(m["delta"] - sign.mean() / 3) < 1e-15
        lo, hi = np.percentile((boot[:, i] - boot[:, j]) / (3 * n), [2.5, 97.5])
        assert max(abs(lo - m["ci"][0]), abs(hi - m["ci"][1])) < 1e-14


def qualify(d):
    accepted = all(d[f]["n"] >= 512 for f in ("liu", "ming", "hana", "serif-tc"))

    def bottom(k):
        return min(d[f]["contrasts"][k]["ci"][0] for f in ("liu", "ming", "hana", "serif-tc"))

    nav = accepted and min(bottom("native-pairs"), bottom("native-moved")) > 0
    qw = accepted and min(bottom("qwen-pairs"), bottom("qwen-native")) > 0
    close = {}
    for name in ("pairs", "native", "moved", "qwen"):
        edge = name + "-detached"
        close[name] = (
            accepted
            and bottom(edge) > -0.01
            and min(d[f]["contrasts"][edge]["delta"] for f in ("kai", "jason")) >= -0.01
        )
    optical = None
    for name in ("pairs", "native", "qwen"):
        if close[name] and (name == "pairs" or (nav if name == "native" else qw)):
            optical = name
    return dict(
        capacity=True,
        qualified=accepted,
        relations=dict(native=nav, qwen=qw),
        close=close,
        optical=optical,
    )


def main(pin):
    root = data.data.cpu()
    start = perf_counter()
    if REPORT.exists():
        raise FileExistsError(REPORT)
    if not __debug__ or sha(grade.RESULT) != pin:
        raise ValueError("original results digest required")
    report = read(grade.RESULT)
    assert sha(Path(grade.__file__)) == report["code"] and (report["draws"], report["seed"]) == (
        10000,
        604229,
    )
    frozen = emit.validate(report["freeze"])
    source = frozen["bindings"]["preparation"]
    _, bank = data.images(source)
    assert (
        report["labels"]
        == sha(data.BANK / data.LABEL)
        == data.validate(source, labels=True)["files"][data.LABEL]
    )
    truth = read(data.BANK / data.LABEL)
    for name, q in frozen["models"].items():
        legacy = name.endswith("-detached")
        assert q["model"]["parameters"] == (310224 if legacy else 124480)
        assert q["index"] == {
            k: m * (512 if legacy else 256) for k, m in (("base", 20975), ("extended", 27547))
        }
    hits, seen = restore(emit.ORDER, bank, truth, report["panels"])
    for k, d in hits.items():
        summary(d, report["panels"][k])
    assert report["decision"] == qualify(report["panels"])
    assert sha(grade.RESULT) == pin and emit.validate(report["freeze"]) == frozen
    cost = data.data.receipt(root, start)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        REPORT,
        dict(
            result=pin,
            code=sha(Path(__file__)),
            models=len(emit.ORDER),
            embeddings=sum(map(len, bank.values())) * len(emit.ORDER),
            dots=seen,
            addresses=sum(map(len, truth.values())) * len(emit.ORDER),
            intervals=len(hits) * 8,
            decision=report["decision"],
            cost=cost,
        ),
    )
    print(sha(REPORT), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
