"""Recount the terminal drawings directly from saved physical readbacks."""

from hashlib import sha256
from pathlib import Path
import sys
import json
import numpy as np

PUBLIC = Path("evidence/stream-v1")
PRIVATE = Path(".local/stream-v1")


def check(path, sealed):
    if sha256(path.read_bytes()).hexdigest() != sealed:
        raise ValueError(path)
    return path


def doc(file, pin):
    return json.loads(check(PUBLIC / file, pin).read_bytes())


def run(pin):
    if not __debug__:
        raise RuntimeError("Use assertions")
    now = doc("drawing-again/result.json", pin)
    earlier = doc("glyph-context/drawing.json", now["bindings"]["draw"])
    readings = {}
    for name in ("pretrain", "shared", "canvas", "recall"):
        new = name in ("canvas", "recall")
        root = PRIVATE / ("drawing-again/outcomes" if new else "glyph-context/drawing") / name
        file = (now if new else earlier)["methods"][name]["files"]
        for path, h in file.items():
            check(root / path, h)
        with np.load(root / "decisions.npz", allow_pickle=False) as z:
            readings[name] = dict(z)
    r = readings["shared"]
    for m in readings.values():
        for k in ("collection", "position", "valid", "target", "supported"):
            assert np.array_equal(m[k], r[k])
    rng = np.random.Generator(np.random.PCG64(603042))
    assert now["draws"] == 10000 and now["seed"] == 603042
    weights = np.zeros((10000, 771), np.int16)
    for k in range(13):
        at = np.where(r["collection"] == k)[0]
        offsets = rng.integers(len(at), size=(len(weights), len(at)))
        # Reweight original windows. Each column corresponds to one source.
        counts = np.bincount(
            (offsets + len(at) * np.arange(10000)[:, None]).ravel(), minlength=len(at) * 10000
        )
        weights[:, at] = counts.reshape(10000, len(at))
    assert (weights.sum(1) == 771).all()
    include = np.zeros((771, 168), bool)
    t = r["target"]
    for start, end in [
        (0x3400, 0x4DBF),
        (0x4E00, 0x9FFF),
        (0xF900, 0xFAFF),
        (0x20000, 0x2A6DF),
        (0x2A700, 0x2EE5F),
        (0x2F800, 0x2FA1F),
        (0x30000, 0x3347F),
    ]:
        include |= (t >= start) & (t <= end)
    totals = {}
    contrasts = 0
    for section, nominal in now["comparisons"].items():
        use = r["valid"].copy()
        if section.startswith("ideographs/"):
            use &= include
        if section.endswith("/visible"):
            use[:, :144] = False
        else:
            use[:, 144:] = False
        assert use.sum() == nominal["n"]
        correct = {k: use & (t == d["network"]) for k, d in readings.items()}
        assert {k: int(h.sum()) for k, h in correct.items()} == nominal["success"]
        totals[section] = {
            k: dict(hits=int(h.sum()), nearest=int((use & (t == readings[k]["nearest"])).sum()))
            for k, h in correct.items()
        }
        pairs = list(nominal["paired"])
        columns = [use.sum(1)]
        for contrast in pairs:
            a, b = [correct[k].astype(int) for k in contrast.split("-")]
            difference = a - b
            columns.append(difference.sum(1))
            details = nominal["paired"][contrast]
            assert details["gains"] == (difference == 1).sum()
            assert details["losses"] == (difference == -1).sum()
            assert details["delta"] == difference.sum() / use.sum()
        sampled = weights.astype(float) @ np.column_stack(columns)
        assert np.all(sampled[:, 0] > 0)
        estimates = sampled[:, 1:] / sampled[:, :1]
        for pair, ci in zip(pairs, np.percentile(estimates, [2.5, 97.5], axis=0).T, strict=True):
            assert np.array_equal(ci, nominal["paired"][pair]["ci"])
            contrasts += 1
    assert contrasts == 20
    return dict(
        contrasts=contrasts,
        windows=len(t),
        verified_png=sum(
            len(d["files"]) - 1
            for d in (
                now["methods"]["canvas"],
                now["methods"]["recall"],
                earlier["methods"]["pretrain"],
                earlier["methods"]["shared"],
            )
        ),
        totals=totals,
    )


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), sort_keys=True))
