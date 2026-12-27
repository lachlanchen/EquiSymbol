"""Compare answer-aligned averaging to cyclic removal of a location intercept."""

import numpy as np


def center(z):
    x = np.asarray(z, np.float64)
    if x.shape[-1] != 4 or not np.isfinite(x).all():
        raise ValueError("Four finite scores per page are required")
    return x - x.mean(axis=-1, keepdims=True)


def infer(x, y):
    """Pages have order ABCD and DABC. Outputs follow the original *content* order."""
    x, y = center(x), center(y)
    if x.shape != y.shape:
        raise ValueError("Both printings must contain the same questions")
    d = x - y
    cycle = center(d.cumsum(axis=-1))
    mean = (x + np.roll(y, -1, axis=-1)) * 0.5
    return dict(original=x, rotated=np.roll(y, -1, axis=-1), mean=mean, cycle=cycle)


def bias(x, y, content):
    """Least-squares slot scores for a given content estimate on the first two sheets."""
    return 0.5 * (center(x) - content + center(y) - np.roll(content, 1, axis=-1))


def estimate(z, labels):
    z = center(z)
    gold = np.asarray(labels, np.int64)
    assert z.shape == (len(gold), 4) and np.all((gold >= 0) & (gold < 4))
    score = z[np.arange(len(z)), gold, None]
    loss = np.logaddexp.reduce(z - score, axis=1)
    midrank = (z > score).sum(axis=1) + 0.5 * (1 + (z == score).sum(axis=1))
    return dict(
        n=len(z),
        hits=int((z.argmax(axis=1) == gold).sum()),
        ties=int(((z == z.max(axis=1, keepdims=True)).sum(axis=1) > 1).sum()),
        nats=float(loss.mean()),
        rank=float(midrank.mean()),
        chosen=np.bincount(z.argmax(axis=1), minlength=4).tolist(),
    )


def measure(rows, labels, third=False):
    x, y = np.array([[p["scores"] for p in r["sheets"][:2]] for r in rows]).transpose(
        1, 0, 2
    )
    candidates = infer(x, y)
    result = {k: estimate(v, labels) for k, v in candidates.items()}
    if third:
        z = center([r["sheets"][2]["scores"] for r in rows])
        result["reversed"] = estimate(z[:, ::-1], labels)
        for k in ("cycle", "mean"):
            content = candidates[k]
            loc = bias(x, y, content)
            prediction = content[:, ::-1] + loc
            error = z - prediction
            result[k]["third"] = dict(
                location_rms=float(np.mean(loc**2) ** 0.5),
                rmse=float(np.mean(error**2) ** 0.5),
                mae=float(np.abs(error).mean()),
                agreement=int((z.argmax(axis=1) == prediction.argmax(axis=1)).sum()),
            )
    return result


def eligible(probe, projected):
    n = probe["cycle"]["n"]
    assert n == 256 and probe["mean"]["n"] == n
    return (
        10 * max(probe[k]["hits"] for k in ("mean", "cycle")) > 3 * n
        and 0 < projected <= 3.25 * 3600
    )
