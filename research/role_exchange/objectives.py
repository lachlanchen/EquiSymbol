"""Training-side checks for the four-placement loss. No source wording or predictions."""

from hashlib import sha256
from pathlib import Path
import json
import math
import numpy as np
import torch
from . import learn

ROOT = Path("evidence/stream-v1/role-exchange")
DIR = Path(".local/stream-v1/role-exchange/training")
COURSE = "e7364138e9095e7ebb8e19cf2839a45d8ca11b6b2dcd27ecc01c932af424c9ca"


def digest(file):
    with open(file, "rb") as f:
        return sha256(f.read()).hexdigest()


def profile(counts):
    k, n = np.unique(counts, return_counts=True)
    return {str(int(i)): int(j) for i, j in zip(k, n, strict=True)}


def index():
    source = ROOT / "course.json"
    assert digest(source) == COURSE
    course = json.loads(source.read_text())
    for k in ("index.npy", "parent.npy", "answers"):
        assert digest(DIR / k) == course["files"][k]
    x = np.load(DIR / "index.npy", allow_pickle=False)
    parent = np.load(DIR / "parent.npy", allow_pickle=False).reshape(-1, 4, 2)
    ans = np.fromfile(DIR / "answers", dtype="<i4")
    counts = x["count"].astype("int64")
    edges = np.concatenate(([0], np.cumsum(counts)))
    assert np.array_equal(edges[:-1], x["address"])
    assert np.all(counts > 0) and len(ans) == edges[-1] == course["summary"]["sites"]
    assert np.all(parent == parent[:, :1, :]) and len(np.unique(parent[:, 0, :])) == 2 * len(parent)
    assert len(x) == 8 * len(parent) and np.all(x["p"][::2] == x["p"][1::2])
    assert np.all((ans >= 0) & (ans // 96 + ans % 96 < np.repeat(x["p"], counts)))
    # Unique within the question and disjoint between adjacent questions.
    ids = np.repeat(np.arange(len(x)) // 2, counts)
    joint = ans + ids * (1 + int(ans.max()))
    assert len(np.unique(joint)) == len(ans)
    maximum = counts.reshape(-1, 8).max(1)
    return dict(
        articles=len(parent),
        responses=len(x),
        pairs=len(x) // 2,
        distinct_disjoint_addresses=len(ans),
        by_requested_layout=profile(counts),
        by_largest_alternative_count=profile(maximum),
        uniform_guarantees={
            k: dict(mean=math.log1p(1 / int(k)) / 8, coupled=5 * math.log1p(1 / int(k)) / 16)
            for k in profile(maximum)
        },
    )


def witness():
    torch.set_num_threads(1)
    r = np.random.default_rng(79492)
    raw = r.uniform(size=(257, 4, 2))
    raw[1:8].fill(0.3)
    raw[0].fill(0.0)
    raw[0, 0, 1] = math.log(2)
    n = len(raw)
    x = torch.tensor(raw, requires_grad=True)
    weight = torch.ones(8 * n, dtype=x.dtype)
    pair = torch.zeros(4 * n, dtype=x.dtype)
    extra = torch.zeros_like(weight)
    v = learn.cost(x.flatten(), pair, weight, extra, True)
    v.backward()
    maxima = raw.max(1, keepdims=True)
    active = raw == maxima
    jac = (1 / 8 + active * 0.5 / active.sum(1, keepdims=True)) / (n * 2)
    expected = ((1 / 8) * raw.sum(1) + 0.5 * maxima[:, 0]).mean()
    assert abs(float(v.detach()) - expected) < 1e-14
    assert np.allclose(x.grad.numpy(), jac, rtol=1.0e-14, atol=0.0)
    from research.reading_transfer.interaction import losses

    # Reuse one interval law with two distinct accepted locations.
    scores = torch.zeros((2, 192), dtype=torch.float64)
    scores[:, 2:] = -torch.inf
    sizes = torch.tensor([[0, 2], [0, 2]])
    targets = torch.tensor([[0], [1]])
    nll, penalty, margin = losses(scores, sizes, targets, 1)
    value = learn.cost(nll.repeat(4), penalty.repeat(4), weight[:8], extra[:8], True)
    assert not margin.item() and abs(float(value) - 1.25 * math.log(2)) < 1.0e-12
    return dict(
        pairs=n, gradient_max=float(abs(x.grad.numpy() - jac).max()), question_blind_cost=float(value)
    )


def main():
    if not __debug__:
        raise ValueError("Require active checks")
    out = ROOT / "objectives.json"
    assets = [
        Path(__file__).relative_to(Path.cwd()) if Path(__file__).is_absolute() else Path(__file__),
        Path("research/role_exchange/learn.py"),
        Path("research/reading_transfer/interaction.py"),
        Path("research/formal/QuestionCoverage.lean"),
        ROOT / "axioms.json",
    ]
    result = dict(course=COURSE, items=index(), cost=witness(), code={str(p): digest(p) for p in assets})
    body = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    if out.exists():
        assert out.read_bytes() == body
    else:
        out.write_bytes(body)
    print(result["items"], digest(out))


if __name__ == "__main__":
    main()
