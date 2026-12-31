"""Exercise the actual camera contrast matrix on categorical and tied laws."""

from pathlib import Path
from hashlib import sha256
import json
import torch
from equisymbol import line_encoder as camera


def audit():
    torch.set_num_threads(1)
    h = camera.basis()
    n, d = h.shape
    assert n == camera.CLASSES and d == n - 1
    unit = torch.eye(n, dtype=h.dtype)
    pairs = torch.triu_indices(n, n, 1)
    half = (unit[pairs[0]] + unit[pairs[1]]) / 2
    p = torch.cat((unit, half, torch.full((1, n), 1 / n, dtype=h.dtype)))
    rows = {}
    for k in (h, h.float().double(), h.half().double()):
        dt = (
            "float64"
            if k is h
            else "float32"
            if torch.equal(k, h.float().double())
            else "float16"
        )
        gram = k @ k.T
        decoded = p @ k @ k.T + 1 / n
        exact = p == p.max(1, keepdim=True).values
        actual = decoded == decoded.max(1, keepdim=True).values
        outside = (~exact[torch.arange(len(p)), decoded.argmax(1)]).sum().item()
        rows[dt] = dict(
            max_gram_error=(gram - (unit - 1 / n)).abs().max().item(),
            max_probability_error=(p - decoded).abs().max().item(),
            lost_or_added_maxima=(exact != actual).any(1).sum().item(),
            mode_outside_true_maxima=outside,
            rows_with_negative_entry=(decoded < 0).any(1).sum().item(),
        )
    width = camera.DIM
    paths = (
        "equisymbol/line_encoder.py",
        "equisymbol/line_alphabet.py",
        "research/retained_field/coefficients.py",
        "research/formal/ReadingMemory.lean",
        "evidence/stream-v1/retained-field/kernel.json",
    )
    return dict(
        classes=n,
        width=width,
        coefficients=d,
        conditions=len(p),
        equal_pairs=half.size(0),
        learned=d * (width + 1),
        full=n * (width + 1),
        kernel=h.numel(),
        rounding=rows,
        sources={k: sha256(Path(k).read_bytes()).hexdigest() for k in paths},
    )


if __name__ == "__main__":
    report = audit()
    assert report["rounding"]["float64"]["max_probability_error"] < 1e-12
    with Path("evidence/stream-v1/retained-field/coefficients.json").open("x") as f:
        f.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
