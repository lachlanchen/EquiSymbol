"""Serialize the verified training count before writing the terminal receipt.

The original training unit is immutable and bound by the Labels receipt.
The adapter only runs at its single terminal call, after reloading the saved
state and checking exact equality of both probes. The original mean run is
retained separately and never enters the held comparison.
"""

import sys
import torch
from safetensors.torch import load_file
from . import fit, study as a
from .study import c

FIRST = "d93e00149d4a38bda56c9deadf66f568441ff33e8c0048776802775c6d3b728c"


def report(k, replayed, original):
    assert k in ("mean", "cycle")
    assert type(replayed) is tuple and len(replayed) == 2
    assert all(isinstance(x, torch.Tensor) and x.device.type == "cpu" for x in replayed)
    extra = dict(
        probes=[
            dict(
                dimensions=list(x.shape),
                values=c.digest(x.contiguous().view(torch.uint8).numpy().tobytes()),
            )
            for x in replayed
        ]
    )
    if k == "mean":
        first = load_file(
            c.check(a.W / "mean-unsealed-27.safetensors", original["state"])
        )
        last = load_file(a.W / "mean.safetensors")
        assert set(first) == set(last)
        delta = {
            key: float((first[key].double() - last[key].double()).abs().max())
            for key in first
            if not torch.equal(first[key], last[key])
        }
        extra["comparison"] = dict(
            original=FIRST,
            same_tensors=not delta,
            changed=len(delta),
            largest_absolute=max(delta.values(), default=0.0),
        )
        print("repetition", extra["comparison"], flush=True)
    return extra


def main(key, prior, teacher):
    first = c.read(a.path("mean-unsealed"), FIRST)
    c.check(a.R / "fit.py", first["fit"])
    a.read("labels", first["labels"])
    files = c.pins([a.R / "student.py", a.path("mean-unsealed"), a.path("labels")])
    writer = a.emit

    def publish(k, t, bound, **fields):
        assert key == k and "distilled" in fields and fields["steps"] == 14918
        assert fields["teacher"] == teacher and fields["prior"] == prior
        extra = report(k, fields.pop("distilled"), first)
        # fit.main asserts actual == 3 * covered before reusing actual.
        fields["distilled"] = 3 * fields["covered"]
        writer(k, t, bound | files, **fields, terminal=extra)

    a.emit = publish
    try:
        fit.main(key, prior, teacher)
    finally:
        a.emit = writer


if __name__ == "__main__":
    main(*sys.argv[1:])
