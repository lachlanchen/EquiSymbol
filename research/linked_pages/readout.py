"""Read-only first-action observer. BF16 round trips must be bit exact."""

import numpy as np
from equisymbol.visual_dialogue import surface

NAME = "first.bf16"
BYTES = surface.SIZE * 2


class Observe:
    def __init__(self, file):
        self.file = file
        self.calls = 0

    def __call__(self, step, scores):
        if step != 0:
            return
        # Scores are float32 lifts of the frozen head's bf16 output. Require
        # this identity instead of silently imposing another quantization.
        x = scores.detach().float().cpu().contiguous().numpy()
        if x.ndim != 2 or x.shape[1] != surface.SIZE or not np.isfinite(x).all():
            raise ValueError("Expected a complete matrix of finite scores")
        bits = x.view(np.uint32)
        if np.any(bits & 65535):
            raise ArithmeticError("The returned logits are not exact BF16 values")
        raw = (bits >> 16).astype("<u2").tobytes()
        if self.file.write(raw) != len(x) * BYTES:
            raise IOError("Short logit write")
        self.calls += len(x)


def restore(stream):
    data = stream.read(BYTES)
    if not len(data):
        raise EOFError("Missing first action scores")
    if len(data) != BYTES:
        raise ValueError("Incomplete logit row")
    return (np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def check(scores, out):
    valid = np.concatenate((scores[: surface.CONTENT], scores[list(surface.STOPS)]))
    if not np.isfinite(valid).all():
        raise ValueError("Missing comparison score")
    top = valid.max()
    n = int((valid == top).sum())
    k = out.feedback[0]
    if (
        not (0 <= k < surface.CONTENT or k in surface.STOPS)
        or scores[k] != top
        or out.decisions[0].ties != n
    ):
        raise ArithmeticError("Stored score vector disagrees with the first decision")
    if n > 1:
        # Same physical path and same tie-breaking rule as the original call.
        pen = surface.Surface()
        if pen.step(scores) != k:
            raise ArithmeticError("Changed tie winner")
