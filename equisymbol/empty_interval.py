"""Measure confidence in a visible quotation and its margin over no answer.

The decision uses only the selected interval, the first site's two logits
and the partition function of the admissible rectangles.
"""

import math
import threading
import numpy as np
from equisymbol.ink_span.answer import Answer
from equisymbol.ink_span.interval import interval


def margins(scores, offset, limit=128):
    z = np.asarray(scores, dtype=np.float64)
    if (
        z.ndim != 2
        or z.shape[1] != 2
        or not 3 <= offset < len(z) - 1
        or len(z) > 512
        or not np.isfinite(z).all()
    ):
        raise ValueError("Need a complete, finite question and a single page window")
    left, right = z[offset:-1].T
    start, end, best = interval(left, right, limit)
    cap = min(len(right), limit)
    ends = np.lib.stride_tricks.sliding_window_view(
        np.pad(right, (0, cap - 1), constant_values=-np.inf), cap
    )
    logq = -math.log(float(np.exp(left[:, None] + ends - best).sum()))
    null = float(z[0].sum())
    return dict(
        span=[int(start), int(end)],
        energy=best,
        background=null,
        confidence=logq,
        empty=best - null,
    )


def decide(answer, stats, method, threshold=None):
    if answer.status != "complete":
        return answer
    if method in ("always", "original"):
        return answer
    if method == "zero":
        method, threshold = "empty", 0.0
    if (
        method not in ("confidence", "empty")
        or threshold is None
        or not math.isfinite(threshold)
    ):
        raise ValueError("Select the margin and its fixed threshold")
    if stats[method] > threshold:
        return answer
    return Answer("empty", answer.passage, answer.question, answer.cuts)


class Reader:
    """A single call obtains the actual optical result and its decision margins."""

    def __init__(self, net, method="zero", threshold=None):
        self.net = net
        self.method = method
        self.threshold = threshold
        self.lock = threading.Lock()

    def proposal(self, *args, **kwargs):
        captured = []

        def receive(_, inputs, output):
            captured.append(output[1][0].detach().double().cpu().numpy())

        with self.lock:
            handle = self.net.language.reader.register_forward_hook(receive)
            try:
                r = self.net.read(*args, **kwargs)
            finally:
                handle.remove()
        if r.status != "complete":
            if captured:
                raise RuntimeError("Unexpected successful language call")
            return r, {}
        if len(r.passage) + len(r.question) > 509:
            return Answer("window_limit", r.passage, r.question, r.cuts), {}
        if len(captured) != 1:
            raise RuntimeError("Expected one passage window")
        m = margins(captured[0], len(r.question) + 2)
        if tuple(m["span"]) != tuple(r.span) or m["energy"] != r.score:
            raise RuntimeError("Disagreement in quoted coordinates")
        return r, m

    def read(self, *args, **kwargs):
        return decide(*self.proposal(*args, **kwargs), self.method, self.threshold)
