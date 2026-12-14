"""Compare anonymous marks across a question and page. No codebook required.

The union of inputs supplies a temporary alphabet. Pair at most two
different drawings per temporary feature address, only across fields.
An accepted pair changes repeat evidence, never a physical return address.
"""

from __future__ import annotations
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

MINIMUM = 0.65
MARGIN = 0.05
PARAMETERS = 20608
FACTOR = 8.0
FOLDER = Path("evidence/stream-v1/page-encoder/glance/link")
ROOT = Path(__file__).resolve().parents[1]


def unit(a):
    return a / np.maximum(np.sqrt((a * a).sum(axis=-1, keepdims=True)), 1e-12)


def candidates(sim, qa, pa):
    """Reciprocal top scores with separated runners-up on *both* sides.

    qa and pa contain distinct integer aliases in first occurrence order.
    All nonempty images participate in the margins, even the protected ones.
    """
    if sim.shape != (len(qa), len(pa)) or not np.isfinite(sim).all():
        raise ValueError("Expected a finite cross-field similarity matrix")
    if not len(qa) or not len(pa):
        return {}
    if len(qa) != len(set(qa)) or len(pa) != len(set(pa)):
        raise ValueError("Require unique query and passage symbols")

    def margins(x):
        if x.shape[1] == 1:
            return np.full(len(x), np.inf)
        part = np.partition(x, -2, axis=1)
        return part[:, -1].astype(np.float64) - part[:, -2]

    ibest = sim.argmax(axis=0)
    jbest = sim.argmax(axis=1)
    col, row = margins(sim.T), margins(sim)
    shared = set(qa).intersection(pa)
    return {
        int(qa[i]): int(pa[j])
        for i, j in enumerate(jbest)
        if qa[i] not in shared
        and pa[j] not in shared
        and ibest[j] == i
        and row[i] >= MARGIN
        and col[j] >= MARGIN
        and float(sim[i, j]) >= MINIMUM
    }


def check(ids, q):
    if (
        not isinstance(ids, np.ndarray)
        or ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not 0 < q < len(ids) <= 960
        or ids.min() < 0
    ):
        raise ValueError("A page needs two nonempty fields and at most 960 distinct cells")


def collapse(ids, q, links):
    """Return the private quotient *only* for comparisons between fields."""
    check(ids, q)
    if not links:
        return ids.copy()
    a = set(ids[:q].tolist())
    b = set(ids[q:].tolist())
    if not (
        set(links) <= a - b and set(links.values()) <= b - a and len(set(links.values())) == len(links)
    ):
        raise ValueError("A link cannot replace an exact match, point backwards or share a target")
    result = ids.copy()
    result[:q] = [links.get(i, i) for i in ids[:q].tolist()]
    return result


def shifted(links):
    if not links:
        return {}
    right = list(links.values())
    return dict(zip(links, right[1:] + right[:1], strict=True))


def runs(ids, q):
    check(ids, q)
    result = np.zeros((len(ids), 10), np.uint8)
    cond = ids[:q, None] == ids[None, q:]
    for j, k in enumerate((1, 2, 4, 8, 16)):
        if cond.size == 0:
            break
        if k > 1:
            half = k // 2
            cond = cond[:-half, :-half] & cond[half:, half:]
        for field, present in ((result[:q], cond.any(1)), (result[q:], cond.any(0))):
            field[: len(present), 2 * j] = present
            field[k - 1 :, 2 * j + 1] = present
    return result


class Link:
    def __init__(self, state):
        spec = {
            "hidden.weight": (64, 256),
            "hidden.bias": (64,),
            "code.weight": (64, 64),
            "code.bias": (64,),
        }
        if set(state) != set(spec) or any(
            v.dtype != np.float32 or v.shape != spec[k] or not np.isfinite(v).all()
            for k, v in state.items()
        ):
            raise ValueError("Unknown visual matcher weights")
        self.first = state["hidden.weight"].T
        self.second = state["code.weight"].T
        self.b1 = state["hidden.bias"]
        self.b2 = state["code.bias"]

    @classmethod
    def load(cls, pin, *, root=ROOT, file=None):
        seal = (Path(root) / FOLDER / "fit.json").read_bytes()
        if sha256(seal).hexdigest() != pin:
            raise ValueError("Unrecognized print matcher")
        fit = json.loads(seal)
        weights = Path(file) if file else Path(root) / fit["file"]
        if (
            fit["parameters"] != PARAMETERS
            or fit["thresholds"] != [MINIMUM, MARGIN]
            or sha256(weights.read_bytes()).hexdigest() != fit["sha256"]
        ):
            raise ValueError("Incompatible or damaged print matcher")
        return cls(load_file(str(weights)))

    def project(self, pictures):
        h = (unit(pictures) * FACTOR) @ self.first + self.b1
        return unit((h / (1 + np.exp(np.clip(-h, -80, 80)))) @ self.second + self.b2)

    def infer(self, pictures, ids, q, *, raw=False):
        """Pictures are 16×16 areas of ink, normalized to [0,1]."""
        check(ids, q)
        if (
            pictures.dtype != np.float32
            or pictures.ndim != 2
            or pictures.shape[1] != 256
            or ids.max() >= len(pictures)
            or not 0 <= pictures.min() <= pictures.max() <= 1
        ):
            raise ValueError("Invalid observation")
        visible = pictures.max(axis=-1) > 0

        def distinct(part):
            return [i for i in dict.fromkeys(part.tolist()) if visible[i]]

        left = distinct(ids[:q])
        right = distinct(ids[q:])
        if not (left and right) or set(left) <= set(right) or set(right) <= set(left):
            return {}
        # Compute each optical observation only once, including shared shapes.
        seen = list(dict.fromkeys(left + right))
        view = pictures[seen]
        feature = unit(view) if raw else self.project(view)
        ix = {k: i for i, k in enumerate(seen)}
        sim = feature[: len(left)] @ feature[[ix[k] for k in right]].T
        return candidates(sim, left, right)

    def apply(self, observation, *, raw=False):
        links = self.infer(observation.pictures, observation.index, observation.query, raw=raw)
        if not links:
            return observation, links
        apparent = collapse(observation.index, observation.query, links)
        margins = observation.margins.copy()
        margins[:, 8:] = runs(apparent, observation.query)
        return observation._replace(margins=margins), links
