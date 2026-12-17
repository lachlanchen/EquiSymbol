"""Use the same optical field on both sides of a reading request.

A repeated window has a distribution even when neither image has an agreed
transcription. The camera sees the entire image before any phrase decisions.
"""

from __future__ import annotations
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import numpy as np
import torch
from . import page_flow as flow
from .visual_features import MIN_POSTERIOR
from .visual_runs import expected, LENGTHS, MAX_CELLS
from .uncertain_page import Field
from .phrase_system import Observed

COUNT = 4


@lru_cache(maxsize=1)
def kernel():
    """Only fixed repository source is compiled. No user data enters the compiler."""
    with TemporaryDirectory(prefix="paired-runs-") as d:
        path = Path(d) / "windows.so"
        run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-Werror",
                "-Wall",
                "-Wextra",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(path),
            ],
            check=True,
        )
        module = ct.CDLL(str(path))
        module.paired.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 5
        module.paired.restype = ct.c_int
    return module


def _bracket(indices, weights, traces, pairs):
    """Rows within the pattern, four alternative ranks, sites in the other field."""
    if pairs.ndim != 2 or min(pairs.shape) < 1 or sum(pairs.shape) > MAX_CELLS:
        raise ValueError("The complete pair must fit the visual reader")
    m, n = pairs.shape
    if indices.shape != (m, COUNT) or weights.shape != (m, COUNT) or traces.shape != (m, COUNT, n):
        raise ValueError("Incomplete candidate table")
    data = [
        np.require(a, dtype=dtype, requirements=["A", "C"])
        for a, dtype in zip((indices, weights, traces, pairs), ("i4", "f4", "f4", "f4"), strict=True)
    ]
    result = np.zeros((m, len(LENGTHS), 2), np.float64)
    code = kernel().paired(m, n, *(v.ctypes.data for v in (*data, result)))
    if code:
        raise ValueError("Invalid window table " + str(code))
    return result


def _directions(pattern, search, pairwise):
    mass, ids = pattern.topk(COUNT, dim=1, sorted=True)
    other = search.index_select(1, ids.flatten()).T.reshape(len(pattern), COUNT, len(search))
    return _bracket(ids.int().cpu().numpy(), mass.cpu().numpy(), other.cpu().numpy(), pairwise)


@dataclass(frozen=True)
class SharedInk:
    """Double-precision estimates under independent draws, before rounding to model features."""

    question: np.ndarray
    page: np.ndarray

    def widths(self):
        rows = []
        for x, y in ((self.question, self.page), (self.page, self.question)):
            for j, length in enumerate(LENGTHS):
                if length <= min(len(x), len(y)):
                    lower, upper = x[: len(x) - length + 1, j, :].T
                    rows.append(upper - lower)
        return np.concatenate(rows)

    def layout(self):
        # The previous function owns the eight geometry channels.
        m, n = len(self.question), len(self.page)
        x = expected(np.zeros(m, np.int32), np.zeros((m, n), np.float32))
        for start, z in ((0, self.question), (m, self.page)):
            for j, k in enumerate(LENGTHS):
                if k > min(m, n):
                    continue
                p = z[: len(z) - k + 1, j, :].mean(1)
                x[start : start + len(p), 8 + 2 * j] = p
                x[start + k - 1 : start + len(z), 9 + 2 * j] = p
        return x


@torch.inference_mode()
def match(first, second):
    if (
        first.ndim != 2
        or second.ndim != 2
        or first.shape[1] != second.shape[1]
        or first.shape[1] < COUNT
    ):
        raise ValueError("Use the same alphabet of at least four shapes")
    if first.dtype != torch.float32 or second.dtype != torch.float32 or first.device != second.device:
        raise ValueError("Use binary32 probabilities on the same device")
    if not min(len(first), len(second)) or len(first) + len(second) > MAX_CELLS:
        raise ValueError("Use nonempty sources within the physical limit")
    for v in (first, second):
        if not bool(((v.amin() >= 0) & ((v.sum(1) - 1).abs().amax() < 1e-5)).item()):
            raise ValueError("Require normalized site probabilities")
    # Diagonal products of these overlaps give expected counts exactly in real arithmetic.
    pairs = (first @ second.T).cpu().numpy()
    return SharedInk(_directions(first, second, pairs), _directions(second, first, pairs.T))


@dataclass(frozen=True)
class Reading:
    """A picture with a reversible observation layer and the local categorical laws."""

    field: Field
    probabilities: torch.Tensor
    winners: torch.Tensor
    owner: object

    def __len__(self):
        return len(self.field)

    def stream(self, proposed=False):
        return self.field.stream(proposed=proposed)

    def bytes(self):
        return (
            self.probabilities.nbytes
            + self.winners.nbytes
            + self.field.boxes.nbytes
            + self.field.confidence.nbytes
            + self.field.choices.nbytes
        )


@dataclass(frozen=True)
class Pair:
    question: Reading
    page: Reading
    observation: Observed
    estimates: SharedInk | None

    def answer(self, *, erase=False):
        return self.observation.answer(self.page.owner.attention, erase=erase)


@torch.inference_mode()
def scan(reader, source):
    if isinstance(source, Reading):
        if source.owner is not reader:
            raise ValueError("Use the reader that measured this field")
        return source
    im, plane, _ = flow.unpack(source)
    boxes, gap, states = reader._located(plane) if plane is not None else reader._centers(im)
    if not 0 < len(boxes) < MAX_CELLS:
        raise ValueError("One image exceeds the window")
    x = reader.eye.key(states).to(reader.keys.dtype)
    law = ((x @ reader.keys.T).float() * reader.scale).softmax(-1)
    gaps = torch.as_tensor(gap, device=reader.device, dtype=torch.bool)
    law.masked_fill_(gaps[:, None], 0)
    law[:, 0].masked_fill_(gaps, 1)
    high, winners = law.max(dim=1)
    slots = reader.space.slots.index_select(0, winners)
    keep = gaps | ((slots > 0) & (high >= MIN_POSTERIOR))
    chosen = slots.masked_fill(~keep, -1).int().cpu().numpy()
    fields = im, boxes, chosen, high.cpu().numpy(), reader.register
    page = Field(*fields) if plane is None else flow.GrayField(*fields, plane)
    return Reading(page, law, winners, reader)


@torch.inference_mode()
def pair(reader, question, page, *, fixed=False):
    a = scan(reader, question)
    b = scan(reader, page)
    if len(a) + len(b) > MAX_CELLS:
        raise ValueError("Inputs exceed the joint window")
    estimates = None
    if fixed:
        targets = b.probabilities.index_select(1, a.winners).T
        features = expected(a.winners.cpu().numpy(), targets.cpu().numpy())
    else:
        estimates = match(a.probabilities, b.probabilities)
        features = estimates.layout()
    qrow = reader.embeddings.index_select(0, a.winners)
    prow = reader.embeddings.index_select(0, b.winners)
    keys = reader.rank[np.concatenate([a.field.choices, b.field.choices])]
    obs = Observed(b.field, a.stream(), qrow, prow, features, keys)
    return Pair(a, b, obs, estimates)
