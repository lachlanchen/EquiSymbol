"""The only prediction inputs are two visual fields. All wording stays private."""

from time import perf_counter
from collections import Counter
import numpy as np
import torch

from equisymbol.review_reader import Reader, UnsupportedPage
from research.customer_questions import emit as earlier
from research.turn_memory.emit import sync
from . import study as s
from .study import c

POLICIES = ("best", "overlap", "original")


def dependencies():
    previous, links = earlier.replay("joint", s.previous.JOINT)
    r = earlier.s.ROOT
    return previous, links | c.pins(
        [
            s.ROOT / "inference.py",
            s.E / "ink_overlap.py",
            s.E / "review_reader.py",
            s.previous.ROOT / "study.py",
            r / "emit.py",
            s.E / "turn_reader.py",
            s.E / "window_system.py",
            "equisymbol/phrase_execution.py",
            "research/turn_memory/emit.py",
            "research/answer_transfer/printer.py",
            "research/visual_reading/reserve.py",
        ]
    )


def model(checkpoint, arm):
    assert arm in s.ARMS
    parent, links = dependencies()
    state = checkpoint["files"][s.MODELS] if arm == "review" else None
    if state:
        c.check(s.WORK / s.MODELS, state)
    assert checkpoint["verified"]
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = dict(weights=parent["weights"], state=state)
    t = perf_counter()
    net = Reader.restore(**cfg, device="cuda:0", capture=True)
    sync()
    return (
        net,
        dict(reader=cfg, legacy=parent["cuts"], restore=perf_counter() - t),
        links,
    )


def specimen(answer, save):
    source, visible = answer.packets()
    return dict(
        start=answer.left,
        end=answer.right,
        length=len(visible.ink),
        unknown=len(visible.unidentified),
        source_eqg=save(source.payload),
        answer_eqg=save(visible.payload),
        text=None if visible.unidentified else "".join(visible.characters),
        boxes=answer.boxes,
        stop="complete",
    )


def one(reader, page, question, save, *, audit=None):
    tic = perf_counter()
    if page is None or question is None:
        return dict(failure="printer", seconds=0.0)
    try:
        result = reader.inspect(page, question, audit=audit)
        picked = dict(
            best=specimen(result.best, save),
            overlap=specimen(result.overlap, save),
            original=specimen(result.step.output, save),
        )
    except UnsupportedPage as err:
        sync()
        # Inadmissible pages and failed glyph captures remain in the roster.
        return dict(failure="input", reason=str(err), seconds=perf_counter() - tic)
    sync()
    return dict(
        failure=None,
        n=len(result.step.observation.original),
        q=result.step.question,
        photographed=result.step.observation.photographed,
        choices=picked,
        odds=result.odds,
        language=result.language,
        map_log_odds=result.map_log_odds,
        peak=result.peak,
        best_value=result.best_value,
        overlap_value=result.overlap_value,
        shifted=result.changed,
        parts=result.seconds,
        seconds=perf_counter() - tic,
    )


def with_decisions(item, meta, threshold):
    if item["failure"] is not None:
        return item
    item["decline"] = bool(item["odds"] <= threshold)
    item["original_decline"] = bool(
        item["map_log_odds"] < meta["legacy"][item["language"]]
    )
    return item


def observed(item, action):
    if item["failure"] is not None:
        return dict(failure=item["failure"])
    return dict(
        **item["choices"][action],
        failure=None,
        reject=item["original_decline" if action == "original" else "decline"],
    )


class Recount:
    """Direct window reweighting, reverse sums of starts and an independent
    prefix calculation of *all* lengths. Audit first ten per domain and view,
    and the two selected utilities in every case via direct intersection sums.
    """

    def __init__(self):
        self.clock = 0.0
        self.scored = 0
        self.whole = Counter()
        self.drift = 0.0
        self.diff = 0.0
        self.ties = 0

    def check(self, tag, answer, law, memory):
        tic = perf_counter()
        self.scored += 1
        n, h = law.shape
        r = np.arange(n)[:, None]
        length = np.arange(1, h + 1)
        for quote, val in (
            (answer.best, answer.best_value),
            (answer.overlap, answer.overlap_value),
        ):
            i, j = quote.left, quote.right
            cover = np.maximum(0, np.minimum(j, r + length) - np.maximum(i, r))
            value = (law * cover * 2 / (j - i + length)).sum()
            self.drift = max(self.drift, abs(float(value) - val))
            assert abs(value - val) < 1.0e-10
        if self.whole[tag] < 10:
            # Recover the normalized full-page law independently.
            table = np.full_like(law, -np.inf)
            q = answer.step.question
            for w, (s0, z) in zip(answer.step.observation.windows, memory, strict=True):
                offset = q + w.first - w.origin
                vals = z.reshape(-1, 96)[offset : offset + w.stop - w.first, :h].astype(
                    "f8"
                )
                table[w.first : w.stop] = (
                    s0
                    + np.log((w.stop - w.first) / n)
                    + vals
                    - np.logaddexp.reduce(vals.ravel())
                )
            total = np.logaddexp.reduce(table.ravel())
            p = np.exp(table - total)
            err = max(abs(total - answer.odds), float(np.max(abs(p - law))))
            assert err < 1e-9
            self.diff = max(self.diff, err)
            back = np.zeros((n + 1, h))
            back[:-1] = np.cumsum(p[::-1], axis=0)[::-1]
            occ = back[np.maximum(0, r + 1 - length), length - 1] - back[1:]
            # Separate column integrals from the forward decision routine.
            weight = (2 / (length[:, None] + length)).dot(occ.T)
            tail = np.zeros((h, n + 1))
            tail[:, :-1] = np.cumsum(weight[:, ::-1], axis=1)[:, ::-1]
            scores = (
                tail[:, :-1]
                - tail[length[:, None] - 1, np.minimum(n, r.T + length[:, None])]
            )
            scores[r.T + length[:, None] > n] = -np.inf
            gap = abs(float(np.max(scores)) - answer.overlap_value)
            alt = int(scores.T.argmax())
            self.ties += int(
                divmod(alt, h)
                != (answer.overlap.left, answer.overlap.right - answer.overlap.left - 1)
            )
            self.drift = max(self.drift, gap)
            assert gap < 1.0e-10 and abs(p.max() - answer.peak) < 1.0e-10
            self.whole[tag] += 1
        self.clock += perf_counter() - tic

    def facts(self):
        return dict(
            scores=self.scored,
            seconds=self.clock,
            complete=dict(self.whole),
            max_utility=self.drift,
            max_mass=self.diff,
            different_maxima_within_tolerance=self.ties,
        )
