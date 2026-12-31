"""A review and question as two streams of ink. Return the actual marks of a quotation."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import json
import torch
from safetensors.torch import load

from . import turn_reader as t
from .ink_overlap import conditional, select
from .window_system import Run, layout, m

DEFAULT = t.ws.DEFAULT.parent / "review-reading"


class UnsupportedPage(ValueError):
    """The input page or question could not be segmented."""


class _Intervals(Run):
    """Expose full native scores alongside the unchanged original choice."""

    def __init__(self, net, lexicon, capture):
        self.records = []
        self.graph_scores = {}
        self.flat = None
        super().__init__(net, lexicon, capture)

    def _record(self, t, p, lane):
        replay = super()._record(t, p, lane)
        self.graph_scores[t, p] = self.flat
        return replay

    def _read(self, field):
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            out = self.scorer(field, self.bounds)
        self.flat = out.logits.flatten()
        self.current = m.summarize(out).flatten()
        return torch.stack((self.current[0], self.current[1].exp()))

    @torch.inference_mode()
    def read(self, part, *args):
        record = super().read(part, *args)
        flat = (
            self.graph_scores[layout(*self.last_layout)] if self.buffers else self.flat
        )
        self.records.append((record[2], flat.float().cpu().numpy().copy()))
        return record


@dataclass(frozen=True)
class Reply:
    step: t.Step
    best: t.Answer
    overlap: t.Answer
    odds: float
    map_log_odds: float
    language: int
    peak: float
    best_value: float
    overlap_value: float
    changed: bool
    seconds: dict

    def choose(self, mode):
        if mode == "best":
            return self.best
        if mode == "overlap":
            return self.overlap
        raise ValueError("Unknown interval decision")


class Reader:
    """One visual pass and two possible ways of choosing a quotation."""

    def __init__(self, model, threshold=None, mode="best"):
        self.model = model
        self.threshold = threshold
        self.mode = mode

    @classmethod
    @torch.inference_mode()
    def restore(
        cls,
        weights,
        *,
        state=None,
        root=DEFAULT,
        device="cpu",
        capture=False,
        threshold=None,
        mode="best",
    ):
        reader = t.Reader.restore(
            root=root, arm="joint", state=None, device=device, graphs=False, **weights
        )
        predictor = reader.system.attention.scorer
        if state:
            update = load(t.checked(Path(root) / "review.safetensors", state))
            predictor.load_state_dict(update, strict=True)
        predictor.requires_grad_(False).eval()
        if not all(torch.isfinite(p).all() for p in predictor.parameters()):
            raise ArithmeticError("Invalid review weights")
        reader.system.attention = _Intervals(
            predictor, reader.system.attention.lexicon, capture
        )
        return cls(reader, threshold, mode)

    @classmethod
    def load(cls, sha256, *, root=DEFAULT, device="cpu", capture=False):
        release = json.loads(t.checked(Path(root) / "release.json", sha256))
        if release["format"] != "EquiSymbol/Review/1":
            raise ValueError("Unknown release")
        return cls.restore(
            **release["reader"], root=root, device=device, capture=capture
        )

    @torch.inference_mode()
    def inspect(self, page, question, *, audit=None):
        with self.model.lock:
            t0 = perf_counter()
            memory = self.model.system.attention.records
            memory.clear()
            try:
                try:
                    visible = self.model.open(page)
                    step = visible.ask(question)
                except ValueError as exc:
                    raise UnsupportedPage(str(exc)) from exc
                # Quoting from actual pixels must succeed for the existing rule too.
                _ = step.output.packets()
                t1 = perf_counter()
                windows = step.observation.windows
                q = step.question
                original = m.combine(windows, q, step.views)
                law, total = conditional(windows, q, memory, m.INTERVAL)
                t2 = perf_counter()
                high, proposed = select(law)
                first = (original.left, original.right)
                best = t.quoted(
                    step.observation, high.start, high.stop, high.mass, None
                )
                other = t.quoted(
                    step.observation, proposed.start, proposed.stop, proposed.mass, None
                )
                t3 = perf_counter()
                answer = Reply(
                    step,
                    best,
                    other,
                    total,
                    original.log_odds,
                    original.language,
                    high.mass,
                    high.utility,
                    proposed.utility,
                    first != (high.start, high.stop),
                    dict(read=t1 - t0, distribution=t2 - t1, answer=t3 - t2),
                )
                if audit is not None:
                    audit(answer, law, memory)
                return answer
            finally:
                memory.clear()

    def read(self, page, question):
        if self.threshold is None:
            raise ValueError("No calibrated acceptance rule")
        output = self.inspect(page, question)
        return output.choose(self.mode) if output.odds > self.threshold else None
