"""An optional screenshot reader inside an existing visual language session.

It receives the same positioned ink as the page reader. Its trainable branch
is attached only while answering that particular kind of question. Nothing in
the adapter gets to mutate a stored conversation or select the document.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import json
from time import perf_counter

from safetensors.torch import load as load_tensors
import torch

from equisymbol import reading_recipes
from . import library, pages, session, mark_transfer as m

FILE = "screen.json"
NAME = "screenshot"
FORMAT = "EquiSymbol/ScreenReader/1"


def eligible(report: dict) -> str | None:
    """Recreate the decision from the paired reader results."""

    def better(model, other):
        return report["intervals"][model + "-" + other]["lcs"]["interval"][0] > 0

    def improves(key):
        counts = report["summary"]
        return (
            better(key, "ink")
            and counts[key]["normalized"] >= counts["ink"]["normalized"]
        )

    field = improves("field") and all(
        better("field", k) for k in ("image", "off", "moved", "other_q", "other_p")
    )
    selected = "field" if field else "image" if improves("image") else None
    if selected != report["decision"]["available"]:
        raise ValueError("Inconsistent specialist selection")
    return selected


def package(directory: Path, pin: str, eye):
    """A detached release digest is required even for a locally fitted branch."""
    root = Path(directory)
    raw = (root / FILE).read_bytes()
    if not pin or pages.sha(raw) != pin:
        raise ValueError("Unrecognized screenshot release")
    spec = json.loads(raw)
    arm = spec["selected"]
    if (
        spec["format"] != FORMAT
        or spec["reader"] != eye.stamp
        or arm not in ("image", "field")
        or spec["budget"] != m.BUDGET
        or spec["limit"] != m.LIMIT
        or eligible(spec["report"]) != arm
    ):
        raise ValueError("Wrong model for this page reader")
    content = (root / (arm + ".safetensors")).read_bytes()
    if pages.sha(content) != spec["weights"]:
        raise ValueError("Damaged screenshot weights")
    return spec, content


@contextmanager
def ink(language):
    with language._lock:
        if language._writers is None:
            raise RuntimeError("This language session has closed")
        with reading_recipes.writer(language._writers.app, "ink") as writer:
            yield writer


class Session(session.Session):
    """Share one page camera, one lock and one language model. All older modes remain."""

    @classmethod
    def attach(cls, active, directory, pin):
        if active.writer is None:
            raise ValueError("The screenshot writer needs a companion")
        with active.lock:
            spec, content = package(directory, pin, active.eye)
            with ink(active.writer) as writer, torch.random.fork_rng(devices=[]):
                if writer.about != spec["system"]:
                    raise ValueError("Different base model")
                d = m.Change(writer.net.model, spec["selected"])
                d.load_state_dict(load_tensors(content), strict=True)
                if any(not torch.isfinite(p).all() for p in d.parameters()):
                    raise ValueError("Nonfinite adapter state")
                branch = d.eval().requires_grad_(False).to(writer.net.device)
            obj = cls(active.eye, active.writer, active.shelf)
            obj.lock = active.lock
            obj.pin = pin
            obj.branch = branch
            return obj

    @property
    def modes(self):
        return super().modes + (NAME,)

    @property
    def about(self):
        return super().about | dict(
            screenshot=dict(
                kind=self.branch.kind,
                release=self.pin,
                parameters=sum(p.numel() for p in self.branch.parameters()),
                limit=m.LIMIT,
                budget=m.BUDGET,
            )
        )

    def _page(self, page, question, mode):
        if mode != NAME:
            return super()._page(page, question, mode)
        volume = {}
        if library.is_volume(page):
            volume["volume"], page = self.page(page).select(self.eye, question)
        reply = self.eye.ask(question, page=page)
        if volume and volume["volume"]["query"] != reply.question.key:
            raise ArithmeticError("Search and writing used different questions")
        tic = perf_counter()
        data = m.from_reply(reply)
        focus = perf_counter() - tic
        with ink(self.writer) as writer:
            prediction = m.write(writer, data, self.branch)
        record, assets = prediction.export()
        if record["question"] != reply.question.key or record["view"] != pages.identity(
            data.picture
        ):
            raise ArithmeticError("Wrong visual input")
        record.update(
            plan=data.plan.record(), projection=data.field.describe(), focus_s=focus
        )
        session.trace_reply(self.eye, reply, record, assets)
        captured = reply.export(full=True)
        out = dict(evidence=captured.record, written={NAME: record}, **volume)
        files = dict(captured.files)
        files.update({f"{NAME}-{k}": v for k, v in assets.items()})
        return out, files
