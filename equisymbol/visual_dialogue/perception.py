"""Read a scene without discarding the paper or identifying a crop with its name.

Printing, scanning and recognition have separate, reusable results. Only the
question picture is eligible for the learned reading choice. A source beside it
keeps its original resolution and geometry and always goes through vision.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from time import monotonic
import torch

from . import mixed, printed_question as printed, reading, session


@dataclass(frozen=True)
class Observation:
    """A lossless page plus two fallible ways of dividing it into characters."""

    item: reading.Input
    inspection: printed.Inspection | None
    cuts: reading.Input | None
    elapsed: float
    reason: str | None = None

    @property
    def marks(self):
        return self.inspection.marks if self.inspection else None

    def record(self):
        result = dict(seconds=self.elapsed, fallback=self.reason)
        if self.inspection:
            result.update(self.inspection.evidence())
        return result

    def save(self, prefix):
        data = {}
        if self.inspection:
            data[prefix + "/plane.png"] = reading.png(self.inspection.capture.plane)
        for group, entry in (("crops", self.cuts), ("proposed", self.marks)):
            if entry:
                data[f"{prefix}/{group}.eqg"] = entry.assets()["glyphs.eqg"]
        return data


class Camera:
    """The ordinary path observes the picture but never replaces it with a guess."""

    def __init__(self, mode="photo", *, selector=None, eye=None):
        if mode not in (*printed.VIEWS, "choice"):
            raise ValueError("Unknown print mode")
        if (mode == "choice") != (selector is not None):
            raise ValueError("Supply a fitted selector only with print mode choice")
        self.mode = mode
        self.selector = selector
        self.eye = eye

    def observe(self, item):
        if item.page is None:
            raise ValueError("Character observation needs a positioned page")
        start = monotonic()
        # The general image path permits large diagrams. Bound the secondary
        # high-resolution line scan separately, retaining every source pixel.
        w, h = item.page.size
        if w * h > 8_000_000 or min(w, h) < 8 or max(w, h) > 8192:
            return Observation(
                item, None, None, monotonic() - start, "outside_line_limits"
            )
        if self.eye is None:
            try:
                self.eye = printed.Eye()
            except FileNotFoundError:
                return Observation(
                    item, None, None, monotonic() - start, "weights_unavailable"
                )
        photo = reading.png(item.picture())
        try:
            found = self.eye.read(photo)
        except ValueError:
            return Observation(
                item, None, None, monotonic() - start, "no_optical_reading"
            )
        cells = found.capture.folio
        try:
            cuts = reading.channel(cells) if len(cells) else None
        except ValueError:
            return Observation(
                item, found, None, monotonic() - start, "outside_strip_limits"
            )
        return Observation(item, found, cuts, monotonic() - start)

    def look(self, query, page=None, *, follow=False, sight=False):
        observations = {
            k: self.observe(item)
            for k, item in (("question", query), ("page", None if follow else page))
            if item is not None and item.page is not None
        }
        mode = "photo"
        utilities = None
        q = observations.get("question")
        if q and q.inspection and not (page or sight or follow):
            mode = self.mode
            if mode == "choice":
                mode, utilities = self.selector.predict(q.inspection.features)
        return Scene(query, page, observations, mode, utilities, sight, follow)


@dataclass(frozen=True)
class Turn(reading.Turn):
    optics: dict[str, Observation]

    def export(self, model):
        rec, files = reading.Turn.export(self, model)
        if self.optics:
            rec["optics"] = {}
            for key, entry in self.optics.items():
                extra = entry.save(key)
                rec["optics"][key] = entry.record()
                files.update(extra)
                rec["files"].update(
                    {k: sha256(v).hexdigest() for k, v in extra.items()}
                )
        return rec, files


@dataclass(frozen=True)
class Scene:
    question: reading.Input
    page: reading.Input | None
    observations: dict[str, Observation]
    mode: str
    utilities: dict[str, float] | None
    sight: bool
    follow: bool

    @torch.inference_mode()
    def write(self, dialog, *, limit, before_feedback=None):
        """Construct exactly one question, then start the common free writer."""
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 1024
        ):
            raise ValueError("Use a positive answer limit up to 1024")
        model = dialog.model
        planned = self.mode
        effective = planned
        issue = None
        if planned != "photo":
            item = self.observations["question"]
            request, effective, issue = printed.present(
                model.proc, reading.png(self.question.picture()), item.marks, planned
            )
        if effective == "photo":
            result, receipt = mixed.write(
                dialog,
                self.question,
                mode="compact" if self.sight else "auto",
                limit=limit,
                follow=self.follow,
                before_feedback=before_feedback,
            )
        else:
            if dialog.source is not None or self.follow:
                raise ValueError("Automatic print choice is for a single question")
            with model.lock:
                dialog._check()
                dialog.active = True
                try:
                    with model.enabled():
                        a, h = dialog._generate(
                            request, None, limit, before_feedback, None, None
                        )
                    dialog.history = h
                finally:
                    dialog.active = False
                result = session.Result(
                    a, self.question, model.name, len(request.ids), 0, False, False
                )
            receipt = mixed.Plan(
                request, "optical" if effective == "marks" else "combined"
            ).receipt()
        if "question" in self.observations:
            receipt["print"] = dict(
                selected=planned,
                used=effective,
                fallback=issue or self.observations["question"].reason,
                estimates=self.utilities,
            )
        return Turn(
            self.question,
            self.page,
            receipt["route"] == "lexical",
            result,
            self.observations,
        ), receipt


def look(camera, query, page=None, *, follow=False, sight=False):
    if camera is None:
        return Scene(query, page, {}, "photo", None, sight, follow)
    return camera.look(query, page, follow=follow, sight=sight)
