"""Read the glyph layer of typed, encoded and photographed requests.

Raw cuts remain available when the line network and illustration detector
propose a mixed reading. A framed glyph plate does not pass through OCR.
"""

from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .stream_engine import HERE
from .stream_inline import Paragraph
from .stream_paragraph import combine
from .stream_print import Verified
from .stream_unified import Query
from .stream_vision import image_from

INLINE = "66113a9ad90715a21cafc2e4f5a79c72873c2784d5e51ec354f3b9e6e7615e7a"
PRINT = "5d1598abb0d77c9cf2dccd947d42d496f239ad8a32d993dec31be527115d8710"
SEAL = "c35840c0f07675892e6277b3a896a6d65b67adf6676378f10aeaa86e27032710"


def checked(file, expected):
    payload = file.read_bytes()
    if not expected or hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Wrong release of {file.name}")
    return json.loads(payload)


@dataclass(frozen=True)
class Exposure:
    query: Query
    original: Query
    lines: tuple

    def audit(self):
        return [
            None
            if r is None
            else dict(
                picture_positions=r.positions,
                boxes=r.boxes,
                origins=r.origins,
                raw=r.raw.folio.fingerprint,
                surface=r.surface.fingerprint,
                plane=r.page.size,
            )
            for r in self.lines
        ]


class Sight:
    """Attach a verified trainable inline image detector to the same camera.

    In automatic mode the proposed reading replaces raw cuts only if a picture
    was detected. With project=True also use CTC on ordinary print. In either
    mode keep the full untreated camera response in Exposure.original.
    """

    def __init__(self, agent, detector):
        self.agent, self.detector = agent, detector

    @classmethod
    def attach(cls, agent, *, contrast=None, root=HERE, device="cpu"):
        local = Path(root) / ".local/stream-v1/inline"
        public = Path(root) / "evidence/stream-v1/inline"
        record = checked(public / "print/freeze.json", SEAL)
        base = checked(public / "fit.json", INLINE)
        thresholds = record["thresholds"]
        if contrast is None:
            verification = checked(public / "print/fit.json", PRINT)
            pin = verification["file"]["weights"]
            path = local / "print/check.safetensors"
            threshold = thresholds["check"]
        else:
            freeze = checked(public / "contrast/freeze.json", contrast)
            if freeze["early"] != SEAL:
                raise ValueError("Unexpected print model")
            verification = checked(public / "contrast/fit.json", freeze["fit"])
            pin = verification["files"]["weights"]
            path = local / "contrast/filter.safetensors"
            threshold = freeze["thresholds"]["contrast"]
        with agent.guard:
            main = Paragraph.load(
                local / "inline.safetensors",
                expected=base["file"]["weights"],
                threshold=thresholds["baseline"],
                device=device,
            )
            return cls(
                agent, Verified.load(main, path, expected=pin, threshold=threshold, device=device)
            )

    def see(self, value, question=None, history=(), *, project=False):
        with self.agent.guard:
            q = self.agent.see(value, question, history=history)
            captures, carriers, lines = [], [], []
            spelling = self.agent.joint.alphabet.spelling
            for (source, seen), path in zip(
                [(value, q.seen)] + ([] if q.question is None else [(question, q.question)]),
                q.carriers,
                strict=True,
            ):
                run = None
                if (
                    seen.kind == "camera"
                    and seen.plane is not None
                    and getattr(seen.view, "sign", None) is None
                ):
                    plane = image_from(source)
                    if min(plane.size) >= 2 and getattr(seen.view, "orientation", None) is not None:
                        marks = self.detector.candidates(plane)
                        if marks or project:
                            trial = combine(plane, seen, marks, spelling)
                            if trial.surface:
                                run = trial
                                seen, path = self.agent._capture(run.surface)
                                if seen.folio.fingerprint != run.surface.fingerprint:
                                    raise RuntimeError("Mixed stream changed during transfer")
                captures.append(seen)
                carriers.append(path)
                lines.append(run)
            use = Query(
                captures[0], captures[1] if len(captures) == 2 else None, q.history, tuple(carriers)
            )
            return Exposure(use, q, tuple(lines))
