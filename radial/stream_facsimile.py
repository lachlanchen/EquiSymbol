"""Show the physical observations and the optional second image stream side by side."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import torch

from .stream_readability import unlabelled
from .stream_folio import Folio

VERTICAL = "746118d973a8a3cabb2ab8392ce896ae650dbad5b1b39834ec2885e1c33e2366"
HERE = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Pages:
    rubbing: object
    tablet: object
    columns: object
    bindings: dict

    @classmethod
    def attach(cls, agent, *, root=HERE):
        """Use only released components. Roll back on any partial installation."""
        from .stream_old_print import OldPrint
        from .stream_rubbing_reader import Rubbing, CONSENSUS, TRACER, SENSOR
        from .stream_tablet_camera import Tablet, CLASSIFICATION, QUALIFIED

        with agent.guard:
            previous = agent.camera.detector
            try:
                books = OldPrint.attach(agent, VERTICAL, root=root)
                clay = Tablet.attach(agent, root=root)
                bone = Rubbing.attach(agent, root=root)
            except BaseException:
                agent.camera.detector = previous
                raise
        return cls(
            bone,
            clay,
            books,
            dict(
                columns=VERTICAL,
                tablet=QUALIFIED,
                classes=CLASSIFICATION,
                rubbing=CONSENSUS,
                brush=TRACER,
                material=SENSOR,
            ),
        )

    @torch.inference_mode()
    def diagram(self, joint, capture, pack: Callable):
        """No changes to the request, response, spelling or recognizer inputs."""
        kind = capture.kind
        if kind not in ("tablet", "rubbing", "columns"):
            return None
        capture.verify()
        observed = capture.folio
        if not len(observed):
            return None
        if kind == "columns":
            return dict(
                kind=kind,
                mode="transcription",
                count=len(observed),
                source=observed.fingerprint,
                columns=len({c.line for c in observed.cells}),
            )
        if len(observed) > 1024:
            return dict(kind=kind, mode="original", source=observed.fingerprint, count=len(observed))
        if kind == "rubbing":
            result = self.rubbing.draw(capture)
            output, _ = result.transmit(joint)
            info = dict(mode="strokes", threshold=float(result.cutoff))
        else:
            result = self.tablet.signs(observed)
            output, _ = joint.transfer(result.examples)
            output = output.cells
            if (
                output.fingerprint != result.examples.fingerprint
                or len(result.mass) != len(output)
                or len(result.classes) != len(output)
            ):
                raise ValueError("Unmatched photographic candidates")
            info = dict(mode="neighbours", catalogue=list(result.classes), mass=list(result.mass))
        if (
            result.original.fingerprint != observed.fingerprint
            or not isinstance(output, Folio)
            or len(output) != len(observed)
        ):
            raise ValueError("A hypothesis must correspond to one observed position")
        return dict(
            kind=kind, source=observed.fingerprint, count=len(observed), view=pack(joint, output), **info
        )


def untouched(joint, capture, pack: Callable):
    """Supply a second lossless link even when a single sign has a high-confidence label."""
    if capture.kind != "camera" or capture.original is None:
        return None
    if not getattr(capture.view, "sign", None) and len(capture.folio) != 1:
        return None
    w, h = capture.original.size
    # The original upload is retained in the browser for larger photographs.
    if w * h > 2_000_000:
        return None
    return pack(joint, unlabelled(capture.original))
