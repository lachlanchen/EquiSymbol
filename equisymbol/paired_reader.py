"""Apply just the reader admitted by the two-print research comparison.

The base reader needs only the public Plane release. A learned correction is
private, restricted to local research, and requires both its weight file and
an externally pinned recount. Other input and output modes stay unchanged.
"""

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import json

from . import passage, language, reading_recipes
from .visual_dialogue import reading_gain as gain

EVIDENCE = Path("evidence/stream-v1/whole-passage")
WEIGHTS = Path(".local/stream-v1/whole-passage/weights")


def _record(root, stage, expected):
    data = (Path(root) / (stage + ".json")).read_bytes()
    if not expected or sha256(data).hexdigest() != expected:
        raise ValueError(f"Different {stage} receipt")
    record = json.loads(data)
    if record["stage"] != stage:
        raise ValueError("Wrong role")
    return record


@dataclass(frozen=True, slots=True)
class Selection:
    name: str
    receipt: str
    state: dict | None = field(default=None, repr=False, compare=False)
    digest: str | None = None
    identity: str | None = None

    @classmethod
    def load(cls, receipt, *, folder=WEIGHTS, evidence=EVIDENCE):
        recount = _record(evidence, "recount", receipt)
        result = _record(evidence, "result", recount["result"])
        close = _record(evidence, "sealed", result["sealed"])
        fit = _record(evidence, "fit", close["fit"])
        name = recount["local"]
        decision = result["decision"]
        if not (
            recount["passed"] is True
            and close["closed"] is True
            and close["labels_read"] is False
            and fit["first_verified"] is True
            and fit["gpu"]["plane"] == reading_recipes.ROTATIONS["plane"]
            and fit["gpu"]["origin"] == reading_recipes.gain_release.ORIGIN
            and name == decision["local"]
            and name in ("plane", "mean", "tilt")
        ):
            raise ValueError("Inconsistent reader receipts")
        if name == "plane":
            return cls(name, receipt)
        if decision["eligibility"][name]["passed"] is not True:
            raise ValueError("Reader did not qualify")
        row = fit["updates"][name]
        weights = gain.read(Path(folder) / (name + ".safetensors"), digest=row["sha"])
        if gain.identity(weights) != row["terminal"]:
            raise ValueError("Different terminal correction")
        return cls(name, receipt, weights, row["sha"], row["terminal"])

    def read(self, model, page, question=None, *, layout="proportional"):
        """Read one short passage. Select the weights once for both typesettings."""
        if self.name == "plane":
            return passage.read(model, page, question, layout=layout)
        if (
            self.name not in ("mean", "tilt")
            or not self.receipt
            or not self.digest
            or self.state is None
            or gain.identity(self.state) != self.identity
        ):
            raise ValueError("Unknown or altered reading update")
        from .visual_dialogue import (
            answer_extent as extent,
            ink_writer,
            reading_edition,
        )
        from .visible_reply import Carrier
        from radial.ilm.tokens import lexicon
        from radial.stream_folio import png

        with model._lock:
            parts, sheet, shown, info = passage._prepare(
                model, page, question, layout, True
            )
            with reading_recipes.writer(model._writers.app, "plane") as engine:
                request = extent.request(engine.proc, shown)
                with gain.install(
                    engine.net.model,
                    self.state,
                    origin=reading_recipes.gain_release.ORIGIN,
                ):
                    (answer,) = ink_writer.write(
                        engine.net, [request], limit=extent.LIMIT
                    )
                system = dict(engine.about)
            # The checkpoint replaces existing RMS vectors for this turn.
            # It occupies additional storage but has no extra inference layer.
            system.update(
                replaced_coefficients=gain.COUNT,
                correction=self.name,
                correction_sha256=self.digest,
                admission_sha256=self.receipt,
            )
            display, boxes = reading_edition.printed(answer.displayed)
            raw = Carrier.make(lexicon(), answer.raw.strip_labels())
            images = {
                "answer.png": display,
                "answer.eqg": answer.displayed.payload,
                "decisions.eqg": raw.payload,
                "sheet.png": png(sheet),
                "view.png": png(shown),
            }
            info.update(
                operation="passage",
                writer=self.name,
                system=system,
                boxes=boxes,
                instruction=extent.WHOLE,
                positions=request.planes[0].length,
                limit=extent.LIMIT,
                **answer.record(),
            )
            return language._reply(info, images, parts)
