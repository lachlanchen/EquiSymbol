"""Select one answer directly on an ordered page of glyphs.

The reader always chooses an interval. It does not test whether an answer
exists. Repeat --source or --question parts to assemble mixed visual inputs.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from . import stream_visual_quotation as page
from .glyph_input import GlyphInput, Part, assemble, digest
from .stream_edges import Edges
from .stream_folio import Folio
from .stream_selection_base import asset, ROOT

STUDY = "4dc2cac27db2f3bb30555f6d4086cbecae1633f6be17dc83880353c766522cc9"


@dataclass(frozen=True)
class Selection:
    pictures: Folio
    coordinate: bytes
    start: int
    probability: float
    alternative: float | None

    def __post_init__(self):
        interval, errors = Edges.receive(self.coordinate)
        if (
            any(errors)
            or interval.pack() != self.coordinate
            or not self.pictures
            or len(self.pictures) > page.INTERVAL
            or self.pictures != self.pictures.strip_labels()
            or interval.left != self.start
            or interval.length != len(self.pictures)
            or not 0 <= self.probability <= 1
            or (self.alternative is not None and not 0 <= self.alternative <= self.probability)
        ):
            raise ValueError("Malformed returned interval")

    @property
    def stop(self):
        return self.start + len(self.pictures)

    def addresses(self, source):
        """Locate every selected cell even if the answer crosses an input boundary."""
        table = []
        for part, s in enumerate(source.index):
            for i in range(max(self.start, s["start"]), min(self.stop, s["stop"])):
                n = i - s["start"]
                row = dict(position=i, part=part, cell=n)
                if s["kind"] == "image":
                    row.update(box=s["boxes"][n], optical=s["origins"][n])
                if s["kind"] == "text":
                    row.update(scalars=s["offsets"][n : n + 2])
                table.append(row)
        if (
            len(table) != len(self.pictures)
            or source.visual.take(row["position"] for row in table) != self.pictures
        ):
            raise ValueError("Selected pictures differ from the supplied page")
        return table


class VisualQuote:
    def __init__(self, reader, fit, verification, usage):
        if reader.joint is not None or reader.arm != "pages":
            raise ValueError("Use the transferred model with no spelling layer")
        self.reader = reader
        self.fit = fit
        self.verification = verification
        self.usage = usage

    @classmethod
    def load(cls, verification, *, root=ROOT, device="cpu", weights=None, diagnostic=False):
        root = Path(root).resolve()

        def record(name, key):
            return json.loads(asset(root, page.CARD / name, key).read_bytes())

        result = record("result.json", verification)
        evidence = record("freeze.json", result["freeze"])["bindings"]
        pin = evidence["fits"]["pages"]
        fit = record("fit-pages.json", pin)
        if not (
            evidence["protocol"] == STUDY
            and evidence["camera"] == page.CAMERA_SHA
            and evidence["weights"]["pages"] == fit["weights"]
            and set(evidence["fits"]) == set(page.ARMS)
        ):
            raise ValueError("Unverified comparison")
        qualified = result["decision"]["practical_numerical"] is True
        if not diagnostic and not qualified:
            raise ValueError("The comparison did not qualify this reader for application use")
        reader = page.load(pin, root=root, device=device, file=weights)
        return cls(reader, pin, verification, "numerical" if qualified else "diagnostic")

    def select(self, question, source):
        if not (
            isinstance(question, Folio)
            and isinstance(source, Folio)
            and len(question)
            and len(source)
            and len(question) + len(source) <= page.CELLS
        ):
            raise ValueError("Use a question and a passage of at most 960 cells combined")
        q, p = question.strip_labels(), source.strip_labels()
        reply = self.reader.select(q, p, raw=True)
        result = Selection(reply.visual, reply.edges, reply.left, reply.probability, reply.runner_up)
        if p.take(range(result.start, result.stop)) != result.pictures:
            raise ArithmeticError("Returned image is absent at the selected address")
        return result


def command(opts):
    import cv2
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dest = opts.output
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a fresh output directory")
    layer = GlyphInput(release=opts.camera, device=opts.device)
    question = assemble(layer, opts.question)
    source = assemble(layer, opts.source)
    reader = VisualQuote.load(opts.release, device=opts.device, diagnostic=opts.diagnostic)
    answer = reader.select(question.visual, source.visual)
    body = layer.export(layer.inspect(answer.pictures), packet=opts.packet)
    files = {"answer" + k[len("input") :]: b for k, b in body.items()}
    files["answer.edge"] = answer.coordinate
    info = dict(
        schema=1,
        fit=reader.fit,
        verification=reader.verification,
        usage=reader.usage,
        mode="forced-extraction",
        question=question.visual.fingerprint,
        source=source.visual.fingerprint,
        visual=answer.pictures.fingerprint,
        probability=answer.probability,
        runner_up=answer.alternative,
        begin=answer.start,
        end=answer.stop,
        addresses=answer.addresses(source),
        question_parts=question.index,
        source_parts=source.index,
        files={k: digest(b) for k, b in files.items()},
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "answer"
        out.mkdir()
        for name, data in files.items():
            (out / name).write_bytes(data)
        (out / "selection.json").write_text(json.dumps(info, allow_nan=False, indent=2) + "\n")
        out.rename(dest)
    return {k: info[k] for k in ("mode", "begin", "end", "visual", "probability", "usage")}


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("question", "source"):
        for which in ("", "-image", "-glyph", "-frame", "-stream"):
            p.add_argument("--" + k + which, action=Part, dest=k, metavar=which[1:].upper() or "TEXT")
    p.add_argument("--packet", action="store_true", help="Also encode the image answer")
    p.add_argument("--release", required=True, help="SHA-256 of the numerical comparison")
    p.add_argument("--diagnostic", action="store_true", help="Allow a research-only model")
    p.add_argument("--camera", help="SHA-256 of the camera comparison, only for photos")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path, required=True)
    try:
        value = command(p.parse_args())
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(value, allow_nan=False))


if __name__ == "__main__":
    main()
