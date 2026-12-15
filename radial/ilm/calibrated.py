"""Read heading and date pictures with the trained Latin key palette.

One input page, one pictured or typed question. Optionally supply other frames
from the same isolated font for joint alignment. No text recognition on the page.
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import numpy as np

from . import address, ink
from .palette import Palette
from .matching import Map, collection
from .records import Media
from ..glyph_input import Part
from ..stream_folio import Folio
from ..stream_ink_sheet import unpack

ROOT = Path(__file__).resolve().parents[2] / "models" / "glyph-stream" / "address"
BRIDGE = "99e7f31ee49fe5dd2e12e9f9caedf75b9cd027cf954f778fd6978c7c726f46e6"
READERS = {
    "fixed": "7ef7277f3fe66749dc80214d0620c670c2fc753915640d59b719c18b77d32e3c",
    "predict": "0c29ff9480d28645dc0018c864e95b811a8664997f1950d2246d0ced994bff57",
}


@dataclass(frozen=True)
class Reading:
    replies: tuple[address.Responses, ...]
    matching: Map | None
    # All measurements here are of the questions, never of any optional support.
    measured: str
    projected: str


class Field(address.Field):
    """Measure the page once. Raw source pixels are retained in self.tape."""

    def many(self, questions):
        return list(self.read(questions).replies)

    def read(self, questions, *, together=False, support=()):
        """Process one collection in arbitrary question order. Support adds no page queries."""
        shown = []
        for item in questions:
            if len(shown) == 1024:
                raise ValueError("At most 1024 questions per call")
            shown.append(self.reader.question(item))
        n = len(shown)
        if not n:
            raise ValueError("Supply at least one key")
        x = np.zeros((n, ink.MAX_KEY, ink.SIZE), np.uint8)
        length = np.array([len(p) for p in shown], np.int32)
        for i, p in enumerate(shown):
            x[i, : len(p)] = ink.key(p.cells)
        before = sha256(x.tobytes()).hexdigest()
        exemplars = []
        for sample in support:
            if not together:
                raise ValueError("Support requires an explicit common-typeface collection")
            tape = self.reader.keys.stream(sample) if not isinstance(sample, address.Tape) else sample
            if not 1 <= len(tape) <= 256 or len(exemplars) >= 16:
                raise ValueError("Supply up to sixteen support reels of 1–256 marks")
            exemplars.append(ink.shapes(tape.cells))
        palette = self.reader.palette
        mode = self.reader.mode
        witness = None
        if together:
            if mode == "raw":
                raise ValueError("Use alignment for a collection")
            samples = np.concatenate([x.reshape(-1, ink.SIZE), *exemplars])
            coded, witness = collection(palette, samples, mode)
            aligned = coded[: n * ink.MAX_KEY].reshape(x.shape)
        elif mode == "raw":
            aligned = x
        else:
            aligned = palette.transform(x, mode)
        replies = []
        for start in range(0, n, 4):
            part = slice(start, start + 4)
            indices, p, e = address.scores(
                self.reader.model, self.x, self.line, aligned[part], length[part]
            )
            for q, ii, pp, ee in zip(shown[part], indices, p, e, strict=True):
                choices = [
                    address.output(self.tape, int(j), b, c) for j, b, c in zip(ii, pp, ee, strict=True)
                ]
                replies.append(address.Responses(self.tape.fingerprint, q.visual.fingerprint, *choices))
        return Reading(tuple(replies), witness, before, sha256(aligned.tobytes()).hexdigest())


class Reader(address.Reader):
    """Use independent alignment unless a collection is explicitly requested."""

    def __init__(self, model, *, palette=None, mode="align", **kwargs):
        if mode not in ("align", "nearest", "raw") or (
            mode != "raw" and not isinstance(palette, Palette)
        ):
            raise ValueError("Use a verified Palette for align or nearest, or choose raw")
        super().__init__(model, **kwargs)
        self.palette = palette
        self.mode = mode

    @classmethod
    def bundled(cls, name="fixed", *, mode="align", root=ROOT, device="cpu", **kwargs):
        if name not in READERS:
            raise ValueError("Select fixed or predict")
        root = Path(root)
        palette = None if mode == "raw" else Palette.load(root / "bridge" / "latin.eqp", BRIDGE)
        return cls.load(
            root / (name + ".safetensors"),
            READERS[name],
            palette=palette,
            mode=mode,
            device=device,
            **kwargs,
        )

    def page(self, *parts):
        return Field(self, self.layer.stream(*parts))


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("question", "source"):
        for suffix in (
            "",
            "-tokens",
            "-bytes",
            "-qwen",
            "-image",
            "-glyph",
            "-frame",
            "-file",
            "-stream",
        ):
            p.add_argument(
                "--" + name + suffix, action=Part, dest=name, metavar="PATH" if suffix else "TEXT"
            )
    p.add_argument("--reader", choices=list(READERS), default="fixed")
    p.add_argument("--mode", choices=["align", "nearest", "raw"], default="align")
    p.add_argument(
        "--together", action="store_true", help="Require a single, uniformly printed typeface"
    )
    p.add_argument(
        "--support-frame",
        action="append",
        type=Path,
        default=[],
        help="Additional unlabelled frame of the same typeface",
    )
    p.add_argument("--output", type=Path, required=True)
    return p


def execute(opts):
    start = perf_counter()
    address.torch.set_num_threads(1)
    dest = opts.output
    if dest.exists() or dest.is_symlink():
        raise ValueError("Use a new output directory")
    reader = Reader.bundled(opts.reader, mode=opts.mode)
    ready = perf_counter()
    media = Media(reader.keys)
    q = media.command(opts.question)
    field = reader.page(Media(reader.layer).command(opts.source))
    support = [media.file("frame", path) for path in opts.support_frame]
    measured = perf_counter()
    group = field.read([q], together=opts.together, support=support)
    stop = perf_counter()
    m = group.matching
    result = group.replies[0]
    files = {}
    record = dict(
        weights=READERS[opts.reader],
        palette=BRIDGE if reader.palette is not None else None,
        mode=opts.mode,
        collection=None
        if m is None
        else dict(distinct=len(m.samples), support=len(support), unique=m.unique, gap=m.optimum.gap),
        request=result.request,
        source=result.source,
        measured=group.measured,
        projected=group.projected,
        field_length=len(field.tape),
        key_length=len(q),
        present=result.present,
        seconds=dict(load=ready - start, measure=measured - ready, select=stop - measured),
    )
    for role in ("first", "second"):
        choice = getattr(result, role)
        if not choice.verify(field.tape):
            raise ArithmeticError("Invalid answer origin")
        info = record[role] = dict(
            position=choice.position,
            probability=choice.probability,
            absence_probability=choice.absent_probability,
            abstained=choice.position is None,
        )
        answer = choice.answer
        if answer is None:
            continue
        png, html = answer.png(), answer.sheet()
        if Folio.read(png) != answer.visual or unpack(html) != answer.visual:
            raise ArithmeticError("Lost output pixels")
        files[role + ".png"] = png
        files[role + ".html"] = html
        files[role + ".bin"] = answer.copy.packet
        info.update(
            origin=answer.origin,
            visual=answer.visual.fingerprint,
            projection=answer.projection.text,
            missing=answer.projection.holes,
        )
    record["files"] = {k: sha256(v).hexdigest() for k, v in files.items()}
    payload = json.dumps(record, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        for k, v in files.items():
            (root / k).write_bytes(v)
        (root / "reply.json").write_text(payload, encoding="utf8")
        root.rename(dest)
    return record


def main():
    p = parser()
    args = p.parse_args()
    try:
        doc = execute(args)
    except (OSError, ValueError, RuntimeError) as e:
        p.error(str(e))
    print(json.dumps(doc, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
