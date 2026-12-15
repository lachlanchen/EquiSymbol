"""Open a page from typed, token, glyph or photographic input. Keep both directions in ink."""

from __future__ import annotations
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import consult
from .library import Dictionary, library, POINTER


def attach(parent, file, pin, *, inspect=None):
    """Bind the pinned module to the current writer. No copy of its shared weights."""
    from radial.ilm.refinement import Refinement, checked
    from radial.ilm.pointer_update import bind
    from radial.ilm.second_ink import SecondInk

    if isinstance(parent, SecondInk):
        raise ValueError("Attach once to the original feedback writer")
    record = checked(file, pin)
    if record.keys() == {"left", "right", "gate", "offset"}:
        head = Refinement(**record).to(parent.writer.device)
    elif "residual_left" in record:
        from radial.ilm.residual import bind as correction

        head = correction(parent.writer.model, file, pin)
    else:
        head = bind(parent.writer.model, file, pin)
    return SecondInk(parent, head, pin, inspect=inspect)


@dataclass(frozen=True)
class Consultation:
    """The selected page and the exact observation at both ends of the same address."""

    visit: object
    exposure: object = None

    def __post_init__(self):
        if self.exposure is not None and self.visit.reference.question != self.exposure.working.visual:
            raise ValueError("The selected page did not come from this working question")

    @property
    def observed(self):
        if self.exposure is None:
            return self.visit.reference.title
        return self.exposure.restore(self.visit.reference).visual

    def bundle(self, model, reply=None, *, pictures_only=False):
        from radial.stream_ink_sheet import sheet, unpack

        out, files = consult.record(
            self.visit, reply, gap=model.stream("\n\n").visual, pictures_only=pictures_only
        )
        if self.exposure is not None:
            e = self.exposure
            q = e.restore(self.visit.reference)
            for name, image in (("observed", e.original.visual), ("crop", q.visual)):
                html = sheet(image)
                if unpack(html) != image:
                    raise ValueError("Source did not round trip")
                files[name + ".html"] = html
            out["camera"] = dict(
                source=e.original.fingerprint,
                working=e.working.fingerprint,
                original=q.visual.fingerprint,
                positions=q.origin,
                rows=e.original.doc.index,
                matches=[
                    dict(accepted=e.gate.accepts(h), **asdict(h)) if h is not None else None
                    for h in e.alignment.hits
                ],
            )
        out.update(
            status="absent" if self.visit.entry is None else "located" if reply is None else "generated",
            pointer=POINTER,
            files={file: sha256(buf).hexdigest() for file, buf in files.items()},
        )
        return out, files


class Edition:
    """Use any read-only collection, an optional feedback writer and an optional optical reference.

    Leaving folder unset supports selection and inspection without loading the large writer.
    The visual layer is explicit. An image may instead be read as raw measured crops.
    """

    def __init__(self, pages, *, folder=None, device="cpu", emission=None, layer=None, optics=None):
        self.reader = library(pages, folder=folder, device=device, layer=layer)
        self.model = self.reader.model
        self.device = device
        self._optics = optics
        self.writable = folder is not None
        if emission is not None:
            if not self.writable or not isinstance(emission, tuple) or len(emission) != 2:
                raise ValueError("Choose a visual writer and an emission (path, sha256) pair")
            self.model.pen = attach(self.model.pen, *emission)

    @cached_property
    def optics(self):
        from .optics import OpticalInput

        return (
            self._optics
            if self._optics is not None
            else OpticalInput(layer=self.model.input, device=self.device)
        )

    def open(self, *parts, match=False):
        """Each call performs exactly one lookup, after the learned subject decision."""
        if not isinstance(match, bool):
            raise TypeError("Use a boolean match flag")
        observed = self.model.stream(*parts)
        if match:
            exposure = self.optics.read(observed)
            return Consultation(exposure.visit(self.reader), exposure)
        return Consultation(self.reader.visit(observed))

    def write(self, result, **options):
        """Keep absence explicit. Use model.write for free generation without a collection."""
        if not self.writable:
            raise ValueError("Attach a writer to generate a visual response")
        return result.visit.write(self.model, **options)


def run(o):
    import torch
    from radial.ilm.records import Media

    torch.set_num_threads(1)
    dest = o.output
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Use a new output directory")
    if not o.locate_only and not o.writer:
        raise ValueError("Supply --writer or --locate-only")
    if not 1 <= o.maximum <= 128:
        raise ValueError("Choose one to 128 actions")
    if (o.emission is None) != (o.emission_sha256 is None) or (o.emission is not None and o.locate_only):
        raise ValueError("Supply both emission weights and SHA-256 to a writable model")
    if o.match and o.image is None:
        raise ValueError("Apply matching to a question image")
    collection = Dictionary(o.dictionary) if o.dictionary is not None else nullcontext(o.collection)
    with collection as pages:
        desk = Edition(
            pages,
            folder=None if o.locate_only else o.writer,
            device=o.device,
            emission=(o.emission, o.emission_sha256) if o.emission is not None else None,
        )
        layer = desk.model.input
        page = Media(layer).file("image", o.image) if o.match else consult._question(o, layer)
        result = desk.open(page, match=o.match)
    answer = (
        None
        if o.locate_only or result.visit.entry is None
        else desk.write(result, maximum=o.maximum, project=not o.pictures_only)
    )
    out, files = result.bundle(desk.model, answer, pictures_only=o.pictures_only)
    out.update(
        index="dictionary" if o.dictionary is not None else "collection",
        maximum=o.maximum if answer is not None else None,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        for key, value in files.items():
            (Path(tmp) / key).write_bytes(value)
        (Path(tmp) / "result.json").write_text(consult._dump(out), encoding="utf8")
        Path(tmp).rename(dest)
    return out


def main():
    p = consult.parser()
    p.description = __doc__
    p.add_argument(
        "--match", action="store_true", help="Replace untied visual matches on a separate working image"
    )
    try:
        o = p.parse_args()
        r = run(o)
    except (ValueError, OSError, LookupError, IndexError) as err:
        p.error(str(err))
    a = r["answer"]
    print(
        consult._dump(
            dict(
                status=r["status"],
                output=str(o.output),
                title=r["subject"]["title"],
                answer=a["visual"] if a else None,
                stop=a["stop"] if a else None,
                reading=a.get("reading", {}).get("cautious") if a else None,
            )
        ),
        end="",
    )


if __name__ == "__main__":
    main()
