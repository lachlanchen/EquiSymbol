"""Horizontal print as a visual input layer. Keep the observation beside the proposed reading."""

from __future__ import annotations
import argparse
from dataclasses import asdict
from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from radial.ilm.paper import BookInput, photo
from radial.ilm.tokens import ROOT
from radial.stream_folio import Folio, TAG
from radial.stream_ink_sheet import AREA, CELLS, sheet, unpack
from .lines import LineReader, Reading

PREDICT = (
    ROOT / "models/glyph-stream/lines/center-predict.safetensors",
    "bb30b4bd7f6430140f80a38be85be67512ab6cb91c62b8812e13ba6f767f88ab",
)


def _framed(im):
    return im.width >= 4 and im.height >= 2 and im.crop((0, 0, 4, 2)).tobytes() == TAG.tobytes()


class VisualInput(BookInput):
    """Turn ordinary pages into glyphs without first requiring a transcription.

    Use observe to inspect or quote the original rectangles. Stream takes text,
    token pieces, anonymous pictures, images, prior readings, or a mixture.
    Explicit frames and streams always keep their existing cuts. Pure text and
    previously separated glyphs do not load the page model.
    """

    def __init__(
        self, *, device="cpu", weights=PREDICT, reader=None, index=None, match=True, press="trained"
    ):
        super().__init__(press)
        if not isinstance(match, bool):
            raise TypeError("match must be a boolean")
        if index is not None and (reader is not None or not match):
            raise ValueError("Select a separate index only for a new matched reader")
        self.index = index
        self.device, self.weights, self._eye, self.match = device, weights, reader, match

    @cached_property
    def eye(self):
        if self.index is not None:
            from .registry import Registry

            index = Registry(*self.index, device=self.device)
            return LineReader(
                *self.weights, device=self.device, index=index, reference=index.references[0]
            )
        return self._eye if self._eye is not None else LineReader(*self.weights, device=self.device)

    def observe(self, source) -> Reading:
        im = photo(source)
        if _framed(im):
            raise ValueError("Use stream() for a page with explicit cuts")
        return self.eye.read(im, match=self.match)

    def separate(self, raw):
        """Detect unframed pages only. Keep decisions attached until the caller chooses a view."""
        from .scene import Scene

        if isinstance(raw, (Scene, Reading)):
            return raw
        if isinstance(raw, Image.Image) or (
            isinstance(raw, bytes) and not raw.startswith((b"<", b"eqglyph\x01"))
        ):
            im = photo(raw)
            return Folio.read(im) if _framed(im) else self.eye.read(im, match=self.match)
        return raw

    def prepare(self, *parts):
        """Keep the source address of each cell for editing, lookup and citation."""
        from .scene import combine

        return combine(self, parts)

    def stream(self, *parts):
        from .scene import Scene

        if not 0 < len(parts) <= 256:
            raise ValueError("Use 1 to 256 parts")
        views = [self.separate(raw) for raw in parts]
        return super().stream(*(v.working if isinstance(v, (Scene, Reading)) else v for v in views))


def _pages(tape):
    """Bound both original and proposed page area before making an archival copy."""
    start = size = 0
    for j, g in enumerate(tape.cells):
        area = g.width * g.height
        if area > AREA:
            raise ValueError("Individual crop exceeds sheet area")
        if j - start >= CELLS or size + area > AREA:
            yield Folio(tape.cells[start:j])
            start, size = j, 0
        size += area
    yield Folio(tape.cells[start:])


def archive(reading: Reading, *, pictures_only=False):
    """Two independently readable streams, aligned by index. No transcript needed for replay."""
    if not isinstance(pictures_only, bool):
        raise TypeError("pictures_only must be a boolean")
    files = {}
    streams = {}
    for name, tape in (("observed", reading.original), ("working", reading.working)):
        index = dict(visual=tape.fingerprint, sheets=[], frames=[])
        for part in _pages(tape):
            data = sheet(part)
            if unpack(data).fingerprint != part.fingerprint:
                raise ValueError("Lossy visual sheet")
            index["sheets"].append(data)
            for png in part.pages():
                index["frames"].append(png)
        for kind, ext in (("sheets", "html"), ("frames", "png")):
            pages = index[kind]
            if kind == "frames":
                actual = tuple(g for pg in pages for g in Folio.read(pg).cells)
                if len(actual) != len(tape) or any(
                    a.digest != b.digest for a, b in zip(actual, tape.cells, strict=True)
                ):
                    raise ValueError("Lossy framed stream")
            names = []
            for i, data in enumerate(pages, 1):
                key = f"{name}-{i:03d}.{ext}" if len(pages) > 1 else f"{name}.{ext}"
                files[key] = data
                names.append(key)
            index[kind] = names
        streams[name] = index
    meta = dict(
        schema="ilm-horizontal-v1",
        count=len(reading.hits),
        streams=streams,
        regions=reading.original.doc.index,
        decisions=[dict(asdict(h), slot=h.slot) for h in reading.hits],
        files={k: sha256(v).hexdigest() for k, v in files.items()},
    )
    if not pictures_only:
        lens = reading.projection
        meta["projection"] = dict(cells=lens.cells, text=lens.text, holes=lens.holes)
    return meta, files


def save(folder, meta, files):
    """Publish a complete, verified bundle only at a new destination."""
    folder = Path(folder).absolute()
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    folder.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "reading"
        stage.mkdir()
        for k, data in files.items():
            if (
                Path(k).name != k
                or k in ("", "..", ".", "result.json")
                or sha256(data).hexdigest() != meta["files"][k]
            ):
                raise ValueError("Invalid file in reading")
            (stage / k).write_bytes(data)
        if set(files) != set(meta["files"]):
            raise ValueError("Incomplete reading")
        (stage / "result.json").write_text(
            json.dumps(meta, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        stage.rename(folder)


def main(argv=None):
    import torch

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image", type=Path)
    cli.add_argument(
        "--output", type=Path, required=True, help="New directory for aligned visual streams"
    )
    cli.add_argument("--direct", action="store_true", help="Skip the uncertain-crop matcher")
    cli.add_argument("--pictures-only", action="store_true", help="Omit the optional text projection")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--index", type=Path)
    cli.add_argument("--index-sha256")
    a = cli.parse_args(argv)
    if (a.index is None) != (a.index_sha256 is None) or (a.index and a.direct):
        cli.error("Provide --index and --index-sha256 together on a matched request")
    if (a.weights is None) != (a.sha256 is None):
        cli.error("Provide both --weights and --sha256")
    if a.output.exists() or a.output.is_symlink():
        cli.error("--output must be a new directory")
    if not a.image.is_file() or a.image.stat().st_size > 24 << 20:
        cli.error("Use one image up to 24 MiB")
    torch.set_num_threads(1)
    visual = VisualInput(
        device=a.device,
        weights=PREDICT if a.weights is None else (a.weights, a.sha256),
        match=not a.direct,
        index=None if a.index is None else (a.index, a.index_sha256),
    )
    with a.image.open("rb") as fd:
        data = fd.read((24 << 20) + 1)
    try:
        result = visual.observe(data)
        meta, files = archive(result, pictures_only=a.pictures_only)
        meta.update(source=sha256(data).hexdigest(), weights=visual.eye.pin, match=visual.match)
        if a.index is not None:
            meta["index"] = visual.eye.index.pin
        save(a.output, meta, files)
    except (OSError, ValueError) as e:
        cli.error(str(e))
    print(a.output / "result.json")


if __name__ == "__main__":
    main()
