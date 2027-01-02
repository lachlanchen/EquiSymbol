"""Carry the physical place of each reading through the two-layer glyph stream."""

from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from PIL import Image
from equisymbol.answer_runs import desk as standard
from equisymbol.column_reading import scan, partition
from equisymbol.full_script import desk as extra
from equisymbol.paired_stream import PairedStrip

from .release import DEFAULT, EXPAND, ADDRESS_TABLE


def picture(source):
    """Preserve the existing direct entry points for text, IDs, EQG and EQR."""
    if isinstance(source, Path) and source.suffix.lower() not in (
        ".txt",
        ".json",
        ".eqg",
        ".eqr",
    ):
        if source.stat().st_size > 16 << 20:
            raise ValueError("Choose a file up to 16 MiB")
        with Image.open(source) as raw:
            return picture(raw)
    if not isinstance(source, Image.Image):
        return None
    w, h = source.size
    if w * h > 16000000 or min(w, h) < 2 or max(w, h) > 16384:
        raise ValueError("Use up to 16 megapixels")
    return partition.camera_image(source)


def describe(image, observed, parts):
    if len(observed.cuts) != len(PairedStrip.loads(observed.reading.eqr)):
        raise ValueError("The page locations could not be checked")
    scan.verify(image, observed.reading, observed.cuts)
    path = []
    if observed.layout["ordered"]:
        path = observed.layout["regions"]
        if len(path) != len(parts):
            raise ValueError("Incomplete reading order")
        last = 0
        for i, (region, pair) in enumerate(zip(path, parts, strict=True)):
            if i:
                if last >= len(observed.cuts) or observed.cuts[last] is not None:
                    raise ValueError("Missing column separator")
                last += 1
            if (
                pair["role"] != region["role"]
                or last != pair["begin"]
                or pair["end"] <= last
            ):
                raise ValueError("Inconsistent source range")
            x, y, u, v = region["box"]
            for rect in observed.cuts[last : pair["end"]]:
                if rect is None or not (
                    x <= rect[0] < rect[2] <= u and y <= rect[1] < rect[3] <= v
                ):
                    raise ValueError("A glyph is outside its own region")
            last = pair["end"]
        if last != len(observed.cuts):
            raise ValueError("The page contains extra cells")
    elif any(v is None for v in observed.cuts):
        raise ValueError("A picture cell is missing")
    return dict(
        rgba=sha256(image.tobytes()).hexdigest(),
        size=list(image.size),
        regions=path,
        cuts=observed.cuts,
        parts=parts,
        source=sha256(observed.reading.eqr).hexdigest(),
    )


def locate(eye, image, layout):
    """Never suggest an original coordinate on a rectified or unverified image."""
    try:
        arranged = scan.scan(eye, image, arrange=layout == "columns")
        location = describe(image, arranged, arranged.layout.get("parts", []))
    except (ValueError, KeyError):
        # The original camera may rectify a rotated photograph. The writer
        # keeps the resulting strip, without making a spatial claim for it.
        return None, None
    return arranged.reading, location


class Desk(extra.Desk):
    def __init__(self, engine):
        super().__init__(engine)
        if self.alphabet and self.alphabet["tiles"] != ADDRESS_TABLE:
            raise ValueError("The writing shapes changed")
        self._option = DEFAULT

    def ask(self, page, question):
        if self._option == "expanded":
            return super().ask(page, question)
        answer = standard.Desk.ask(self, page, question)
        answer.report["extended"] = False
        return answer

    def submit(
        self,
        page,
        operation,
        question=None,
        *,
        reader=None,
        layout="rows",
        alphabet=None,
        **kwargs,
    ):
        option = DEFAULT if alphabet is None else alphabet
        if layout not in ("rows", "columns") or option not in (
            ("standard", "expanded") if EXPAND else ("standard",)
        ):
            raise ValueError("Unsupported layout or alphabet")
        if alphabet is not None and (reader == "small" or operation != "answer"):
            raise ValueError("Choose a writing alphabet only for a page quotation")
        with self.lock:
            tick = perf_counter()
            original = picture(page)
            observed = None
            location = None
            if original is not None:
                observed, location = locate(self.reader, original, layout)
            stage = perf_counter()
            self._option = option
            try:
                result = super().submit(
                    observed.eqr if observed else page,
                    operation,
                    question,
                    reader=reader,
                    **kwargs,
                )
            finally:
                self._option = DEFAULT
            trace = result.report
            if observed:
                if (
                    observed.eqr != result.source.eqr
                    or trace["input_sha256"] != location["source"]
                ):
                    raise ValueError("The source packet changed on reopening")
                if operation == "read":
                    result = replace(result, source=observed, reply=observed)
                else:
                    result = replace(result, source=observed)
            if trace.get("method") == "page":
                trace["requested_alphabet"] = option
            trace.update(
                picture=location,
                layout=layout,
                layout_seconds=stage - tick,
                picture_unlocated=original is not None and location is None,
                seconds=perf_counter() - tick,
            )
            return result


@contextmanager
def session(use_writer=True):
    from equisymbol.phrase_ink.cli import session as original

    with original(use_writer) as engine:
        yield Desk(engine)
