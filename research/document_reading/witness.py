"""Lossless private answer evidence. Require both returned picture streams and the wire codes."""

from __future__ import annotations
import struct
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from equisymbol import scan_plane as p
from radial.stream_folio import Glyph, Folio
from . import enroll as e


def pack(folio):
    return b"".join(struct.pack(">II", g.width, g.height) + g.rgba for g in folio.cells)


def restore(b):
    cells = []
    start = 0
    while start < len(b):
        w, h = struct.unpack_from(">II", b, start)
        end = start + 8 + 4 * w * h
        cells.append(Glyph(w, h, b[start + 8 : end]))
        start = end
    if not cells or start != len(b):
        raise ValueError("Broken glyph plane")
    return Folio(tuple(cells))


def codes(x):
    raw = x.detach().cpu().numpy()
    if raw.ndim != 2 or raw.shape[1] != 128 or not (np.abs(raw) == 1).all():
        raise ValueError("Not a code")
    return np.packbits(raw > 0, axis=1, bitorder="big").tobytes().hex()


class Store:
    def __init__(self, path, write=False):
        self.writing = write
        self.z = ZipFile(path, "x" if write else "r", compression=ZIP_DEFLATED, compresslevel=2)
        self.seen = set()

    def __enter__(self):
        return self

    def __exit__(self, error, *exc):
        try:
            if not error and (
                len(self.seen) != len(self.z.namelist()) or self.seen != set(self.z.namelist())
            ):
                raise ValueError("Unreferenced emissions")
        finally:
            self.z.close()

    def glyphs(self, view):
        raw = pack(view)
        key = e.token(raw)
        if self.writing:
            if key not in self.seen:
                self.z.writestr(key, raw)
        else:
            try:
                unzipped = self.z.read(key)
            except KeyError as exc:
                raise ValueError("Missing image location") from exc
            if unzipped != raw or restore(raw).fingerprint != view.fingerprint:
                raise ValueError("Altered answer pixels")
        self.seen.add(key)
        return key

    def record(self, reply):
        r = {k: v for k, v in reply.items() if k not in ("codes", "visual", "original")}
        if r["status"] != "ok":
            if r["stop"] != "missing" or r["text"]:
                raise ValueError("Undocumented missing reply")
            return r
        if not (
            r["stop"] == "interval"
            and r["end"] - r["start"] == len(reply["visual"]) == len(reply["original"]) == len(r["text"])
            and not r["changed"]
            and r["locations"] is not None
        ):
            raise ValueError("Only unmodified visible intervals")
        r.update(
            original=self.glyphs(reply["original"]),
            visual=self.glyphs(reply["visual"]),
            codes=codes(reply["codes"]),
        )
        return r

    def replay(self, r, page, query_length):
        if self.writing:
            raise ValueError("Read mode required")
        if page.failure or query_length > 861:
            if r != dict(status=page.failure or "question_too_long", stop="missing", text=""):
                raise ValueError("Unexpected rejection")
            return
        if r["status"] != "ok" or r["end"] - r["start"] > 96:
            raise ValueError("Spurious omission")
        n = len(page)
        lengths = min(n, 96)
        plan = p.Windows(query_length, n)
        if not (
            r["windows"] == plan.count
            and 1 <= r["views"] <= plan.count
            and r["candidates"] == n * lengths - lengths * (lengths - 1) // 2
            and np.isfinite(r["score"])
            and 0 < r["probability"] <= 1
        ):
            raise ValueError("Illegal address record")
        output = page.slice(r["start"], r["end"])
        result = self.record({**r, **output})
        if result != r:
            raise ValueError("Interval, pictures and signs do not agree")
        decoded = (
            np.unpackbits(np.frombuffer(bytes.fromhex(r["codes"]), dtype="u1"))
            .reshape(-1, 128)
            .astype(np.int32)
            * 2
            - 1
        )
        library = p.directions().cpu().numpy().astype(np.int32)
        score = decoded @ library.T
        if (
            not (score.max(1) == 128).all()
            or "".join((p.NAMES + p.UNKNOWN)[i] for i in score.argmax(1)) != r["text"]
        ):
            raise ValueError("Terminal spelling is inconsistent")
        for j, box in enumerate(r["locations"]):
            if r["word"][j] < 0:
                if box != [0] * 4 or r["text"][j] != " ":
                    raise ValueError("Bad word boundary")
                continue
            x, y, a, b = box
            actual = 255 - page.ink[y:b, x:a]
            pixels = output["original"].cells[j].pixels()
            if not (pixels[:, :, :3] == actual[:, :, None]).all() or not (pixels[:, :, 3] == 255).all():
                raise ValueError("Quotation strayed from image")
