"""An opt-in reading of a local volume with anonymous glyph notes.

One writer copies pages and questions separately. A frozen visual model locates
a page. The answering pass sees only the actual page and the original question.
The two private copies are a receipt for search, never inserted into the reply.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from PIL import Image

from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from . import open_volume as book
from .visible_reply import Carrier
from .visual_dialogue import (
    compact_runs,
    glyph_concordance as g,
    ink,
    ink_writer,
    page_centering as center,
    page_search as patches,
    prompt,
    surface,
)

BANK = "4e988fa3b8f517367794d42a0c93aee2e9325f081a7560871397b623ad6e6f31"
CHUNK = 16


@dataclass(frozen=True, slots=True)
class Note:
    packet: bytes | Path
    digest: str
    marks: int
    stop: str
    actions: int

    @classmethod
    def make(cls, reply):
        data = reply.displayed.payload
        return cls(
            data,
            sha256(data).hexdigest(),
            len(reply.displayed.ink),
            reply.stop,
            len(reply.decisions),
        )

    def read(self):
        data = (
            self.packet
            if isinstance(self.packet, bytes)
            else book.exchange.raw(self.packet, 24 << 20)
        )
        if self.digest != sha256(data).hexdigest():
            raise ValueError("A note packet changed")
        result = Carrier.receive(lexicon(), data)
        if result.corrections or self.marks != len(result.ink):
            raise ValueError("Invalid glyph note")
        return result

    def spec(self):
        return dict(
            digest=self.digest, marks=self.marks, stop=self.stop, actions=self.actions
        )


def save(directory, binding, notes):
    """Commit an immutable batch. Interrupted batches can be recomputed."""
    if directory.exists():
        raise FileExistsError(directory)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        root = Path(tmp) / "batch"
        root.mkdir(mode=0o700)
        head = dict(binding=binding, entries=[n.spec() for n in notes])
        head["sha"] = book.digest(head)
        for i, note in enumerate(notes):
            target = root / f"{i}.eqg"
            with target.open("xb") as f:
                f.write(note.packet)
            target.chmod(0o600)
        (root / "data.json").write_text(json.dumps(head, sort_keys=True))
        root.rename(directory)


def recover(directory, binding, count):
    head = json.loads(book.exchange.raw(directory / "data.json", 2 << 20))
    if head.pop("sha", None) != book.digest(head) or head["binding"] != binding:
        raise ValueError("The notes came from another document or reader")
    if len(head["entries"]) != count:
        raise ValueError("Incomplete page notes")
    return [
        Note(directory / f"{i}.eqg", **row) for i, row in enumerate(head["entries"])
    ]


def batches(rows):
    """Stable page order within equal lengths. Limit total prompt positions."""
    group = []
    for index, plane in sorted(rows, key=lambda r: r[1].length):
        if group and (
            len(group) == 8 or (len(group) + 1) * (plane.length + 128) > 4096
        ):
            yield group
            group = []
        group.append((index, plane))
    if group:
        yield group


def copies(base, pairs, limit):
    results = {}
    for group in batches(pairs):
        prompts = [g.query(base.proc.tokenizer, plane) for _, plane in group]
        if max(len(x.ids) for x in prompts) * len(group) > 4096:
            raise ValueError("Writing budget exceeded")
        replies = ink_writer.write(base.net, prompts, limit=limit)
        for (index, _), response in zip(group, replies, strict=True):
            results[index] = Note.make(response)
    return results


def run_png(stream, spans):
    # Every proof strip consists of original cells, without inferred labels.
    lengths = [sum(c.width for c in stream.cells[a:b]) for a, b, *_ in spans]
    heights = [max(c.height for c in stream.cells[a:b]) for a, b, *_ in spans]
    if not spans or max(lengths) > 4096 or sum(heights) > 4096:
        return None
    out = Image.new(
        "RGBA", (max(lengths), sum(heights) + 4 * (len(heights) - 1)), (0, 0, 0, 0)
    )
    y = 0
    for (a, b, *_), h in zip(spans, heights, strict=True):
        x = 0
        for cell in stream.cells[a:b]:
            out.paste(cell.original(), (x, y))
            x += cell.width
        y += h + 4
    return base64.b64encode(png(out)).decode()


def evidence(choice, qnote, page_note):
    q = qnote.read()
    page = page_note.read()
    a, b = g.shapes(q.ink), g.shapes(page.ink)
    last = 0
    for i, j, start, _, _ in choice.spans:
        if not last <= i < j <= len(a) or a[i:j] != b[start : start + j - i]:
            raise ArithmeticError("Invalid match locations")
        last = j
    return dict(
        question=qnote.spec(),
        page=page_note.spec(),
        question_packet=base64.b64encode(q.payload).decode(),
        page_packet=base64.b64encode(page.payload).decode(),
        spans=choice.spans,
        margin=choice.margin,
        stable=choice.stable,
        matches_png=run_png(q.ink, choice.spans),
    )


class Reader(book.VolumeReader):
    """Search an existing book with calibrated pictures or additional copies."""

    @torch.inference_mode()
    def __init__(self, reader, leaves, *, index=None, with_notes=True, progress=None):
        super().__init__(reader, leaves, index=index)
        bank = (center.MODEL / "centres.safetensors").read_bytes()
        if sha256(bank).hexdigest() != BANK:
            raise ValueError("Missing calibrated search state")
        self.center = center.Center.restore(bank, self.net.W.device)
        self.codes = [a.codes for a in self.pages]
        self.offsets = self.center.index(self.codes)
        self.notes = []
        self.reused_notes = 0
        self.table = None
        self.times = {}
        if not with_notes:
            return
        t0 = perf_counter()
        dest = None if index is None else Path(index) / "copies"
        if dest is not None:
            dest.mkdir(mode=0o700, exist_ok=True)
        with reader._gate.turn():
            base = reader._gate.base
            for start in range(0, len(leaves), CHUNK):
                ids = list(range(start, min(start + CHUNK, len(leaves))))
                root = None if dest is None else dest / f"{start:06d}"
                binding = dict(
                    volume=self.binding,
                    start=start,
                    images=[self.pages[i].rgb for i in ids],
                    source=[
                        book.hashfile(Path(f))
                        for f in (
                            __file__,
                            g.__file__,
                            ink_writer.__file__,
                            prompt.__file__,
                            surface.__file__,
                        )
                    ],
                    limit=g.PAGE_LIMIT,
                    group=CHUNK,
                    dtype=str(base.net.dtype),
                )
                if root is not None and root.is_dir():
                    batch = recover(root, binding, len(ids))
                    self.reused_notes += len(batch)
                else:
                    queries = [
                        (
                            i,
                            prompt.Plane.prepare(
                                base.proc, self.original(i), patches.BOOK
                            ),
                        )
                        for i in ids
                    ]
                    byid = copies(base, queries, g.PAGE_LIMIT)
                    batch = [byid[i] for i in ids]
                    if root is not None:
                        save(root, binding, batch)
                        batch = recover(root, binding, len(ids))
                self.notes.extend(batch)
                if progress is not None:
                    progress(len(self.notes), len(leaves))
        self.times["page_notes"] = perf_counter() - t0
        start = perf_counter()
        self.table = compact_runs.Compact.from_pages(
            row.read().ink for row in self.notes
        )
        self.times["glyph_index"] = perf_counter() - start

    @property
    def cost(self):
        return dict(
            calibration_bytes=(center.MODEL / "centres.safetensors").stat().st_size,
            background_bytes=8 * sum(len(o) for o in self.offsets),
            note_bytes=sum(
                len(x.packet)
                if isinstance(x.packet, bytes)
                else x.packet.stat().st_size
                for x in self.notes
            ),
            representation_bytes=0
            if not self.table
            else self.table.posts.encoded_bytes,
            notes=len(self.notes),
            restored=self.reused_notes,
            page_actions=sum(n.actions for n in self.notes),
            page_marks=sum(n.marks for n in self.notes),
            timed_s=self.times,
        )

    def original(self, i):
        page = self.pages[i]
        photo = self.leaves.read(i)
        if ink.visual_hash(photo) != page.rgb or photo.size != page.size:
            raise ValueError("The original page has changed")
        return photo

    @torch.inference_mode()
    def select(self, question):
        started = perf_counter()
        with self.app._gate.turn():
            base = self.app._gate.base
            photo = base.compose(question).picture().convert("RGB")
            h, grid = book._hidden(base, photo, patches.REQUEST)
            q = self.net(h)
            corrected = self.center.select(q, self.codes, self.offsets)
            pick = corrected.adjusted.winner
            path = corrected.adjusted.path
            scores = corrected.adjusted.scores
            scale = corrected.denominator
            order = corrected.adjusted.order
            audit = {}
            if self.table is not None:
                plane = prompt.Plane.prepare(base.proc, photo, patches.REQUEST)
                query = copies(base, [(0, plane)], g.QUESTION_LIMIT)[0]
                choice = self.table.search(query.read().ink, scores)
                pick = choice.winner
                if pick != corrected.adjusted.winner:
                    detail = patches.solve(q, [self.codes[pick]])
                    if detail.scores[0] != corrected.raw.scores[pick]:
                        raise ArithmeticError("Patch score changed")
                    path = detail.path
                scale = g.SCALE
                order = sorted(
                    range(len(scores)), key=lambda k: (-choice.scores[k], -scores[k], k)
                )
                assert order[0] == pick
                scores = choice.scores
                audit["notes"] = evidence(choice, query, self.notes[pick])
        page = self.pages[pick]
        photo_page = self.original(pick)
        meta = dict(
            method="copies" if self.notes else "centered",
            selected=pick + 1,
            source=self.leaves.label(pick),
            tie=scores.count(max(scores)) > 1,
            address=self.binding,
            documents=len(self.pages),
            cached=self.reused,
            bytes=sum(row.codes.nbytes for row in self.pages),
            supplemental=self.cost,
            parameters=self.net.W.numel(),
            question=dict(
                rgb=ink.visual_hash(photo), size=list(photo.size), grid=list(grid)
            ),
            entry=page.meta,
            scores=list(scores),
            scale=scale,
            order=[k + 1 for k in order],
            patches=corrected.raw.winner + 1,
            calibrated=corrected.adjusted.winner + 1,
            calibration=BANK,
            calibrated_style=corrected.style,
            quarters=corrected.quarter,
            matches=[
                dict(
                    question=book.pixels(j, grid, photo.size),
                    page=book.pixels(v, page.grid, page.size),
                )
                for j, v in enumerate(path)
            ],
            search_s=perf_counter() - started,
            **audit,
        )
        return meta, {"source.png": png(photo_page), "search.png": png(photo)}
