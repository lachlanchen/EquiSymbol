"""Local bilingual writing. The public boundary between tasks is a paired glyph file."""

from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

from safetensors.torch import load_file
import torch

from equisymbol.paired_stream import PairedStrip
from radial.stream_folio import Folio
from . import addresses as a
from . import pen
from .model import Writer
from .reading import Input

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / ".local/stream-v1/ink-translation"
INDEX = ROOT / "evidence/stream-v1/ink-translation/installed.json"
MAX_PARTS = 24


def require(path, digest):
    h = hashlib.sha256()
    with Path(path).open("rb") as saved:
        while x := saved.read(4 << 20):
            h.update(x)
    if h.hexdigest() != digest:
        raise ValueError(f"Incorrect model file: {path.name}")
    return path


@dataclass(frozen=True)
class Span:
    first: int
    end: int
    tokens: tuple[int, ...]


def sections(marks, reader, multiple=True):
    """Return offsets into Surface.english, with a single space per separator."""
    i = 0
    spans = []
    if not marks or not marks.strip():
        raise ValueError("No visible input marks")
    while i < len(marks):
        while i < len(marks) and marks[i] == 32:
            i += 1
        if i == len(marks):
            break
        if len(spans) == MAX_PARTS:
            raise ValueError("Use a shorter passage")
        last = min(len(marks), i + a.MAX_SOURCE)
        accepted = None

        # Always keep a complete sentence if the complete input fits.
        def offer():
            if last == len(marks):
                yield last
            if multiple:
                cuts = [
                    j for j in range(last, i, -1) if j < len(marks) and marks[j] == 32
                ]
                for j in cuts:
                    if marks[j - 1] in b"?!." and j - i >= 32:
                        yield j
                yield from cuts
                # A very long string with no visible separator.
                yield from range(last, i, -1)

        for j in dict.fromkeys(offer()):
            content = marks[i:j].rstrip(b" ")
            if not content:
                continue
            tokens, _ = reader.encode(content)
            if len(tokens) <= a.MAX_RUN:
                accepted = Span(i, i + len(content), tuple(tokens))
                break
        if accepted is None:
            raise ValueError(
                "Use up to 240 English marks or allow automatic passage breaks"
            )
        spans.append(accepted)
        i = accepted.end
    end = 0
    for q in spans:
        if (
            end > q.first
            or marks[end : q.first].strip(b" ")
            or reader.unpack(list(q.tokens))
            != b" ".join(marks[q.first : q.end].split())
        ):
            raise ValueError("Incomplete coverage of the English source")
        end = q.end
    if not spans or marks[end:].strip(b" "):
        raise ValueError("Incomplete coverage of the English source")
    return spans


@dataclass(frozen=True)
class Result:
    packet: bytes | None
    text: str
    trace: dict


class Engine:
    def __init__(self, description, writer, model_digest):
        self.reader = Input(description)
        self.ink = self.reader.ink
        self.writer = writer.eval()
        self.sha = model_digest
        self.parameters = sum(p.numel() for p in writer.parameters())

    @classmethod
    def load(cls, root=BUNDLE, index=INDEX):
        meta = json.loads(Path(index).read_bytes())
        root = Path(root)
        what = meta["arm"]
        if not meta["verified"] or what not in ("write", "predict"):
            raise ValueError("An evaluated writer is required")
        data = require(root / "visual-runs.json", meta["vocabulary"])
        selected = require(root / (what + ".safetensors"), meta["weights"])
        description = json.loads(data.read_bytes())
        with torch.device("meta"):
            model = Writer(len(description["source"]), len(description["target"]))
        model.load_state_dict(
            load_file(str(selected), device="cpu"), strict=True, assign=True
        )
        return cls(description, model.requires_grad_(False), meta["weights"])

    @torch.no_grad()
    def respond(self, packet, *, multiple=True, replace=None, progress=None):
        t = time.perf_counter()
        raw = PairedStrip.loads(packet)
        source = self.ink.english(raw.reading)
        chunks = sections(source, self.reader.table, multiple=multiple)
        if all(m in (a.SPACE, a.LOST) for m in source):
            raise ValueError("The writer needs readable English marks")
        # Run independently so that changing a neighbouring sentence does
        # not change the arithmetic path of this one.
        ends = []
        sequence = []
        edited = 0
        for q in chunks:
            base = len(sequence)

            def observed(i, j, cell):
                if replace is not None:
                    cell = replace(base + j, cell)
                if progress is not None:
                    progress(base + j, cell)
                return cell

            ids = torch.tensor([q.tokens], dtype=torch.long)
            x = pen.write(self.writer, self.ink, ids, replace=observed)[0]
            edited += x.edited
            if x.packet:
                sequence.extend(PairedStrip.loads(x.packet).reading.cells)
            ends.append(
                dict(
                    source_marks=[q.first, q.end],
                    target_marks=[base, len(sequence)],
                    inputs=len(q.tokens),
                    stop=x.stop,
                    empty=not bool(x.text.strip()),
                    edits=x.edited,
                )
            )
        if sequence:
            paper = Folio(tuple(sequence))
            final = PairedStrip(paper, paper).eqr
        else:
            final = None
        natural = all(y["stop"] == "eos" and not y["empty"] for y in ends)
        text = self.ink.display(final) if final else ""
        info = dict(
            weights=self.sha,
            parameters=self.parameters,
            input_sha256=hashlib.sha256(packet).hexdigest(),
            source_marks=len(source),
            unknown_english=source.count(a.LOST),
            parts=ends,
            edited=edited,
            complete=natural,
            output_sha256=hashlib.sha256(final).hexdigest() if final else None,
            glyphs=len(sequence),
            seconds=time.perf_counter() - t,
        )
        return Result(final, text, info)
