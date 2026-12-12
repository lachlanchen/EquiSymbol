"""Read a set of inscriptions while keeping every unnamed sign at full resolution."""

from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import torch
from .stream_actions import Alphabet, Spellings
from .stream_codec import StreamCodec, LIMIT
from .stream_exchange import loads, dumps
from .stream_folio import Glyph, Folio, png
from .stream_recurrence import RecurrentSign, Annotation, START
from .stream_raster import Tiles
from .stream_tape import Joint

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "models/glyph-stream"
WEIGHTS = ROOT / ".local/stream-v1/bronze/model"
PIN = "8ff7a2ce25af48447bd65a65390b278faa30db3043552ec2d72cd86fe9e1c38c"


def native():
    return Joint(Alphabet.native(Spellings(Tiles.load()), StreamCodec.load(ASSETS / "bytes.json")))


@dataclass(frozen=True)
class Reading:
    glyph: Glyph
    locations: tuple[tuple[int, int], ...]
    answer: Annotation | None
    reason: str | None

    def metadata(self):
        item = self.answer
        return dict(
            shape=self.glyph.digest,
            locations=self.locations,
            unsupported=self.reason,
            distinct_windows=None if item is None else item.unique,
            answers=[]
            if item is None
            else [dict(letter=c, log_gap=s) for c, s in zip(item.ranked, item.scores, strict=True)],
            codes=None if item is None else item.paths.hex(),
        )


def readings(law, joint, documents, *, k=5, max_types=64, per_line=False):
    """One group per exact RGBA bitmap. A label or glyph filename never identifies a group.

    With per_line each stream can have a separate value for the same drawing.
    Inputs are independent contexts. Locations are always in the original streams.
    """
    if not (1 <= k <= 32 and 1 <= len(documents) <= 1024 and 1 <= max_types <= LIMIT):
        raise ValueError("Require 1–1024 documents, 1–32 candidates and a positive sign limit")
    if sum(map(len, documents)) > 131072:
        raise ValueError("Split the corpus")
    groups = defaultdict(list)
    clean = [doc.strip_labels() for doc in documents]
    for index, doc in enumerate(clean):
        for j, g in enumerate(doc.cells):
            if joint.known(g) is None:
                groups[(g, index if per_line else None)].append((index, j))
                if len(groups) > max_types:
                    raise ValueError("Too many distinct pictures. Supply a smaller section.")
    out = []
    for (glyph, idx), sites in groups.items():
        # Only streams containing this exact bitmap can have evidence.
        source = [clean[i] for i in dict.fromkeys(i for i, _ in sites)]
        obs = law.observe(joint, source, glyph)
        # Refuse to read a photograph of an isolated shape from just a prior.
        supported = any(any(START <= t < START + len(law.labels) for t in z.window) for z in obs)
        result = law.suggest(joint, source, glyph, k) if supported else None
        out.append(Reading(glyph, tuple(sites), result, None if supported else "no readable neighbours"))
    return tuple(out)


def as_lines(joint, frame):
    """Split on visible exact newlines. Keep a back-pointer to the unsplit source."""
    lines = []
    at = 0
    for i, c in enumerate(frame.cells):
        if joint.known(c) in ("\n", "\r"):
            if at < i:
                lines.append((at, frame.take(range(at, i))))
            at = i + 1
    if at < len(frame):
        lines.append((at, frame.take(range(at, len(frame)))))
    return lines


def read_signs(law, joint, frame, k=5, per_line=False):
    blocks = as_lines(joint, frame)
    if not blocks:
        return []
    out = []
    for reading in readings(law, joint, [f for start, f in blocks], k=k, per_line=per_line):
        item = reading.metadata()
        item.update(positions=[blocks[i][0] + p for i, p in reading.locations])
        out.append(item)
    return out


def load_input(joint, file):
    if not 0 < file.stat().st_size <= 64 * 2**20:
        raise ValueError("Expected a nonempty stream file up to 64 MiB")
    data = file.read_bytes()
    if data.startswith(b"\x89PNG"):
        frame = Folio.read(data)
    else:
        frame = joint.read(loads(data, joint)).cells
    return frame.strip_labels()


def export(law, joint, docs, dest, k=5, per_line=False):
    results = readings(law, joint, docs, k=k, per_line=per_line)
    dest.mkdir(parents=True, exist_ok=False)
    files = {}

    def save(file, data):
        (dest / file).write_bytes(data)
        files[file] = hashlib.sha256(data).hexdigest()

    for i, doc in enumerate(docs):
        packed = dumps(joint.encode(doc.strip_labels()))
        if joint.read(loads(packed, joint)).cells.strip_labels() != doc.strip_labels():
            raise RuntimeError("Altered original stream")
        save(f"input-{i}.eqg", packed)
    items = []
    for i, item in enumerate(results):
        raw = item.glyph
        row = item.metadata()
        save(f"sign-{i}.png", png(raw.original()))
        if item.answer:
            reply = item.answer
            save(f"options-{i}.png", reply.projection.framed())
            save(f"options-{i}.eqg", dumps(joint.encode(reply.projection)))
        items.append(row)
    record = dict(
        mode="per-document" if per_line else "exact-image",
        documents=len(docs),
        files=files,
        suggestions=items,
    )
    save_json = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    (dest / "readings.json").write_text(save_json, encoding="utf8")
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "streams", type=Path, nargs="+", help="One native .eqg or framed PNG per inscription"
    )
    cli.add_argument("--output", type=Path, required=True, help="New directory")
    cli.add_argument("--k", type=int, default=5)
    cli.add_argument(
        "--separate",
        action="store_true",
        help="Allow the same image to have different readings across inscriptions",
    )
    cli.add_argument("--model", type=Path, default=WEIGHTS)
    cli.add_argument("--sha", default=PIN)
    opt = cli.parse_args()
    if len(opt.streams) > 1024 or sum(f.stat().st_size for f in opt.streams) > 128 * 2**20:
        cli.error("Input too large")
    torch.set_num_threads(1)
    joint = native()
    docs = [load_input(joint, f) for f in opt.streams]
    law = RecurrentSign.load(opt.model, opt.sha)
    record = export(law, joint, docs, opt.output, opt.k, opt.separate)
    print(
        json.dumps(
            dict(
                model=opt.sha,
                documents=len(docs),
                groups=len(record["suggestions"]),
                annotated=sum(bool(s["answers"]) for s in record["suggestions"]),
                folder=str(opt.output),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
