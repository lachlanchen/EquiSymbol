"""Learn a local visual vocabulary from unnamed examples and return real pixels.

Only the first original for each position and one compressed direction need to
survive enrollment. A position has no permanent spelling. Its address remains
meaningful only alongside the corresponding local example stream.
"""

from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from struct import Struct

import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import load_file
import torch

from .glyph_pixels import ink_field
from .glyph_sign import center
from .stream_exchange import dumps, loads, MAGIC as TAPE
from .stream_folio import Glyph, Folio, png, size_ok
from .stream_open_sign import Dictionary, Eye, Match, CODE_BYTES, pack, unit
from .stream_shelf import file_hash


ROOT = Path(__file__).resolve().parents[1]
CLOSE = Path("evidence/stream-v1/heritage/open/serving.json")
PATH = Path(".local/stream-v1/heritage/open")
FAMILY = b"eqbank\0\1"
HEADER = Struct("<8s32sB")
NPIXELS = 8_000_000
NBYTES = 40_000_000
MAX_SIGNS = 32
MAX_SUPPORTS = 5


def manifest(root, pin):
    path = Path(root) / CLOSE
    if not pin or file_hash(path) != pin:
        raise ValueError("Supply the release SHA-256 for this optical system")
    info = json.loads(path.read_bytes())
    if info["format"] != 1 or info["chosen"] not in {"ordinary", "paired"}:
        raise ValueError("Unknown release format")
    for f, s in info["modules"].items():
        if file_hash(Path(root) / f) != s:
            raise ValueError("Updated optical module " + f)
    return info


def restore(root, name, record):
    if name not in {"ordinary", "paired", "all"}:
        raise ValueError("Unknown optical state")
    path = Path(root) / PATH / (name + ".safetensors")
    if file_hash(path) != record["weights"]:
        raise ValueError("Unverified weights")
    model = Eye()
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.eval().requires_grad_(False)


def one(value, joint=None):
    """Use just the ink. Even authored labels, embedded text and box hints are dropped."""
    if isinstance(value, bytes):
        if not 1 <= len(value) <= NBYTES:
            raise ValueError("One bounded image required")
        if value.startswith(TAPE):
            if joint is None:
                raise ValueError("Supply the alphabet for the input stream")
            value = joint.read(loads(value, joint, pixels=NPIXELS)).cells
        else:
            with Image.open(BytesIO(value)) as im:
                return one(im)
    if isinstance(value, Folio):
        if len(value.cells) != 1:
            raise ValueError("Supply a single glyph")
        value = value.cells[0]
    if isinstance(value, Glyph):
        cell = value.anonymous()
    elif isinstance(value, Image.Image):
        if (
            not size_ok(*value.size)
            or value.width * value.height > NPIXELS
            or getattr(value, "n_frames", 1) != 1
        ):
            raise ValueError("Supply one still image up to eight megapixels")
        cell = Glyph.from_image(ImageOps.exif_transpose(value))
    else:
        raise TypeError("Supply the original drawing or its one-cell stream")
    if min(cell.width, cell.height) < 2 or cell.width * cell.height > NPIXELS:
        raise ValueError("Invalid sign dimensions")
    return cell


@dataclass(frozen=True)
class Observation:
    original: Glyph
    box: tuple[int, int, int, int] | None
    feature: np.ndarray | None
    probabilities: tuple[float, ...]


def observe(eye, value, joint=None):
    cell = one(value, joint)
    inp = center(ink_field(cell.original()))
    if inp is None:
        return Observation(cell, None, None, ())
    tile, box = inp
    (key,), (kind,) = eye.see(tile)
    p = kind.double().softmax(-1).cpu().numpy()
    z = key.cpu().numpy()
    if not np.isfinite(p).all() or not np.isfinite(z).all():
        raise ValueError("Nonfinite optical reading")
    return Observation(cell, tuple(map(int, box)), z, tuple(map(float, p)))


@dataclass(frozen=True)
class Bank:
    fingerprint: str
    code: bytes
    samples: Folio
    counts: tuple[int, ...]

    def __post_init__(self):
        if not (
            1 <= len(self.samples) <= MAX_SIGNS
            and len(bytes.fromhex(self.fingerprint)) == 32
            and len(self.counts) == len(self.samples)
            and all(
                isinstance(t, int) and not isinstance(t, bool) and 1 <= t <= MAX_SUPPORTS
                for t in self.counts
            )
            and isinstance(self.code, bytes)
            and len(self.code) == len(self.samples) * CODE_BYTES
            and sum(s.width * s.height for s in self.samples.cells) <= NPIXELS
        ):
            raise ValueError("Bad packet of example directions")

    def select(self, slots):
        """Move or drop classes without re-encoding their reference pictures."""
        ids = tuple(slots)
        if (
            not ids
            or len(ids) != len(set(ids))
            or any(
                not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(self.samples)
                for i in ids
            )
        ):
            raise ValueError("Use distinct positions within this vocabulary")
        return Bank(
            self.fingerprint,
            b"".join(self.code[i * CODE_BYTES : (i + 1) * CODE_BYTES] for i in ids),
            self.samples.take(ids),
            tuple(self.counts[i] for i in ids),
        )

    def serialize(self, joint):
        body = HEADER.pack(FAMILY, bytes.fromhex(self.fingerprint), len(self.samples))
        body += bytes(self.counts) + self.code + dumps(joint.encode(self.samples))
        if len(body) + 32 > NBYTES:
            raise ValueError("Too many bytes for this vocabulary")
        return body + sha256(body).digest()

    @classmethod
    def deserialize(cls, joint, raw):
        if (
            not isinstance(raw, bytes)
            or not HEADER.size + 32 < len(raw) <= NBYTES
            or sha256(raw[:-32]).digest() != raw[-32:]
        ):
            raise ValueError("Damaged vocabulary")
        magic, digest, n = HEADER.unpack_from(raw)
        if magic != FAMILY or not 1 <= n <= MAX_SIGNS:
            raise ValueError("Unknown vocabulary")
        first = HEADER.size + n
        end = first + CODE_BYTES * n
        samples = joint.read(loads(raw[end:-32], joint, pixels=NPIXELS)).cells
        return cls(digest.hex(), raw[first:end], samples.strip_labels(), tuple(raw[HEADER.size : first]))


@dataclass(frozen=True)
class Result:
    observation: Observation
    match: Match | None
    accepted: bool
    reply: Glyph
    reason: str

    def report(self):
        return dict(
            source=self.observation.original.digest,
            box=self.observation.box,
            winner=asdict(self.match) if self.match else None,
            accepted=self.accepted,
            reply=self.reply.digest,
            reason=self.reason,
        )


class Learner:
    """The model is fixed. Enrollment, deletion and substitution change only the caller's bank."""

    def __init__(self, eye, fingerprint, threshold):
        if (
            eye.training
            or len(bytes.fromhex(fingerprint)) != 32
            or (threshold is not None and (not math.isfinite(threshold) or not 0 <= threshold <= 1))
        ):
            raise ValueError("Use frozen weights and the measured cutoff")
        self.eye = eye
        self.fingerprint = fingerprint
        self.threshold = threshold

    @classmethod
    def load(cls, pin, root=ROOT):
        info = manifest(root, pin)
        cfg = info["local"]
        return cls(restore(root, info["chosen"], cfg), cfg["weights"], cfg["threshold"])

    def _agree(self, bank):
        if bank.fingerprint != self.fingerprint:
            raise ValueError("Vocabulary was enrolled by a different model")

    def enroll(self, groups, *, previous=None, joint=None):
        """Append one or more positions. No earlier code is recalculated."""
        if previous is not None:
            self._agree(previous)
        code = bytearray(previous.code if previous else b"")
        samples = list(previous.samples.cells if previous else ())
        counts = list(previous.counts if previous else ())
        if not groups or len(groups) + len(samples) > MAX_SIGNS:
            raise ValueError("A vocabulary can hold 1 to 32 positions")
        for group in groups:
            if not 1 <= len(group) <= MAX_SUPPORTS:
                raise ValueError("One to five examples per position")
            group = [observe(self.eye, x, joint) for x in group]
            if any(x.feature is None for x in group):
                raise ValueError("An empty image cannot be a reference")
            a = unit(np.stack([x.feature for x in group]))
            total = np.sum(a, axis=0, dtype=np.float64, keepdims=True).astype(np.float32)
            unit(total)
            code.extend(pack(total).tobytes())
            samples.append(group[0].original)
            counts.append(len(group))
        return Bank(self.fingerprint, bytes(code), Folio(tuple(samples)), tuple(counts))

    def replace(self, bank, slot, examples, *, joint=None):
        self._agree(bank)
        if not isinstance(slot, int) or isinstance(slot, bool) or not 0 <= slot < len(bank.samples):
            raise ValueError("Slot outside vocabulary")
        new = self.enroll([examples], joint=joint)
        j = slot * CODE_BYTES
        return Bank(
            bank.fingerprint,
            bank.code[:j] + new.code + bank.code[j + CODE_BYTES :],
            Folio(bank.samples.cells[:slot] + new.samples.cells + bank.samples.cells[slot + 1 :]),
            bank.counts[:slot] + new.counts + bank.counts[slot + 1 :],
        )

    def apply(self, bank, query, *, joint=None):
        self._agree(bank)
        obs = observe(self.eye, query, joint)
        if len(bank.samples) < 2 or obs.feature is None:
            return Result(
                obs, None, False, obs.original, "blank" if obs.feature is None else "single_option"
            )
        cut = self.threshold
        match = Dictionary(bank.code).read(obs.feature, cut if cut is not None else 1.0)
        if cut is None:
            reason = "no_cutoff"
        elif match.cosine <= match.next_cosine:
            reason = "ambiguous"
        elif not match.qualified:
            reason = "low_confidence"
        else:
            return Result(obs, match, True, bank.samples.cells[match.slot].anonymous(), "matched")
        return Result(obs, match, False, obs.original, reason)


def dump_cell(folder, basename, cell, joint):
    pixels = png(cell.original())
    wire = dumps(joint.encode(Folio((cell,))))
    if one(wire, joint) != cell.anonymous() or one(pixels) != cell.anonymous():
        raise ValueError("Carrier readback failed")
    (folder / (basename + ".png")).write_bytes(pixels)
    (folder / (basename + ".eqg")).write_bytes(wire)
    return dict(png=sha256(pixels).hexdigest(), stream=sha256(wire).hexdigest())


def cli():
    from .stream_sign_readings import native

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, help="Serving receipt SHA-256")
    parser.add_argument("--bank", type=Path, help="Existing .eqb vocabulary to reuse")
    parser.add_argument(
        "--sign",
        action="append",
        nargs="+",
        type=Path,
        default=[],
        help="Append an unnamed position with 1–5 pictures",
    )
    parser.add_argument("--query", type=Path, help="One image or a single-cell .eqg")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    joint = native()
    learner = Learner.load(args.release)
    files = [x for x in [args.bank, args.query, *sum(args.sign, [])] if x is not None]
    if len(files) > 162 or sum(x.stat().st_size for x in files) > 2 * NBYTES:
        parser.error("Process a smaller collection")
    bank = Bank.deserialize(joint, args.bank.read_bytes()) if args.bank else None
    if args.sign:
        bank = learner.enroll(
            [[p.read_bytes() for p in group] for group in args.sign], previous=bank, joint=joint
        )
    if bank is None or (not args.sign and not args.query):
        parser.error("Provide new examples or a bank and a query")
    result = learner.apply(bank, args.query.read_bytes(), joint=joint) if args.query else None
    data = bank.serialize(joint)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "vocabulary.eqb").write_bytes(data)
    report = dict(
        release=args.release,
        slots=len(bank.samples),
        examples=bank.counts,
        directions_bytes=len(bank.code),
        bank_bytes=len(data),
        bank_sha256=sha256(data).hexdigest(),
    )
    if result:
        report.update(result.report())
        report["original"] = dump_cell(args.out, "source", result.observation.original, joint)
        report["output"] = dump_cell(args.out, "answer", result.reply, joint)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    cli()
