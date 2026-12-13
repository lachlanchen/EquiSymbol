"""Locate every matching sign on a vertical manuscript page. Assets stay local."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import torch
from PIL import ImageOps

from .stream_atlas import Reader, features, luminance, normalize
from .stream_brush import tile
from .stream_concordance import Matcher, LEARNED, local, spatial, through_field
from .stream_folio import Folio, Glyph, png
from .stream_folio_search import decisions
from .stream_visual_match import InkStem
from .stream_page_writer import Manuscript, LOCAL, PUBLIC, EYE, POLICY, locations, pinned, select
from .stream_mixed_writer import OPTICS, HERE
from .stream_routed_writer import PRIOR, STEM
from .stream_visible import Impressions, INDEX, PIN, dumps, loads
from .stream_sign_readings import native
from .stream_vision import image_from

EVIDENCE = PUBLIC / "concordance"
WEIGHTS = LOCAL / "concordance"
FIT = "952fbe098b72cbee4ea06e4708622a6f792bcf8f9d42faca6d6b9f9af0b58cbc"
OPERATING = "a639211713e1e6a5e4c3a2030b6bfae08323dbec0988ab5fc275a29740c5c3c0"
VALIDATED = "ade8f12e722e8e1319fecceedc2f07e277c55123f475f40e5696bc057b92b3bf"
OPTICAL = "637237c9f06a8c0780805aa878c46d5c6645ae91b5432c29755426a02f948280"


@dataclass(frozen=True)
class Reading:
    mode: str
    arm: str
    query: Glyph
    page: str
    positions: tuple[int, ...]
    answer: Folio
    threshold: float
    logits: tuple[float, ...]

    def trace(self):
        return dict(
            mode=self.mode,
            learner=self.arm,
            cue=self.query.digest,
            source=self.page,
            positions=self.positions,
            output=self.answer.fingerprint,
            comparison="logit >= threshold",
            logits=self.logits,
            threshold=self.threshold,
            calibration=OPERATING,
            fit=FIT,
        )


@dataclass(frozen=True)
class Sheet:
    page: Folio
    slots: torch.Tensor
    views: torch.Tensor
    shape: torch.Tensor
    bank: dict


def planes(items):
    front, brush = [], []
    for cell in items:
        a = normalize(luminance(cell))
        b = tile(cell.original())
        front.append(a)
        brush.append(np.zeros_like(a) if b is None else b)
    return torch.from_numpy(np.stack((np.stack(front), np.stack(brush)), 1))


def pack_bank(page):
    if not isinstance(page, Folio) or not 1 <= len(page) <= 1024:
        raise ValueError("Choose a page with 1 to 1024 visible signs")
    positions = []
    pool = {}
    records = []
    for glyph in page.cells:
        key = glyph.digest
        if key not in pool:
            pool[key] = len(records)
            records.append(glyph)
        positions.append(pool[key])
    return pool, records, positions


class Finder:
    """This readout uses the same two image embeddings as the language model."""

    @classmethod
    def load(cls, root=HERE, *, shared=None, eyes=None):
        root = Path(root)
        folder = root / EVIDENCE

        def doc(name, pin):
            return json.loads(pinned(folder / name, pin).read_bytes())

        fit = doc("fit.json", FIT)
        cal = doc("calibration.json", OPERATING)
        verified = doc("verification.json", VALIDATED)
        if cal["bindings"]["fit"] != FIT or not all(verified["option"][m] for m in ("other", "print")):
            raise ValueError("Search release incomplete")
        if shared is None:
            reader = Reader.load(root / OPTICS, expected=OPTICAL)
            stem = InkStem.load(root / PRIOR / "brush.safetensors", STEM, "cpu")
            policy = json.loads(pinned(root / PUBLIC / "choice.json", POLICY).read_bytes())["policy"][
                "adapted"
            ]
            detect = Manuscript.load(root / LOCAL / "step-3072.safetensors", EYE, policy)
        else:
            reader, stem, detect = shared.base.reader, shared.base.stem, shared.detector
        if reader.views != 4:
            raise ValueError("Need the four-view encoder")
        device = next(reader.model.parameters()).device
        layers = {
            a: Matcher.load(a, root / WEIGHTS / (a + ".safetensors"), fit["weights"][a], device)
            for a in LEARNED
        }
        return cls(reader, stem, detect, layers, cal["policy"], eyes or Impressions.load(INDEX, PIN))

    def __init__(self, reader, stem, detect, layers, policies, eyes):
        self.reader = reader
        self.stem = stem
        self.detector = detect
        self.device = next(reader.model.parameters()).device
        self.layers = layers
        self.policies = policies
        self.eyes = eyes

    def read(self, page):
        return self.detector(image_from(page))

    def typed(self, ch):
        if not isinstance(ch, str) or len(ch) != 1 or ch.isspace():
            raise ValueError("请输入一个字 · Use one printed character")
        g = self.eyes.isolated(ch)
        if g is None:
            raise ValueError("字库没有这个字形，请直接用图 · Missing outline, supply ink instead")
        return g.anonymous()

    def embed(self, records, reused=None):
        crops = planes(records).to(self.device)
        if reused is not None:
            views = reused
            if views.shape != (len(records), 654) or views.device != self.device:
                raise ValueError("Wrong page state")
        else:
            left = features(self.reader.model, crops[:, 0], 4)
            left.masked_fill_(~crops[:, 0].flatten(1).any(1, keepdim=True).bool(), 0)
            right = torch.cat([self.stem(p) for p in crops[:, 1].split(128)])
            views = torch.cat((left, right), 1)
        return views, spatial(crops)

    @torch.inference_mode()
    def prepare(self, page, *, reuse=None, wire=None):
        pool, records, indices = pack_bank(page)
        vectors = None
        if wire is not None:
            if (
                reuse is None
                or reuse.writer.base.reader is not self.reader
                or reuse.writer.base.stem is not self.stem
            ):
                raise ValueError("Unknown visual encoder")
            _, vectors = reuse.auth.reopen(page.fingerprint, len(pool), wire, self.device)
        views, shape = self.embed(records, vectors)
        ids = torch.tensor(indices, device=self.device, dtype=torch.long)
        return Sheet(page, ids, views, shape, pool)

    @torch.inference_mode()
    def batch(self, source, queries, mode="other"):
        if mode not in self.policies:
            raise ValueError("Unknown visual condition")
        cues = tuple(queries)
        if not 1 <= len(cues) <= 64 or not all(isinstance(g, Glyph) for g in cues):
            raise ValueError("Supply between 1 and 64 cue drawings")
        if not isinstance(source, Sheet):
            raise TypeError("Prepare the page first")
        p = self.policies[mode]
        kind = p["learned"]
        t = p["thresholds"][kind]
        v, a = self.embed(cues)
        ids = torch.tensor([source.bank.get(g.digest, -1) for g in cues], device=self.device)
        slots = source.slots
        pairs = local(
            v[None],
            source.views[slots][None],
            (ids[:, None] == slots[None])[None],
            a[None],
            source.shape[slots][None],
        )
        raw = self.layers[kind](
            pairs, torch.ones(pairs.shape[:-1], device=self.device, dtype=torch.bool)
        )[0]
        out = through_field(raw).cpu().numpy()
        fingerprint = source.page.fingerprint
        result = []
        for g, scores in zip(cues, out, strict=True):
            indices = tuple(decisions(scores, t))
            result.append(
                Reading(
                    mode,
                    kind,
                    g.anonymous(),
                    fingerprint,
                    indices,
                    source.page.take(indices),
                    t,
                    tuple(scores.tolist()),
                )
            )
        return result

    def __call__(self, page, cue):
        sheet = page if isinstance(page, Sheet) else self.prepare(page)
        if isinstance(cue, str):
            return self.batch(sheet, [self.typed(cue)], "print")[0]
        if isinstance(cue, bytes):
            cue = Glyph.from_image(ImageOps.exif_transpose(image_from(cue)))
        return self.batch(sheet, [cue])[0]


def write(directory, joint, page, marks, reply):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    for name, stream in (("page", page), ("cue", Folio((reply.query,))), ("answer", reply.answer)):
        data = dumps(joint.encode(stream))
        if joint.read(loads(data, joint)).cells.strip_labels() != stream.strip_labels():
            raise ArithmeticError("The exported image differs")
        (root / (name + ".eqg")).write_bytes(data)
    (root / "cue.png").write_bytes(png(reply.query.original()))
    for i, glyph in zip(reply.positions, reply.answer.cells, strict=True):
        (root / f"{i+1:04d}.png").write_bytes(png(glyph.original()))
    (root / "result.json").write_text(
        json.dumps(dict(**reply.trace(), layout=marks), indent=2, allow_nan=False) + "\n"
    )


def cli():
    import cv2

    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("page", type=Path, help="Page scan or a saved .eqg")
    group = args.add_mutually_exclusive_group(required=True)
    group.add_argument("--cue", type=Path, help="One glyph image or .eqg")
    group.add_argument("--typed", help="One typed character")
    group.add_argument("--at", type=int, help="Zero-based position in the cue page")
    args.add_argument("--other", type=Path, help="Full second page for --at")
    args.add_argument(
        "--out", type=Path, required=True, help="New directory for the stream, unmodified PNGs and trace"
    )
    a = args.parse_args()
    if a.other and a.at is None:
        args.error("Use --other with --at")
    if a.out.exists():
        args.error("Choose a new output directory")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    search = Finder.load()
    joint = native()

    def decode(path):
        return joint.read(loads(path.read_bytes(), joint)).cells

    def read(path):
        if path.suffix.lower() == ".eqg":
            return decode(path), []
        line = search.read(path.read_bytes())
        return line.glyphs, locations(line)

    page, marks = read(a.page)
    if a.typed is not None:
        cue = a.typed
    elif a.at is not None:
        cue = select(read(a.other)[0] if a.other else page, a.at)
    elif a.cue.suffix.lower() == ".eqg":
        glyphs = decode(a.cue)
        if len(glyphs) != 1:
            args.error("Use one sign")
        cue = glyphs.cells[0]
    else:
        cue = a.cue.read_bytes()
    output = search(page, cue)
    write(a.out, joint, page, marks, output)
    print(
        json.dumps(
            {
                "matched": len(output.answer),
                "positions": output.positions,
                "output": output.answer.fingerprint,
            }
        )
    )


if __name__ == "__main__":
    cli()
