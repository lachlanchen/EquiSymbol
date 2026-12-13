"""Cite a row of a pictured bilingual dictionary by asking with another image."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from .stream_entry_vision import Locator, WordReader, proposals, pixel_scores, pair_scores, TYPES
from .stream_entry_pixels import Region, canvas, cut, band, input_image, upright, gray, normalize
from .stream_folio import png
from .stream_sign_readings import native

HERE = Path(__file__).resolve().parents[1]
STORE = HERE / ".local/stream-v1/dictionary-pages/internal/weights"
EVIDENCE = HERE / "evidence/stream-v1/dictionary-pages"
DECISION = EVIDENCE / "decision.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(path, pin):
    if digest(path) != pin:
        raise ValueError("Unknown file digest: " + path.name)


def restore(arm, external, device="cpu", store=STORE, base=EVIDENCE):
    path = base / f"trained-{arm}.json"
    verify(path, external)
    item = json.loads(path.read_bytes())
    if item["arm"] != arm or item["updates"] != item["spec"]["steps"]:
        raise ValueError("Unexpected trained arm")
    file = store / (arm + ".safetensors")
    verify(file, item["weights"])
    model = Locator() if arm == "locator" else WordReader(arm)
    model.load_state_dict(load_file(str(file)))
    return model.eval().to(device)


def array(x, d):
    return torch.from_numpy(np.stack(x)).to(d).float().unsqueeze(1) / 255.0


def ink_query(value, joint=None):
    img = input_image(value, joint)
    field = normalize(img)
    if not np.any(field):
        raise ValueError("Query has no visible strokes")
    return field


def winner(ratings, options):
    if not len(options):
        return None
    if len(ratings) != len(options) or not np.isfinite(ratings).all():
        raise ValueError("Invalid scores")
    return min(
        range(len(options)), key=lambda j: (-ratings[j], -options[j].score, options[j].word[1], j)
    )


@dataclass(frozen=True)
class Response:
    position: int | None
    status: str
    score: float | None
    cutoff: float
    region: Region | None
    heading_bounds: tuple | None
    heading_png: bytes | None

    def details(self):
        return dict(
            position=self.position,
            status=self.status,
            similarity=self.score,
            threshold=self.cutoff,
            heading=self.heading_bounds,
            box=self.region.bounds if self.region else None,
            glyph_boxes=self.region.boxes if self.region else [],
            visual=self.region.cells.fingerprint if self.region else None,
        )


@dataclass(frozen=True)
class Page:
    source: Image.Image
    candidates: tuple
    words: torch.Tensor | None

    def respond(self, scores, cutoff):
        j = winner(scores, self.candidates)
        if j is None:
            return Response(None, "no_rows", None, cutoff, None, None, None)
        strength = float(scores[j])
        if strength < cutoff:
            return Response(None, "unconfirmed", strength, cutoff, None, None, None)
        p = self.candidates[j]
        head = cut(self.source, p.word)
        area = Region.select(self.source, cut(self.source, p.answer))
        return Response(j, "cited", strength, cutoff, area, head, png(self.source.crop(head)))


class Reader:
    def __init__(self, locator, model, threshold, device="cpu"):
        self.locator = locator
        self.model = model
        self.threshold = threshold
        self.device = device
        self._joint = None

    @property
    def joint(self):
        if self._joint is None:
            self._joint = native()
        return self._joint

    @classmethod
    def load(cls, pin, device="cpu", *, store=STORE, base=EVIDENCE):
        path = base / DECISION.name
        verify(path, pin)
        settings = json.loads(path.read_bytes())
        arm = settings["selected"]
        if arm not in TYPES:
            raise ValueError("Expected a learned visual comparison")
        loc = restore("locator", settings["fits"]["locator"], device, store, base)
        head = restore(arm, settings["fits"][arm], device, store, base)
        return cls(loc, head, settings["cutoffs"][arm + "/both"], device)

    @torch.inference_mode()
    def index(self, page):
        original = upright(page)
        view = canvas(original)
        x = array([255 - view], self.device)
        z, e = self.locator(x)
        options = tuple(proposals(z[0].cpu(), e[0].cpu()))
        return self.use(original, options)

    def use(self, original, options):
        if not options:
            return Page(original, (), None)
        im = gray(original)
        x = array([normalize(band(im, p.word)) for p in options], self.device)
        return Page(original, tuple(options), x)

    @torch.inference_mode()
    def scores(self, page, fields, models=None):
        models = [self.model] if models is None else models
        if not page.candidates:
            return {
                "pixels": [[] for _ in fields],
                **{
                    m.kind + "/" + k: [[] for _ in fields]
                    for m in models
                    for k in ("shape", "letters", "both")
                },
            }
        x = array(fields, self.device)
        scores = {"pixels": pixel_scores(x, page.words).cpu().tolist()}
        for m in models:
            vals = pair_scores(m(x), m(page.words))
            scores.update({m.kind + "/" + key: v.cpu().tolist() for key, v in vals.items()})
        return scores

    def ask(self, page, query):
        if not isinstance(page, Page):
            page = self.index(page)
        # Accept .eqg as a visual field. Load the alphabet only for that transport.
        from .stream_exchange import MAGIC

        joint = self.joint if isinstance(query, bytes) and query.startswith(MAGIC) else None
        x = ink_query(query, joint)
        scores = self.scores(page, [x])
        return page.respond(scores[self.model.kind + "/both"][0], self.threshold)


def cli():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("page", type=Path, help="An unmarked upright page image")
    q = arg.add_mutually_exclusive_group(required=True)
    q.add_argument("--word", help="One English heading")
    q.add_argument("--drawing", type=Path, help="Image or .eqg word stream")
    arg.add_argument("--out", type=Path, required=True)
    arg.add_argument("--decision", required=True)
    arg.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = arg.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    reader = Reader.load(args.decision, args.device)
    query = args.word if args.word is not None else args.drawing.read_bytes()
    answer = reader.ask(args.page.read_bytes(), query)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f).exists() for f in ("answer.png", "answer.eqg", "heading.png", "answer.json")):
        raise FileExistsError("Use a clean answer directory")
    if answer.region:
        (out / "heading.png").write_bytes(answer.heading_png)
        answer.region.save(out, reader.joint)
    report = dict(
        decision=args.decision,
        page=digest(args.page),
        arm=reader.model.kind,
        files={
            f: digest(out / f) for f in ("heading.png", "answer.png", "answer.eqg") if (out / f).exists()
        },
        **answer.details(),
    )
    (out / "answer.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "glyph_boxes"}))


if __name__ == "__main__":
    cli()
