"""Locate an issued glyph on a photograph, or search the page with a word you know.

Use --find to supply the search word directly without loading the language model.
The program always proposes a candidate, including on pages where the word is absent.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
from copy import copy
from hashlib import sha256
import argparse
import json
import numpy as np
import torch
from PIL import Image
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph, png
from .visible_reply import Carrier
from .visual_dialogue import (
    glyph_query as g,
    search_ink as search,
    reading,
    ink,
    exchange,
    print_location as location,
)

ROOT = Path("evidence/stream-v1/glyph-reentry")
WARNING = "Always proposes a location. Check the original photograph. The crop can contradict the answer."


def weights(root=ROOT):
    from .glyph_search_release import FITS

    pins = {}
    for k, h in FITS.items():
        p = root / (k + ".json")
        payload = p.read_bytes()
        if sha256(payload).hexdigest() != h:
            raise ValueError("Use the published fit")
        info = json.loads(payload)
        pin = info["weights"]
        if (
            info["stage"] != k
            or sha256((search.MODEL / (k + ".safetensors")).read_bytes()).hexdigest()
            != pin
        ):
            raise ValueError("Unexpected visual model")
        pins[k] = pin
    if set(pins) != {"detector", "matcher"}:
        raise ValueError("Need two weights")
    return pins


def photo(value):
    if isinstance(value, Carrier):
        value = reading.opaque(value.payload)
    if isinstance(value, Folio):
        if len(value.cells) != 1:
            raise ValueError("Use one picture for the page")
        value = png(value.cells[0].original())
    if isinstance(value, Image.Image):
        value = png(value)
    return ink.photo(value)


def picture(value):
    """Search by any marked strip, including a crop that has no transcription."""
    if isinstance(value, bytes):
        value = ink.photo(value)
    if isinstance(value, Image.Image):
        value = Folio((Glyph.from_image(value),))
    return reading.take(value).glyphs


@dataclass(frozen=True)
class Choice:
    page: Image.Image
    packet: Carrier
    bounds: list
    detail: dict
    query: np.ndarray | None
    selection: object | None = None

    def export(self):
        query = (
            {}
            if self.query is None
            else {"stimulus.png": png(Image.fromarray(self.query))}
        )
        if self.selection is not None:
            info, files = self.selection.export()
        else:
            mark = self.packet.ink.cells[0]
            files = {"word.eqg": self.packet.payload, "word.png": png(mark.original())}
            if (
                Glyph.from_image(location.crop(self.page, self.bounds)).digest
                != mark.digest
            ):
                raise ValueError("Different photograph")
            info = dict(
                selection=dict(
                    source=ink.visual_hash(self.page),
                    box=self.bounds,
                    mark=mark.digest,
                    size=list(self.page.size),
                )
            )
        files.update(query)
        info.update(
            version="glyph-search/1",
            files={k: sha256(v).hexdigest() for k, v in files.items()},
        )
        info["selection"].update(note=WARNING, **self.detail)
        return info, files

    def save(self, out):
        info, files = self.export()
        exchange.save(out, info, files)
        return info


class Finder:
    """Inspect once and query repeatedly. No language generation in this interface."""

    def __init__(self, searcher, pins):
        self.net = searcher
        self.pins = pins
        self.components = {
            k: sum(p.numel() for p in getattr(searcher, k).parameters()) for k in pins
        }

    @classmethod
    def load(cls, device="cpu"):
        pins = weights()
        return cls(search.Search.load(device=device), pins)

    def index(self, page):
        scene = photo(page)
        return scene, self.net.inspect(scene)

    def locate(self, view, strip, field=None):
        scene, site = view
        raster = g.marks(strip)
        query = None if raster is None else self.net.embed([raster])[0]
        score = site.choice(query, field)
        key = "combined" if field is not None else "reply"
        votes = score[key]
        j = int(np.argmax(votes))
        box = site.boxes[j].tolist()
        crop = Glyph.from_image(location.crop(scene, box))
        packet = Carrier.make(lexicon(), Folio((crop,)))
        choices = {k: site.boxes[int(np.argmax(v))].tolist() for k, v in score.items()}
        detail = dict(
            search_weights=self.pins,
            parameters=self.components,
            search=key,
            index=j,
            proposals=len(votes),
            alternatives=choices,
            confidence=float(site.confidence[j]),
            margin=float(votes[j] - np.partition(votes, -2)[-2])
            if len(votes) > 1
            else None,
            used_query=raster is not None,
        )
        return Choice(scene, packet, box, detail, raster)

    def search(self, query, *, view):
        return self.locate(view, picture(query))

    def find(self, query, *, page):
        return self.search(query, view=self.index(page))


class Reader:
    """The underlying writer runs once. Then the actual visible answer is read back."""

    def __init__(self, reader, finder):
        from .quote_print import Reader as First

        self.first = First(reader)
        self.finder = finder

    @torch.inference_mode()
    def ask(self, *parts, page, **kwargs):
        first = copy(self.first)
        # The capture is local to this call. No model hook or shared mutable output.
        observed = []

        def capture(*inputs):
            v = self.first.net(*inputs)
            observed.append(v.detach().reshape(-1, 5).cpu().numpy())
            return v

        first.net = capture
        result = first.ask(*parts, page=page, **kwargs)
        (raw,) = observed
        scene = result.reply.turn.page.picture()
        hw = result.reply.grids[0]
        field = location.edges(raw, hw)
        if location.locate(raw, hw, scene.size).box != result.bounds:
            raise ValueError("The initial decision changed")
        strip = result.answer.displayed.ink
        chosen = self.finder.locate(
            (scene, self.finder.net.inspect(scene)), strip, field
        )
        about = dict(result.reply.about)
        about["components"] = dict(
            about["components"],
            **{"search_" + k: v for k, v in self.finder.components.items()},
        )
        about["parameters"] = sum(about["components"].values())
        final = replace(
            result,
            reply=replace(result.reply, about=about),
            crop=chosen.packet,
            bounds=chosen.bounds,
            mode="combined",
        )
        return replace(
            chosen, selection=final, detail=dict(chosen.detail, initial=result.bounds)
        )


def main(argv=None):
    from .reading import Segment, file_input

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--page", required=True)
    p.add_argument("--out", type=Path, required=True)
    for k in ("--text", "--image", "--glyphs", "--tokens"):
        p.add_argument(k, action=Segment, dest="parts")
    p.add_argument(
        "--find", action="store_true", help="Direct visual search for the supplied word"
    )
    p.add_argument("--typed", action="store_true", help="Use a lexical question")
    p.add_argument(
        "--verbatim",
        action="store_true",
        help="Do not append a request for a short answer",
    )
    p.add_argument("--device", choices=("cpu", "0", "1"))
    p.add_argument("--folder")
    p.add_argument("--limit", type=int, default=32)
    a = p.parse_args(argv)
    if not a.parts or a.out.exists() or not 1 <= a.limit <= 512:
        p.error("Use an input and a new output folder")
    if a.find and (a.typed or a.verbatim or a.folder or len(a.parts) != 1):
        p.error("Supply one query for a direct search")
    device = a.device or ("cpu" if a.find else "0")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    page = file_input("--page", a.page)
    parts = [file_input(k, v) for k, v in a.parts]
    target = "cpu" if device == "cpu" else "cuda:" + device
    if a.find:
        result = Finder.load(target).find(parts[0], page=page)
    else:
        from .sightline_model import opened

        with opened(device, a.folder, arm="ink") as reader:
            result = Reader(reader, Finder.load(target)).ask(
                *parts, page=page, typed=a.typed, phrase=not a.verbatim, limit=a.limit
            )
    meta = result.save(a.out)
    print(
        json.dumps(
            dict(
                text=meta.get("text"),
                box=result.bounds,
                search=result.detail["search"],
                output=str(a.out),
                note=WARNING,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
