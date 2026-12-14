"""Carry original glyphs through a stroke reader. Character names are optional."""

from __future__ import annotations
import argparse
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json

import cv2
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file

from .read_lines import h
from .stream_folio import Folio, Glyph, size_ok
from .stream_selection_base import ROOT, CHECKPOINT, PREFIX, asset, lexicon
from .stream_script_extension import REL
from .stream_script_vote import optical
from .stream_script_ink import Ink, images
from .stream_script_projection import Projection
from .stream_cut_reader import ASSETS

ISOLATED = "aae969a2cfe357ee57ac8fe4c0548502f450ca6da2306307d3f844cc1ef658d3"
PROJECTION = "d3b4c16c17f04c931116082427ca52b3124c5db8da5651cf3771b48dceaac419"
VERIFIED = "7afbcd72daceec2adc4820ec0b47590068758a4c69140a240bcb881a30cc70d5"


class Reader:
    """The API consumes a Folio. Labels supplied by callers never reach the encoder."""

    def __init__(self, net, names):
        if net.training or net.table.device.type != "cpu" or len(names) != net.classes:
            raise ValueError("Expected a frozen CPU classifier with a complete alphabet")
        self.projection = Projection(net) if net.arm == "field" else None
        self.dense = net.directions().detach() if self.projection is None else None
        self.names = names
        self.arm = net.arm
        # Keep just the image path. The classifier has no use for its training table after compilation.
        self.extract = net.extract
        self.head = net.head
        self.style = net.style

    @classmethod
    def load(cls, arm="dense", root=ROOT):
        if arm not in ("dense", "field"):
            raise ValueError("Expected dense or field")
        root = Path(root).resolve()

        def get(f, pin):
            return json.loads(asset(root, PREFIX / REL / f, pin).read_bytes())

        sign = get("verification.json", VERIFIED)
        outcome = get("result.json", sign["result"])
        panel = get("isolated-freeze.json", ISOLATED)
        if get("freeze.json", outcome["freeze"])["bindings"]["isolated"] != ISOLATED:
            raise ValueError("Unmatched recognition experiment")
        fit = get(arm + "-fit.json", panel["bindings"]["models"][arm])
        model = Ink(arm)
        if fit["arm"] != arm or fit["parameters"] != model.sizes() or fit["steps"] != 65536:
            raise ValueError("Different stroke model")
        if arm == "field":
            speed = get("projection.json", PROJECTION)
            if not speed["optional"] or speed["bindings"]["weights"] != fit["weights"]:
                raise ValueError("Compact projection has no verification")
        path = asset(root, CHECKPOINT / REL / (arm + ".safetensors"), fit["weights"])
        model.load_state_dict(load_file(str(path)), strict=True)
        names = (
            asset(root, "models/glyph-stream/reading/cuts/alphabet.txt", ASSETS["alphabet.txt"])
            .read_bytes()
            .decode("utf8")
        )
        return cls(model.eval().requires_grad_(False), names)

    @torch.inference_mode()
    def logits(self, planes):
        features = self.extract((images(planes) - 0.18) * 3.0)
        vector = torch.nn.functional.normalize(self.head(features).float())
        style = self.style(features.mean((-2, -1))).float().softmax(-1)
        if self.projection is None:
            scores = 32.0 * torch.nn.functional.linear(vector, self.dense)
            near = torch.zeros(len(vector), dtype=torch.bool)
        else:
            scores, near = self.projection.guarded(vector)
        if not torch.isfinite(scores).all() or not torch.isfinite(style).all():
            raise FloatingPointError("Nonfinite vote")
        return scores, style, near

    @torch.inference_mode()
    def read(self, sheet, *, threshold=0.5):
        if not isinstance(sheet, Folio) or not 1 <= len(sheet) <= 4096 or not 0 <= threshold <= 1:
            raise ValueError("Use 1–4096 glyphs and a probability in [0,1]")
        results = []
        for i in range(0, len(sheet), 64):
            group = sheet.cells[i : i + 64]
            planes = torch.from_numpy(optical(group))
            scores, styles, near = self.logits(planes)
            probs = scores.softmax(-1)
            # Stable across ties, with the first address as in the original recognition experiment.
            for cell, px, d, style, recheck in zip(group, planes, probs, styles, near, strict=True):
                order = []
                for _ in range(min(len(self.names), 5)):
                    j = int(d.argmax())
                    order.append(dict(index=j, reading=self.names[j], mass=float(d[j])))
                    d[j] = -1
                visible = bool(px.any())
                top = order[0]
                label = top["reading"] if visible and top["mass"] >= threshold else None
                results.append(
                    dict(
                        pixel=cell.digest,
                        visible=visible,
                        reading=label,
                        candidates=order if visible else [],
                        style=style.tolist(),
                        rechecked=bool(recheck),
                    )
                )
        return results


def single(raw):
    with Image.open(BytesIO(raw)) as img:
        if not size_ok(*img.size) or getattr(img, "n_frames", 1) != 1:
            raise ValueError("Supply a bounded, still picture of a mark")
        cell = Glyph.from_image(ImageOps.exif_transpose(img))
    return Folio((cell,))


def collect(joint, *, mark=None, **opts):
    from .answer_page import encode
    from .quote_page import capture

    files = {}
    fields = {k: v for k, v in opts.items() if v is not None}
    if mark is not None:
        if fields:
            raise ValueError("Choose one source")
        page = single(mark)
        info = dict(kind="mark", source=h(mark))
        addresses = (0,)
    else:
        raw, info = capture(joint, fields, "source", files)
        page = raw.cells
        addresses = raw.positions
    encode(joint, page, files, "glyphs")
    return page, addresses, info, files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--mark", type=Path, help="One isolated letter or drawing")
    source.add_argument("--scan", type=Path, help="Run page detection and built-in reading order")
    source.add_argument("--stream", type=Path, help="Editable .eqg or standalone HTML sheet")
    source.add_argument("--text", help="Render first, then label from pixels")
    p.add_argument("--encoder", choices=("dense", "field"), default="dense")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--output", type=Path, required=True)
    opts = p.parse_args()
    if opts.output.exists():
        p.error("Choose a fresh directory")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    t = perf_counter()
    reader = Reader.load(opts.encoder)
    joint = lexicon()[1]

    def take(path, limit):
        if path is None:
            return None
        if not 0 < path.stat().st_size <= limit << 20:
            raise ValueError("Check input size")
        return path.read_bytes()

    page, indices, info, files = collect(
        joint,
        mark=take(opts.mark, 24),
        scan=take(opts.scan, 24),
        stream=take(opts.stream, 64),
        text=opts.text,
    )
    observed = perf_counter()
    votes = reader.read(page, threshold=opts.threshold)
    for index, v, cell in zip(indices, votes, page.cells, strict=True):
        v["source_address"] = index
        v["canonical"] = joint.known(cell)
    prediction = dict(
        encoder=opts.encoder,
        threshold=opts.threshold,
        original=page.fingerprint,
        input=info,
        glyphs=votes,
        label_order=["print", "hand", "historical"],
        files={k: h(v) for k, v in files.items()},
        prepare_seconds=observed - t,
        vote_seconds=perf_counter() - observed,
    )
    opts.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=opts.output.parent) as name:
        folder = Path(name)
        for file, body in files.items():
            (folder / file).write_bytes(body)
        (folder / "votes.json").write_text(
            json.dumps(prediction, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        folder.rename(opts.output)
    print(
        json.dumps(
            dict(
                glyphs=len(page),
                readings=[v["reading"] for v in votes],
                canonical=[v["canonical"] for v in votes],
                original=page.fingerprint,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
