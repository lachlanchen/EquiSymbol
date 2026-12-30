"""Compare the browser kernels with the registered models on two authored fixtures."""

from base64 import b64encode
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont
import numpy as np
import torch

from equisymbol.portable_lines import pack
from equisymbol.line_capture import intervals, prepare
from equisymbol.line_alphabet import fit_ink, BOUND

SAMPLES = [
    (
        "After the new park opened, the library moved to Archer Road.\nThe reading room opens every Saturday.",
        "Where did the library move?",
        21,
    ),
    (
        "A museum received three clocks in 2011.\nIts staff repaired the largest clock in 2018.",
        "When was the largest clock repaired?",
        31,
    ),
]


def page(text, h):
    font = ImageFont.truetype("DejaVuSans.ttf", h)
    w = max(round(font.getlength(t)) for t in text.splitlines()) + 40
    a = Image.new("RGBA", (w, len(text.splitlines()) * (h + 12) + 18), "white")
    draw = ImageDraw.Draw(a)
    for i, s in enumerate(text.splitlines()):
        draw.text((20, 8 + i * (h + 12)), s, fill="black", font=font)
    return a


def plane(image, model):
    cuts = intervals(image)
    m = prepare(image)
    fields = [fit_ink(m[y:b, x:r], limit=BOUND) for x, y, r, b in cuts]
    raw = model.sensor._paths(fields)
    frames = []
    for f, (g, _) in zip(raw, fields, strict=True):
        v = np.zeros((32, len(f) * 4), np.uint8)
        v[:, : g.shape[1]] = g
        frames.append([b64encode(v.tobytes()).decode(), f.tolist()])
    return dict(
        width=image.width,
        height=image.height,
        rgba=b64encode(image.tobytes()).decode(),
        boxes=cuts,
        lines=frames,
    )


def answer(result):
    x = result.output
    _, (keys, _, geom, _) = next(result.observation.fields())
    return dict(
        left=x.left,
        right=x.right,
        bank=x.word,
        posterior=x.probability,
        text="".join(s or "�" for s in x.packets()[1].characters),
        geometry=geom.tobytes().hex(),
        keys=keys.tolist(),
    )


@torch.inference_mode()
def sample(root):
    reader = pack.trained()
    spec, raw = pack.encode(reader)
    (root / "weights").write_bytes(raw)
    del raw
    (root / "model.json").write_text(pack.embedded(spec))
    cases = []
    for s, q, h in SAMPLES:
        a = page(s, h)
        b = page(q, h)
        orig = s.replace("\n", " ")
        row = dict(images=[plane(im, reader) for im in (a, b)], text=[orig, q])
        row["typed"] = answer(reader.open(orig).ask(q))
        row["printed"] = answer(reader.open(a).ask(b))
        cases.append(row)
    (root / "fixtures.json").write_text(json.dumps(cases, separators=(",", ":")))
    print(len(cases), spec["digest"], flush=True)


if __name__ == "__main__":
    sample(Path(sys.argv[1]))
