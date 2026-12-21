"""Construct distorted pen training strips from genuine amounts and new type."""

from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
from PIL import ImageFont
import torch
import torch.nn.functional as F

from equisymbol.visual_dialogue import amount_lens as m
from . import study as s

TYPES = [
    Path("/usr/share/fonts/truetype") / (f + ".ttf")
    for f in (
        "dejavu/DejaVuSansMono",
        "dejavu/DejaVuSansMono-Bold",
        "freefont/FreeMono",
        "freefont/FreeMonoBold",
        "liberation/LiberationMono-Regular",
        "liberation/LiberationMono-Bold",
        "ubuntu/UbuntuMono-R",
        "ubuntu/UbuntuMono-B",
        "dejavu/DejaVuSans",
        "dejavu/DejaVuSans-Bold",
        "dejavu/DejaVuSerif",
        "liberation/LiberationSans-Regular",
        "liberation/LiberationSans-Bold",
        "freefont/FreeSans",
    )
]
MAX_LENGTH = 15


def codes(values):
    ids = np.zeros((len(values), MAX_LENGTH), np.int64)
    sizes = np.zeros((len(values),), np.int64)
    for i, v in enumerate(values):
        if not 1 <= len(v) <= MAX_LENGTH:
            raise ValueError("Check the training vocabulary")
        ids[i, : len(v)] = [1 + m.ALPHABET.index(c) for c in v]
        sizes[i] = len(v)
    return ids, sizes


def examples(n):
    """New numbers rather than a catalogue of receipt prices."""
    rng = np.random.default_rng(s.SEED)
    fonts = [
        ImageFont.truetype(str(f), size=36, layout_engine=ImageFont.Layout.BASIC)
        for f in TYPES
    ]
    result = []
    words = []
    for _ in range(n):
        k = int(
            rng.choice(
                [1, 2, 3, 4, 5, 6, 7, 8, 9],
                p=[0.13, 0.06, 0.07, 0.11, 0.24, 0.17, 0.12, 0.06, 0.04],
            )
        )
        # Include rounded, decimal and arbitrarily placed digits.
        seq = rng.integers(0, 10, k)
        if k >= 3 and rng.random() < 0.42:
            seq[-int(rng.integers(1, 4)) :] = 0
        token = "".join(map(str, seq))
        if k > 3 and rng.random() < 0.8:
            cut = "," if rng.random() < 0.55 else "."
            token = cut.join(token[::-1][i : i + 3] for i in range(0, k, 3))[::-1]
            if rng.random() < 0.1:
                token += ".00" if cut == "," else ",00"
        elif k >= 3 and rng.random() < 0.28:
            token = token[:-2] + ("." if rng.random() < 0.6 else ",") + token[-2:]
        if rng.random() < 0.045 and len(token) < MAX_LENGTH:
            token = ("-" if rng.random() < 0.7 else "+") + token
        font = fonts[rng.integers(len(fonts))]
        mask = font.getmask(token, mode="L")
        a = np.frombuffer(bytes(mask), np.uint8).reshape(mask.size[::-1])
        a = cv2.resize(
            a,
            (
                int(rng.uniform(0.70, 0.9) * m.STRIP[1] * min(1, len(token) / 2.8)),
                int(rng.integers(17, 26)),
            ),
        )
        if rng.random() < 0.21:
            a = cv2.dilate(a, np.ones((2, 2), np.uint8))
        page = np.full(m.STRIP, 255, np.uint8)
        y = (page.shape[0] - a.shape[0]) // 2
        x = (page.shape[1] - a.shape[1]) // 2
        page[y : y + a.shape[0], x : x + a.shape[1]] = 255 - a
        result.append(page)
        words.append(token)
    return np.stack(result), words


def actual(images, rows):
    records = []
    max_n = max(len(r["candidates"]) for r in rows)
    raw = np.zeros((len(images), max_n, 5), np.float32)
    which = []
    for i, row in enumerate(rows):
        for j, word in enumerate(row["candidates"]):
            g = word["geometry"]
            if g is None:
                continue
            raw[i, j] = g
            records.append(word["amount"])
            which.append(i * max_n + j)
    boxes = torch.from_numpy(raw).to(images.device)
    out = []
    for i in range(0, len(images), 24):
        strips = m.sample(images[i : i + 24].float() / 255, m.window(boxes[i : i + 24]))
        out.append((strips[:, 0] * 255).round().byte())
    return torch.cat(out)[torch.tensor(which, device=images.device)], records


def distort(image):
    """Random scale, stroke spread, cut orientation, gaps and dot loss."""
    k = len(image)
    a, b = m.axes(*m.STRIP, image.device)
    r = torch.rand((k, 10, 1, 1), device=image.device) - 0.5
    x = a * (1 + 0.23 * r[:, 0:1]) + 0.093 * r[:, 1:2]
    y = b * (1 + 0.37 * r[:, 2:3]) + 0.15 * r[:, 3:4] + a * 0.30 * r[:, 4:5]
    grid = 2 * torch.stack((x.expand_as(y), y), -1).squeeze(1)
    z = F.grid_sample(
        image, grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    # A clipped grayscale range keeps both clean and faded receipts.
    z = (z - 0.90) * (0.90 + 0.92 * r[:, 5:6]) + 0.80 + 0.3 * r[:, 6:7]
    noise = torch.randn_like(z) * (0.065 + 0.093 * r[:, 7:8])
    z = z + noise * (1 + 0.65 * (1 - z))
    expanded = F.max_pool2d(z, 3, 1, 1)
    eroded = -F.max_pool2d(-z, 3, 1, 1)
    z = (
        z
        + (expanded - z) * (r[:, 8:9] - 0.15).clamp_min(0)
        + (eroded - z) * (r[:, 9:10] - 0.075).clamp_min(0)
    )
    return z.clamp(0.0, 1.0)
