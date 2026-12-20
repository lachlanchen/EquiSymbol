"""Pixel grid shared by the point reader and its training photographs."""

import numpy as np
from PIL import Image, ImageOps

MAX_WH = (1024, 384)


def sample(image):
    if (
        not isinstance(image, Image.Image)
        or min(image.size) < 8
        or any(a > b for a, b in zip(image.size, MAX_WH, strict=True))
    ):
        raise ValueError("Focus expects a compact question image")
    if image.mode == "RGBA":
        rgb = Image.new("RGB", image.size, "white")
        rgb.paste(image, mask=image.getchannel("A"))
        image = rgb
    w, h = image.size
    g = ImageOps.expand(image.convert("L"), (0, 0, w % 2, h % 2), fill=255)
    return 255 - np.asarray(g.reduce(2))
