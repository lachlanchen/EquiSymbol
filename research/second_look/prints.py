"""Paired visual changes. Insert questions without displacing them by their answers."""

from PIL import Image
import numpy as np
from research.twin_print import draw


def strip(text, face):
    x = y = 0
    cells = []
    for letter in text:
        cell = draw.tile(letter, face)
        if x + cell.width > 1024:
            x = 0
            y += 32
        cells.append((cell, (x, y)))
        x += cell.width
    image = Image.new("L", (1024, y + 32), 255)
    for cell, position in cells:
        image.paste(cell, position)
    return image.convert("RGB")


def fields(passage, question, face):
    return strip("資料：" + passage, face), strip(
        "問題：" + question + "\n回答：", face
    )


def pad(image, h):
    if h < image.height:
        raise ValueError("Clipped field")
    result = Image.new("RGB", (image.width, h), "white")
    result.paste(image, (0, 0))
    return result


def insert(source, query, *, center=False):
    height = source.height
    assert source.width == query.width
    at = 32 * (height // 64) if center else 0
    result = Image.new("RGB", (source.width, height + query.height), "white")
    result.paste(source.crop((0, 0, source.width, at)), (0, 0))
    result.paste(query, (0, at))
    result.paste(source.crop((0, at, source.width, height)), (0, at + query.height))
    return result


def change(images):
    a, b = images
    if a.size != b.size:
        raise ValueError("Use a common grid")
    return np.any(np.asarray(a) != np.asarray(b), axis=(1, 2))


def aligned(images):
    height = max(p.height for p in images)
    return tuple(pad(p, height) for p in images)


def training(passage, questions, face):
    yield "end", aligned([draw.page(passage, q, face) for q in questions])
    a, b = [fields(passage, q, face) for q in questions]
    source = a[0]
    assert a[0].tobytes() == b[0].tobytes()
    query = aligned([a[1], b[1]])
    for name in ("first", "middle"):
        yield name, tuple(insert(source, q, center=name == "middle") for q in query)
