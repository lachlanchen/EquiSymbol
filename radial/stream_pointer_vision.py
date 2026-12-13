"""Visible evidence for answering by location. No Unicode tag is trusted."""

from __future__ import annotations
from functools import lru_cache
import unicodedata

import numpy as np
import torch

from .stream_folio import Folio
from .stream_reading_layer import LENGTH

INDEX = np.dtype([("value", "<u2"), ("confidence", "<f2"), ("second", "<f2")])
AUX = 48
LOCAL = 384
MATCHES = (1, 2, 4, 8, 16)


def identities(question, page):
    # Same bytes, size and position in the RGBA plane define equal images.
    pool = {}
    keys = []
    for cell in (*question.cells, *page.cells):
        keys.append(pool.setdefault((cell.width, cell.height, cell.rgba), len(pool) + 1))
    return np.asarray(keys, np.int32)


def spell(names, observed):
    a = np.frombuffer(names.encode("utf-32-le"), dtype="<u4")
    return a[observed["value"]].astype("<u4", copy=False).tobytes().decode("utf-32-le")


def ink_bank(optical, cells):
    views = optical.observe([Folio(tuple(cells[i : i + 1024])) for i in range(0, len(cells), 1024)])
    if not views:
        raise ValueError("Provide at least one image")
    return torch.cat((torch.zeros(1, LOCAL), *views)).contiguous()


@torch.inference_mode()
def estimate(optical, vectors, images, sections, *, budget=3072):
    """Conserve all visual positions and restart context at each field boundary.

    Same complete alphabet and decision as OpticalReader.project. Avoid converting
    every intermediate character hypothesis to a Python object while training.
    """
    if not LENGTH <= budget <= 3072 or not sections or not len(images):
        raise ValueError("Unsupported reading chunk")
    if (
        min(sections) <= 0
        or sum(sections) != len(images)
        or min(images) <= 0
        or max(images) >= len(vectors)
    ):
        raise ValueError("Invalid cell address")
    if vectors.device != optical.device or vectors.shape[1] != LOCAL or vectors.ndim != 2:
        raise ValueError("Observation device or shape")
    out = np.empty((len(images),), INDEX)
    offset = 0
    blocks = []
    for length in sections:
        blocks.extend((offset + lo, min(LENGTH, length - lo)) for lo in range(0, length, LENGTH))
        offset += length
    blocks.sort(key=lambda b: -b[1])
    start = 0
    while start < len(blocks):
        width = blocks[start][1]
        part = blocks[start : start + budget // width]
        keys = np.zeros((len(part), width), np.int32)
        for i, (base, n) in enumerate(part):
            keys[i, :n] = images[base : base + n]
        index = torch.as_tensor(keys, device=vectors.device)
        values = vectors[index].float()
        scores = optical.layer(values, optical.bank, index != 0)
        value, best = scores.max(-1)
        norm = scores.logsumexp(-1)
        scores.scatter_(-1, best[..., None], -torch.inf)
        rival = scores.amax(-1)
        chosen = (
            torch.stack((best.float(), (value - norm).exp(), (rival - norm).exp()), -1).cpu().numpy()
        )
        if not np.isfinite(chosen).all():
            raise FloatingPointError("Invalid reading")
        for a, (base, n) in enumerate(part):
            target = out[base : base + n]
            for j, k in enumerate(INDEX.names):
                target[k] = chosen[a, :n, j]
        del scores
        start += len(part)
    return out


def pairs(values, n):
    """At each endpoint test for common runs, in either field and each direction."""
    question, document = values[:n], values[n:]
    table = question[:, None] == document[None, :]
    result = np.zeros((len(values), len(MATCHES) * 2), np.uint8)
    for i, k in enumerate(MATCHES):
        if min(len(question), len(document)) < k:
            break
        if i:
            step = k // 2
            table = table[:-step, :-step] & table[step:, step:]
        for field, found in ((result[:n], table.any(1)), (result[n:], table.any(0))):
            field[: len(found), 2 * i] = found
            field[k - 1 :, 2 * i + 1] = found
    return result


@lru_cache(maxsize=65536)
def shape(c):
    n = ord(c)
    a = unicodedata.category(c)
    return (
        c.isspace(),
        c.isalpha(),
        c.isdecimal(),
        c.islower(),
        c.isupper(),
        n <= 127,
        0x3400 <= n <= 0x9FFF or 0x20000 <= n < 0x32400,
        a.startswith("P"),
        a in {"Ps", "Pi"},
        a in {"Pe", "Pf"},
        a.startswith("S"),
        a.startswith("M"),
        c in ".!?。！？",
        c in ",，、;；",
        c in "\n\r",
        a.startswith("C"),
    )


def local(keys, observation, text, n):
    """48 features per position including physical and read matches."""
    m = len(text)
    if not 0 < n < m or keys.shape != (m,) or observation.shape != (m,):
        raise ValueError("Unaligned question or source")
    parts = np.empty((m, AUX), np.uint8)
    parts[:, :16] = np.asarray(list(map(shape, text)), np.uint8) * 255
    for section, indicator in ((parts[:n], 1), (parts[n:], 0)):
        k = len(section)
        t = np.arange(k)
        section[:, 16] = indicator * 255
        section[:, 17] = (t == 0) * 255
        section[:, 18] = (t == k - 1) * 255
        section[:, 19] = np.rint(255 * t / max(k - 1, 1))
        section[:, 20] = np.rint(255 / (1 + t) ** 0.5)
        section[:, 21] = np.rint(255 / (k - t) ** 0.5)
        section[:, 22] = round(255 * k / 1024)
        section[:, 23] = (t % LENGTH == 0) * 255
    a, b = observation["confidence"].astype(np.float32), observation["second"].astype(np.float32)
    if not (np.isfinite(a + b).all() and (a <= 1).all() and (a >= b).all() and (b >= 0).all()):
        raise ValueError("Invalid character probability")
    parts[:, 24] = np.rint(255 * a)
    parts[:, 25] = np.rint(255 * b)
    parts[:, 26] = np.rint(255 * (a - b))
    parts[:, 27] = np.rint(255 * np.sqrt(1 - a))
    parts[:, 28:38] = pairs(keys, n) * 255
    parts[:, 38:48] = pairs(observation["value"], n) * 255
    return parts
