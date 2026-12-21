"""Streaming preparation of the private training tensors. Bounded CPU staging."""

import gzip
import numpy as np
import torch
from equisymbol.visual_dialogue import glyph_query as g, word_vision as net
from . import source
from .study import c


def raw_rows(path):
    with gzip.open(path, "rb") as f:
        for line in f:
            yield c.orjson.loads(line)


def raster(path, shape, device):
    assert path.stat().st_size == np.prod(shape)
    stock = torch.empty(shape, device=device, dtype=torch.uint8)
    with path.open("rb") as fd:
        for x in stock.split(1 + ((32 << 20) // stock[0].numel())):
            buf = bytearray(x.numel())
            if fd.readinto(buf) != len(buf):
                raise IOError("Short cache read")
            x.copy_(torch.frombuffer(buf, dtype=torch.uint8).view(x.shape))
        if fd.read(1):
            raise ValueError("Trailing bytes")
    return stock


def centers(record):
    w, h = record["size"]
    x0, y0, rw, rh = record["plane"]
    k = np.array([rw / w, rh / h])
    coords = np.array([x["box"] for x in record["labels"]])
    spans = (coords[:, 2:] - coords[:, :2]) * k
    middle = 0.5 * (coords[:, 2:] + coords[:, :2]) * k + [x0, y0]
    if not ((middle >= 0).all() and (middle < g.SIDE).all() and (spans > 0).all()):
        raise ValueError("Invalid geometry")
    return np.concatenate((middle, spans), axis=-1)


def page_data(counts, device):
    n = counts["used"]
    addresses = np.zeros((n, counts["max_count"], 4), dtype=np.float32)
    seen = 0
    for i, record in enumerate(raw_rows(source.LABELS)):
        assert i == record["ordinal"]
        labels = centers(record)
        addresses[i, : len(labels)] = labels
        seen += len(labels)
    assert i + 1 == n and seen == counts["words"]
    return (
        raster(source.PAGES, (n, 1, g.SIDE, g.SIDE), device),
        torch.as_tensor(addresses, device=device),
    )


SYMBOLS = "0123456789abcdefghijklmnopqrstuvwxyz"


def auxiliaries(text):
    # Within the finite training objective, every mark outside the short alphabet
    # occupies a real position. Only a true unused suffix is ignored.
    if not text:
        raise ValueError("Empty target")
    y = np.full(net.SLOTS, -100, dtype=np.int64)
    for i, k in enumerate(text[: net.SLOTS]):
        y[i] = SYMBOLS.find(k) if k in SYMBOLS else len(SYMBOLS)
    if len(text) < net.SLOTS:
        y[len(text)] = net.CLASSES - 1
    return y


def match_data(counts, device):
    n, t, nt = counts["words"], counts["types"], counts["templates"]
    ys = np.zeros((t, net.SLOTS), np.int64)
    ids = np.zeros((n, 4), np.int64)
    for i, record in enumerate(raw_rows(source.KEYS)):
        assert i == record["class"]
        ys[i] = auxiliaries(record["text"])
    assert i + 1 == t
    j = 0
    for p in raw_rows(source.LABELS):
        for a in p["labels"]:
            assert a["row"] == j
            ids[j] = [a["class"], *a["keys"]]
            j += 1
    assert (
        j == n
        and ids.min() >= 0
        and ids[:, 0].max() == t - 1
        and ids[:, 1:].max() == nt - 1
    )

    def pixels(path, count):
        return raster(path, (count, 1, g.H, g.W), device)

    return (
        pixels(source.CUTS, n),
        pixels(source.QUERIES, nt),
        torch.as_tensor(ids, device=device),
        torch.as_tensor(ys, device=device),
    )


def read(stage, pin, device):
    files = (
        [source.LABELS, source.PAGES]
        if stage == "detector"
        else [source.LABELS, source.KEYS, source.CUTS, source.QUERIES]
    )
    data, _ = source.read(pin, files)
    tensors = (page_data if stage == "detector" else match_data)(data["roster"], device)
    info = dict(
        shapes=[list(t.shape) for t in tensors],
        resident_bytes=sum(t.numel() * t.element_size() for t in tensors),
    )
    return tensors, info
