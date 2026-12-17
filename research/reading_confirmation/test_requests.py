"""A paragraph can change height, and sources after filtering need not be balanced."""

from hashlib import sha256
from itertools import product

import pytest

from . import requests as q, reserve as r


def test_two_prints():
    doc = dict(id=1, key="en-news", passage="The sun came through the narrow window. " * 18)
    p, raw = q.paint([doc])
    assert len(raw) == 2
    assert p[0]["sizes"]["sans"][1] != p[0]["sizes"]["serif"][1]
    for v in r.VIEWS:
        assert p[0][v] == sha256(raw[p[0][v]]).hexdigest()
    with pytest.raises(AssertionError):
        q.paint([doc, doc])


def test_different_numbers():
    docs = []
    photos = []
    for m, k in enumerate(r.NAMES):
        for j in range(r.MIN + m):
            doc = dict(id=len(docs), key=k, questions=["x", "y"])
            docs.append(doc)
            photos.append(dict(id=doc["id"], sans=doc["id"] * 2, serif=doc["id"] * 2 + 1))
    rows = [
        dict(format=v, clock=t, slot=s, id=d["id"], key=d["key"])
        for d, s, v, h, t in q.addresses(docs, photos)
    ]
    assert len(rows) == len(docs) * 6
    times = list(q.sweeps(rows))
    assert len(times) == 768
    for k, v in product(r.NAMES, r.VIEWS):
        group = [item for item in rows if item["format"] == v and item["key"] == k]
        assert sum(item["clock"] for item in group) == 32
        assert not any(item["clock"] for item in group[32:])
        enrolled = [[rows[i] for step, i in times if step == j and rows[i] in group] for j in range(3)]
        assert enrolled[0] == group[:32] == enrolled[2] == enrolled[1][::-1]
