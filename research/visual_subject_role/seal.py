"""Inspect every site score and the exact ink of every returned glyph before scoring."""

from dataclasses import asdict
import math
from pathlib import Path
import sys
from zipfile import ZipFile
from collections import Counter

import cv2
import torch
import numpy as np
from equisymbol.visual_dialogue import fovea, reading, shape_names as n
from . import emit as e, study as s
from .study import c


def unpack(fd, row, size):
    dims = (np.array(size) + 31) // 32 * 4
    total = int(dims.prod()) + 1
    if total != row["count"] or fd.tell() != row["offset"]:
        raise ValueError("Incorrect score geometry")
    data = fd.read((total * 3 - 2) * 4)
    if len(data) != (total * 3 - 2) * 4 or c.digest(data) != row["digest"]:
        raise ValueError("Changed site probabilities")
    x = np.frombuffer(data, dtype="<f4")
    z, p = x[:total], x[total:].reshape(-1, 2)
    y0, x0 = np.indices((dims[1], dims[0]))
    offset = np.stack((x0, y0), axis=-1).reshape(-1, 2) * 8
    keep = (offset < np.array(size)).all(1)
    if not np.isfinite(p).all() or not np.isfinite(z[:-1][keep]).all() or z[-1] != 0:
        raise ValueError("Invalid support")
    if not np.isneginf(z[:-1][~keep]).all() or np.max(np.abs(p - offset - 4)) > 8.0001:
        raise ValueError("Invalid padding or offset")
    return z, p


def verify(image, record, fd, archive, seen):
    z, p = unpack(fd, record["log"], image.size)
    (where,) = fovea.decode(torch.tensor(z[None]), torch.tensor(p[None]))
    part = record["point"]
    assert asdict(where) == part["point"]
    box, crop = (None, None)
    if where.accepted:
        box, crop = fovea.extract(image, where.x, where.y)
    if crop is None:
        assert record["packet"] is None
        assert part["match"] is part["box"] is part["crop"] is None
    else:
        assert part["box"] == list(box) and crop.digest == part["crop"]
        name = record["packet"]
        raw = archive.read(name + ".eqg")
        assert c.digest(raw) == name
        seen.add(name)
        stream = reading.opaque(raw)
        assert len(stream) == 1
        cell = stream.cells[0]
        expected = image.crop(box).convert("RGBA")
        assert (
            cell.original().size == expected.size
            and cell.original().tobytes() == expected.tobytes()
        )
        assert cell.digest == crop.digest
    match = part["match"]
    if match is None:
        assert record["name"] is None
        if crop:
            x, y = round(where.x), round(where.y)
            assert not (-4 <= x < image.width + 4 and -4 <= y < image.height + 4)
    else:
        assert record["name"] == match["title"]
        if record["name"] is not None:
            assert len(record["name"]) == 1 and match["score"] >= n.MIN_SCORE
            assert match["score"] - match["runner_up"] >= n.MIN_GAP
            assert match["nominees"] > 0
    expected = (
        "identified" if record["name"] is not None else "unread" if crop else "absent"
    )
    assert record["stop"] == expected
    t = record["timing"]
    assert all(x >= 0 and math.isfinite(x) for x in t.values())
    assert abs(t["whole"] - t["decode"] - t["locate"] - t["encode"]) < 1e-8
    return expected


def release(pin):
    rec, b = s.read("emit", pin)
    panel, h = s.read("source", rec["source"])
    b.update(h)
    assert rec["observations"] == panel["pictures"] * len(s.READERS)
    assert set(rec["files"]) == set(e.FILES)
    for fn, digest in rec["files"].items():
        c.check(e.TRACES / fn, digest)
    return rec, panel, b


def observations(rec):
    return c.consume(e.TRACES / e.FILES[0], rec["files"][e.FILES[0]])


def main(pin):
    t = s.begin("seal")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rec, panel, b = release(pin)
    b.update(s.bind(Path(__file__).relative_to(Path.cwd()), s.M / "reading.py"))
    counts = {k: Counter() for k in s.READERS}
    seen = set()
    with (e.TRACES / e.FILES[2]).open("rb") as fd, ZipFile(e.TRACES / e.FILES[1]) as z:
        for j, (obs, (q, raw, image)) in enumerate(
            zip(observations(rec), e.records(panel), strict=True)
        ):
            assert q == {k: v for k, v in obs.items() if k != "arms"}
            assert set(obs["arms"]) == set(s.READERS)
            for name in e.order(j):
                stop = verify(image, obs["arms"][name], fd, z, seen)
                counts[name][stop] += 1
        assert fd.read(1) == b""
        assert len(z.namelist()) == len(seen) == rec["cuts"]
        assert set(z.namelist()) == {k + ".eqg" for k in seen}
    assert all(sum(r.values()) == panel["pictures"] for r in counts.values())
    s.publish(
        "seal",
        t,
        b,
        emit=pin,
        complete=True,
        pictures=panel["pictures"],
        cuts=len(seen),
        stops=counts,
    )


def opened(pin):
    check, b = s.read("seal", pin)
    rec, panel, h = release(check["emit"])
    assert (
        check["complete"]
        and check["pictures"] == panel["pictures"]
        and check["cuts"] == rec["cuts"]
    )
    assert h.items() <= b.items()
    return rec, panel, b


if __name__ == "__main__":
    main(*sys.argv[1:])
