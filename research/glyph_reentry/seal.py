"""Independent closure on both original views, before using target rectangles."""

from collections import Counter
import math
import sys
from zipfile import ZipFile
import numpy as np
from equisymbol.visual_dialogue import glyph_query as g, word_vision, reading
from . import study as s, emit
from .study import c


def closure(pin):
    entry, b = s.read("emit", pin)
    check(entry)
    rows, parts, pins = emit.issued(entry["recount"])
    assert pins.items() <= b.items()
    return entry, b, rows, parts


def check(entry):
    if set(entry["files"]) != set(emit.FILES) or entry["issued"] != s.ISSUED:
        raise ValueError("Missing file or different writer")
    for key, value in entry["files"].items():
        c.check(s.W / key, value)
    if entry["counts"]["requests"] != 3168 or entry["counts"]["rows"] != 1584:
        raise ValueError("Partial observations")


def records(entry):
    return c.consume(s.W / emit.RECORDS, entry["files"][emit.RECORDS])


def from_bytes(fd, address, count=1):
    n = word_vision.DIM * count * 4
    if address["offset"] != fd.tell() or n != address["bytes"]:
        raise ValueError("Unknown code extent")
    arr = fd.read(n)
    if c.digest(arr) != address["sha"]:
        raise ValueError("Code hash")
    x = np.frombuffer(arr, "<f4").reshape(count, -1).astype("float64")
    if not np.allclose(np.linalg.norm(x, axis=1), 1.0, rtol=1e-5):
        raise ValueError("Non-unit representation")
    return x


def independent(boxes, size, conf, code, queries, signal):
    corners = boxes / np.tile(size, 2)
    prob, pos = signal
    proximity = np.zeros((len(boxes), len(pos)))
    for k in (0, 1):
        w = pos[:, k + 2] - pos[:, k]
        h = (corners[:, k + 2] - corners[:, k])[:, None]
        x = pos[:, k + 2] + pos[:, k]
        y = (corners[:, k + 2] + corners[:, k])[:, None]
        proximity += np.abs(x - y) / (h + w + 0.04)
        proximity += 0.45 * np.abs(np.log(w + 0.012) - np.log(h + 0.012))
    shape = np.log(0.001 + np.sum(np.exp(-2 * proximity) * prob, axis=-1))
    image = 1.5 * np.log(conf.clip(1.0e-8))
    mapped = image + 1.35 * shape
    actual, partner = (16 * np.einsum("ij,j->i", code, q) for q in queries)
    return dict(
        image=image,
        map=mapped,
        combined=mapped + actual,
        transferred=mapped + partner,
        reply=image + actual,
    )


def verify(frame, item, archive, seen, fd):
    src, pic, packets, logits = frame
    assert all(item[k] == src[k] for k in ("ordinal", "id", "rgb", "size"))
    assert set(item["queries"]) == set(item["views"]) == set(s.VIEWS)
    areas = np.asarray(item["boxes"])
    n = len(areas)
    b = np.asarray(item["confidence"])
    w, h = pic.size
    assert 1 <= n <= g.COUNT and areas.shape == (n, 4) and areas.dtype.kind == "i"
    assert (
        (areas[:, :2] >= 0).all()
        and (areas[:, 2:] <= [w, h]).all()
        and (areas[:, :2] < areas[:, 2:]).all()
    )
    assert b.shape == (n,) and ((b >= 0) & (b <= 1)).all() and (np.diff(b) <= 0).all()
    assert item["index_ns"] > 0
    lo = np.maximum(areas[:, None, :2], areas[:, :2])
    hi = np.minimum(areas[:, None, 2:], areas[:, 2:])
    common = (hi - lo).clip(0).prod(-1)
    entire = np.diag(common)
    union = entire[:, None] + entire - common
    assert (common * 20 <= 9 * union + np.diag(entire * 20)).all()
    zero = 0
    qs = {}
    for view in s.VIEWS:
        d = item["queries"][view]
        assert d["packet"] == c.digest(packets[view]) and d["query_ns"] > 0
        pixels = emit.cue(packets[view])
        if pixels is not None:
            assert d["pixels"] == c.digest(pixels.tobytes())
            qs[view] = from_bytes(fd, d["code"])[0]
        else:
            assert d["pixels"] is None and d["code"] is None
            qs[view] = np.zeros(word_vision.DIM)
            zero += 1
    code = from_bytes(fd, item["index"], n)
    drift = 0.0
    for view, adjacent in zip(s.VIEWS, reversed(s.VIEWS), strict=True):
        actual = item["views"][view]
        assert actual["map_sha"] == c.digest(bytes.fromhex(logits[view]))
        assert actual["rank_ns"] > 0 and actual["all_crops_ns"] > 0
        arms = actual["arms"]
        assert set(arms) == set(s.ARMS)
        verify = independent(
            areas,
            pic.size,
            b,
            code,
            (qs[view], qs[adjacent]),
            emit.field(logits[view], src["grid"]),
        )
        for k, rec in arms.items():
            j = rec["choice"]
            diff = abs(rec["score"] - float(verify[k][j]))
            drift = max(diff, drift)
            if (
                j != int(np.argmax(verify[k]))
                or not math.isfinite(diff)
                or diff > 1e-10
            ):
                raise ValueError("Different winner or score")
            assert rec["box"] == areas[j].tolist()
            key = rec["packet"]
            payload = archive.read(key + ".eqg")
            assert c.digest(payload) == key
            mark = reading.opaque(payload)
            assert len(mark.cells) == 1 and mark.cells[0].digest == rec["glyph"]
            if key not in seen:
                seen[key] = rec["glyph"]
            left, top, right, bottom = rec["box"]
            np.testing.assert_array_equal(
                mark.cells[0].pixels(),
                np.asarray(pic.crop((left, top, right, bottom)).convert("RGBA")),
            )
    return n, zero, drift


def main(pin):
    t = s.begin("seal")
    entry, b, rows, parts = closure(pin)
    b.update(emit.bound(s.R / "seal.py"))
    counts = Counter()
    seen = {}
    high = 0.0
    with ZipFile(s.W / emit.PIXELS) as z, (s.W / emit.CODE).open("rb") as fd:
        for frame, item in zip(emit.frames(rows, parts), records(entry), strict=True):
            n, u, error = verify(frame, item, z, seen, fd)
            counts.update(rows=1, requests=2, proposals=n, blank=u)
            high = max(high, error)
            if counts["rows"] % 200 == 0:
                print(counts["rows"], high, flush=True)
        assert fd.read(1) == b"" and sorted(z.namelist()) == sorted(
            k + ".eqg" for k in seen
        )
    counts["packets"] = len(seen)
    assert dict(counts) == entry["counts"]
    s.publish("seal", t, b, emit=pin, counts=counts, maximum=high, verified=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
