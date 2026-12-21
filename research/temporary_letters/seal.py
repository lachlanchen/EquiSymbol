"""An independent rational inverse and a pixel recount before reference access."""

from collections import Counter
from fractions import Fraction as Q
from io import BytesIO
from math import isclose, sqrt
from zipfile import ZipFile
import sys

from PIL import Image
import torch
from radial.stream_folio import Glyph
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import (
    ink_slots as slots,
    ink,
    reading,
    temporary_letters as layer,
)
from research.ink_in_context import produce as inputs
from .study import (
    W,
    N,
    c,
    FILES,
    ARMS,
    EDIT,
    TYPES,
    locked,
    start,
    receipt,
    publish,
    timings,
    images,
)


def solve(z, kind):
    """Construct an integral of each arc relative to its complementary arc."""
    if len(z) == 0:
        return ()
    n = len(z[0])
    f = [list(map(Q, v)) for v in z]
    if kind == "single" or n == 1:
        a = f[0]
    elif kind == "all":
        assert len(f) == n
        a = [sum(f[j][(i + j) % n] for j in range(n)) / n for i in range(n)]
    else:
        assert kind == "cycle" and len(f) >= 2
        h = [v - u for u, v in zip(*f[:2], strict=True)]
        a = []
        for k in range(n):
            included = set(range(1, k + 1))
            a.append(
                sum((k - n if i in included else k) * v for i, v in enumerate(h)) / n
            )
    return tuple(x - a[0] for x in a)


def extra(z):
    n = len(z)
    if n <= 2:
        return None
    v = solve(z, "cycle")
    residual = []
    for k, row in enumerate(z[2:], start=2):
        errors = [Q(x) - Q(z[0][j]) - v[(j - k) % n] + v[j] for j, x in enumerate(row)]
        mean = sum(errors) / n
        residual.extend((e - mean) ** 2 for e in errors)
    return sqrt(sum(residual) / len(residual))


def file(zipper, h, ext, used):
    key = h + "." + ext
    x = zipper.read(key)
    if c.digest(x) != h:
        raise ValueError("Incorrect asset")
    used.add(key)
    return x


def unpack(zipper, h, used):
    a = Carrier.receive(lexicon(), file(zipper, h, "eqg", used))
    if a.corrections:
        raise ArithmeticError("Damaged stream")
    return a


def verify_output(result, kind, z, boxes, image, archive, used):
    vals = solve(z, kind)
    n = len(vals)
    views = min(n, dict(single=1, cycle=2, all=n)[kind])
    ties = [j for j, x in enumerate(vals) if x == max(vals)]
    numeric = tuple(Q(int(x), int(result["denominator"])) for x in result["numerator"])
    assert numeric == vals and result["scores"] == list(map(float, vals))
    assert (
        result["method"] == kind and result["views"] == views and result["ties"] == ties
    )
    p = result["winner"]
    assert p == (ties[0] if ties else None)
    value = unpack(archive, result["eqg"], used)
    assert result["opaque"] == bool(value.unidentified)
    if p is None:
        assert result["stop"] == "abstain" and len(value.ink) == 0
        assert all(result[k] is None for k in ("command", "box", "png"))
        return
    assert result["stop"] == "complete" and result["box"] == boxes[p]
    cmd = unpack(archive, result["command"], used)
    assert cmd.characters == (chr(65 + p),)
    actual = Glyph.from_image(image.crop(boxes[p]))
    assert value.ink.cells == (actual,)
    with Image.open(BytesIO(file(archive, result["png"], "png", used))) as original:
        assert Glyph.from_image(original) == actual


def check(data, source, mode, images, archive, used, detector, counts):
    im = inputs.fetch(source, mode, images)
    hits = slots.locate(detector, im)
    assert data["size"] == list(im.size) and data["mode"] == mode
    assert [list(s.box) for s in hits] == data["boxes"]
    page = layer.Page.from_sites(im, hits)
    assert data["tags"] == list(map(list, page.boxes))
    if mode == "plain":
        return
    n = len(hits)
    _, centers = slots.frame(im, hits)
    assert centers == tuple(((x + r) // 2, (u + v) // 2) for x, u, r, v in page.boxes)
    copies = [ink.visual_hash(page.print(i)) for i in range(n)]
    qs = data["queries"]
    assert len(qs) == 4
    for channel in TYPES:
        for j in range(2):
            q = qs[channel + str(j)]
            if q is None:
                counts["unrendered"] += 1
                continue
            request = reading.take(source["asks"][j])
            assert q["asked"] == request.glyphs.fingerprint
            assert q["prompt"] == c.digest(
                source["asks"][j]
                if channel == "typed"
                else layer.png(request.picture())
            )
            rows = q["observations"]
            assert len(rows) == n
            for shift, r in enumerate(rows):
                assert (
                    r["rgb"] == copies[shift]
                    and r["shift"] == shift
                    and len(r["letters"]) == n
                )
                assert r["positions"] > r["prefix"] > 0 and r["cache_bytes"] > 0
            scores = [v["letters"] for v in rows]
            rms = extra(scores)
            assert (rms is None and q["residual"] is None) or (
                rms is not None and isclose(rms, q["residual"], abs_tol=1e-12)
            )
            for method in ARMS:
                verify_output(
                    q["return_by_arm"][method],
                    method,
                    scores,
                    data["boxes"],
                    im,
                    archive,
                    used,
                )
                counts["returns"] += 1
            counts["requests"] += 1
            counts["suffixes"] += n
            counts["abstentions"] += int(n == 0)


def main(emit):
    t, b = start("seal")
    torch.set_num_threads(1)
    release = receipt("emit", emit)
    assert release["prints"] == N and set(release["files"]) == set(FILES)
    for f, h in release["files"].items():
        c.check(W / f, h)
    source = inputs.inputs(locked()["sources"])
    detector = slots.LineNet.restore(expected=layer.DETECTOR)
    used = set()
    counts = Counter()
    logs = list(c.consume(W / FILES[0], release["files"][FILES[0]]))
    assert len(logs) == len(source) == N
    with images() as db, ZipFile(W / FILES[1]) as assets:
        for i, (row, x) in enumerate(zip(logs, source, strict=True)):
            assert (
                i == row["i"]
                and row["inputs"] == x["views"]
                and set(row["images"]) == {"plain", *EDIT}
            )
            for mode in ("plain", *EDIT):
                check(row["images"][mode], x, mode, db, assets, used, detector, counts)
            if (i + 1) % 100 == 0:
                print("replayed", i + 1, flush=True)
        timed = iter(c.consume(W / FILES[2], release["files"][FILES[2]]))
        diff = Counter()
        cases = [i for i, x in enumerate(source) if x["source"] == "four"][:32]
        for rank, i in enumerate(cases):
            raw = inputs.fetch(source[i], EDIT[0], db)
            m = logs[i]["images"][EDIT[0]]
            for key in TYPES:
                item = m["queries"][key + "0"]
                for kind in timings(rank):
                    sample = next(timed)
                    assert (
                        sample["method"] == kind
                        and sample["channel"] == key
                        and sample["i"] == i
                    )
                    if sample["unrendered"]:
                        assert item is None
                        continue
                    summary = sample["result"]
                    meas = summary["measurements"]
                    assert sample["total_s"] > 0 and summary["sites"] == m["boxes"]
                    verify_output(
                        summary["output"],
                        kind,
                        [r["letters"] for r in meas],
                        m["boxes"],
                        raw,
                        assets,
                        used,
                    )
                    n = summary["output"]["views"]
                    assert len(meas) == n and [r["rgb"] for r in meas] == [
                        r["rgb"] for r in item["observations"][:n]
                    ]
                    diff["measurements"] += int(meas != item["observations"][:n])
                    diff["outputs"] += int(
                        summary["output"] != item["return_by_arm"][kind]
                    )
                    diff["calls"] += 1
        assert (
            next(timed, None) is None
            and len(assets.namelist()) == len(used)
            and set(assets.namelist()) == used
        )
    assert all(release["counts"].get(k, 0) == v for k, v in counts.items())
    assert counts["requests"] + counts["unrendered"] == N * 8
    publish(
        "seal",
        t,
        b,
        emit=emit,
        files=release["files"],
        prints=N,
        counts=dict(counts),
        timing_replay=dict(diff),
        distinct_files=len(used),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
