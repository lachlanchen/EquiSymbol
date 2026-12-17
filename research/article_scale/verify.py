"""Audit the global distributions from original unnormalized fields, before grading.

Compute the column sums of local probabilities and the exposure of each
physical interval under the scaled windows. Their quotient is the unique
stationary projection. There is no special scoring formula for the seams.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from io import BytesIO
from math import ceil
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np
from PIL import Image

from radial.ilm.paper import BookInput
from radial.stream_folio import Folio
from research.stream_exam_kit import load_rows
from research.stream_legend import write, sha
from research.visual_reading import replay
from . import emit as e, sources as r, fit
from research.overlap_reading import inputs as p
from research.one_field import common as c

OUT = r.PUBLIC / "replay.json"


def recount(record, n, q, z, v):
    parts = ceil((n - 192) / (768 - q))
    assert parts >= 2
    steps = [int(i / parts * (n - 192) + 1e-9) for i in range(parts + 1)]
    cuts = list(zip(steps, [j + 192 for j in steps[1:]]))
    assert record["widths"] == [j - i for i, j in cuts]
    buf = z.read(record["file"])
    assert sha256(buf).hexdigest() == record["digest"]
    a = np.frombuffer(buf, "<f4")
    data = a[: 2310 * parts].reshape(parts, 2310).astype(np.float64)
    x = a[2310 * parts :].reshape(-1, 96).astype(np.float64)
    assert x.shape[0] == sum(record["widths"])
    sub = np.split(x, np.cumsum(record["widths"])[:-1])
    assert np.all(np.isfinite(x) | np.isneginf(x))
    # Exponentiate in one common scale for all raw comparisons.
    exps = np.exp(x - x.max())
    assert np.min(exps[np.isfinite(x)]) > 1e-240
    masses = np.split(exps, np.cumsum(record["widths"])[:-1])
    norm = [m / m.sum() for m in masses]
    seam = []
    for h in range(parts - 1):
        left_mass = norm[h][-192:].sum()
        right_mass = norm[h + 1][:192][np.add.outer(np.arange(192), np.arange(96)) < 192].sum()
        seam.append([left_mass, right_mass])
    scales = np.cumprod([1.0] + [a / b for a, b in seam])
    gap = max(
        np.abs(np.log(scales) - record["scales"]).max(), np.abs(np.log(seam) - record["seams"]).max()
    )
    assert gap < 1e-10
    raw, prob, num, exposure, first = np.zeros((5, n, 96))
    first[: steps[1] + 192] = norm[0]
    for (a, b), x0, z0, mass, scale in zip(cuts, sub, masses, norm, scales, strict=True):
        mask = np.isfinite(x0)
        assert np.array_equal(mask, np.add.outer(np.arange(b - a), np.arange(96)) < b - a)
        raw[a:b] += z0
        prob[a:b] += mass
        num[a:b] += mask
        exposure[a:b] += mask / scale
    assert np.array_equal(num > 0, np.add.outer(np.arange(n), np.arange(96)) < n)
    keep = num > 0
    projected = np.zeros_like(prob)
    projected[keep] = prob[keep] / exposure[keep]
    residual = max(
        abs((projected[i:j] * (x0 > 0)).sum() / s - 1)
        for (i, j), x0, s in zip(cuts, masses, scales, strict=True)
    )
    assert residual < 1e-10
    errors = []
    # Direct summation over the indicator mask for every physical event.
    # This check has no seam shortcut and no log-domain mass accumulation.
    base = []
    conditional = []
    for (i, j), x0 in zip(cuts, masses, strict=True):
        address = (x0 > 0) / num[i:j].clip(min=1)
        base.append(address.sum())
        z0 = address * x0
        conditional.append(z0 / z0.sum())
    assert sum(base) == np.sum(keep)
    new = {}
    for mode in ("zero", "learned"):
        h = np.zeros(parts) if mode == "zero" else (data - data[0]) @ v
        g = np.exp(h - h.max()) * base
        g /= g.sum()
        gap = max(gap, np.abs(np.log(g) - record["log_gates"][mode]).max())
        assert gap < 1e-10
        joint = np.zeros_like(num)
        for (i, j), w, t in zip(cuts, g, conditional, strict=True):
            joint[i:j] += w * t
        assert np.array_equal(joint > 0, keep)
        residual = max(residual, abs(joint.sum() - 1))
        assert residual < 1e-10
        new[mode] = joint
    for name, y in dict(
        first=first, raw=raw / num.clip(min=1), local=prob / num.clip(min=1), overlap=projected, **new
    ).items():
        reply = record["answers"][name]
        i, j = reply["left"], reply["right"]
        y /= y.sum()
        hit = y[i, j - i - 1]
        mx = float(y.max())
        assert abs(hit - mx) < 1e-11
        error = abs(hit - reply["probability"])
        assert error < 1e-10
        errors.append(error)
        # The producer breaks exact ties in log space. A separate floating
        # calculation can round a very close alternative to the same number.
        pos = int(y.argmax())
        if i * 96 + (j - i - 1) != pos:
            raise ArithmeticError("Independent winning address differs", name, i, j, pos, mx - hit)
    return [float(gap), float(residual), float(max(errors))]


def authenticate(row, doc, photo, raw, images, seen):
    view = row["view"]
    assert doc["id"] == row["id"] == photo["id"] and row["key"] == doc["key"]
    assert row["input"] == photo[view]
    if raw is not None:
        assert sha256(raw).hexdigest() == row["input"]
        image = Image.open(BytesIO(raw)).convert("RGBA")
        original = None
    else:
        original = p.glyphs(BookInput("trained"), doc["passage"])
        image = None
    if row["failure"]:
        assert row["scan"] is None and not row["queries"] and image is not None
        return 0
    original, proposed = replay.reconstruction(row["scan"], image, original)
    n = len(proposed)
    assert n == row["scan"]["n"] and len(row["queries"]) == 2
    for slot, query in enumerate(row["queries"]):
        assert (
            slot == query["slot"]
            and query["question"] == photo["queries"][slot]
            and query["q"] == photo["lengths"][slot]
        )
        assert list(query["conditions"]) == list(e.CONDITIONS)
        for outcome in query["conditions"].values():
            assert list(outcome["answers"]) == list(e.METHODS)
            for hit in outcome["answers"].values():
                i, j = hit["left"], hit["right"]
                assert 0 <= i < j <= n and j - i <= 96 and 0 < hit["probability"] <= 1.00001
                assert hit["boxes"] == (None if image is None else row["scan"]["boxes"][i:j])
                for name, seq in (("original", original), ("working", proposed)):
                    digest = hit[name]
                    data = Folio(tuple(seq[i:j]))
                    assert data.fingerprint == digest
                    if digest not in seen:
                        packet = images.read(digest + ".png")
                        assert Folio.read(packet).fingerprint == digest and data.framed() == packet
                        seen.add(digest)
                letters = replay.decoder(proposed[i:j])
                assert letters.text == hit["spelling"] and list(letters.holes) == hit["missing"]
    return n


def binding(pin):
    return dict(
        freeze=pin,
        code=sha(__file__),
        reconstruction=sha(replay.__file__),
        originals=sha(replay.original.__file__),
    )


def verify(pin):
    root, start = c.setup([OUT], cpu=True)
    if OUT.exists():
        raise FileExistsError("Preserve original coordinate checks")
    seal = e.frozen(pin)
    docs, photos, pages = e.inputs(seal["bindings"]["inputs"])
    _, vector = fit.load(seal["bindings"]["fit"])
    stream = load_rows(e.FOLDER / "calls.gz", seal["files"]["calls.gz"])
    seen, files = set(), set()
    counts = Counter()
    errors = [0.0, 0.0, 0.0]
    with ZipFile(e.FOLDER / "answers.zip") as images, ZipFile(e.FOLDER / "scores.zip") as z:
        for d, (doc, photo) in enumerate(zip(docs, photos, strict=True), 1):
            for view in p.VIEWS:
                row = next(stream)
                assert row["view"] == view
                n = authenticate(row, doc, photo, pages.get(photo[view]), images, seen)
                counts["pages"] += 1
                counts["failures"] += not n
                for query in row["queries"]:
                    q = query["q"]
                    for name, out in query["conditions"].items():
                        if n + q > 960:
                            assert out["file"] == f"{doc['id']}/{view}/{query['slot']}/{name}.bin"
                            assert out["file"] not in files
                            files.add(out["file"])
                            gaps = recount(out, n, q, z, vector)
                            errors = list(map(max, errors, gaps))
                            counts["long_decisions"] += len(e.METHODS)
                        else:
                            assert out["short"] and all(
                                v == out["answers"]["first"] for v in out["answers"].values()
                            )
                            counts["unmodified_short"] += 1
                        counts["paired_glyph_frames"] += len(e.METHODS)
            if d % 16 == 0:
                print("replayed", d, round(perf_counter() - start, 1), flush=True)
        assert set(images.namelist()) == {k + ".png" for k in seen} and len(seen) == seal["images"]
        assert set(z.namelist()) == files and len(files) == seal["fields"]
        assert next(stream, None) is None
    assert counts["pages"] * 24 == counts["paired_glyph_frames"] + 24 * counts["failures"]
    cost = c.cpu_cost(root, start)
    write(
        OUT,
        dict(
            bindings=binding(pin),
            counts=counts,
            documents=len(docs),
            unique_images=len(seen),
            score_fields=len(files),
            max_log_scale_error=errors[0],
            max_relative_normalization_error=errors[1],
            max_probability_error=errors[2],
            cost=cost,
        ),
    )
    print("terminal", counts, errors, sha(OUT), flush=True)


if __name__ == "__main__":
    verify(*sys.argv[1:])
