"""Rebuild the original training lines and crops from text and addressed faces."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from random import Random
from time import perf_counter
import sys
import cv2
import numpy as np
from PIL import Image

from radial.stream_folio import Glyph
from radial.stream_reading_pixels import glyph_views
from radial.stream_crop_observation import tone
from research import stream_crop_schedule as schedule
from research import prepare_stream_crop_learning as build
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write

m = schedule.m
HERE = "research/check_stream_crop_material.py"


def check_document(r, text, alpha):
    seed = m.seed(r["identity"])
    rng = Random(seed)
    generator = np.random.default_rng(seed ^ 0x7C44)
    letters = []
    h = sha256()
    i = 0
    total = Counter()
    small = []
    radiometry = []
    rows = []
    while i < len(text):
        part = text[i : i + rng.randrange(24, 58)]
        face = m.choose(rng, part)
        size = rng.choice(m.SIZES)
        line = m.strokes(part, face, size, alpha, total)
        if len(line) > 1:
            rows.append([i, len(part), face, size, len(line)])
            gray, ends = m.render(line, size, rng, generator)
            assert len(ends) == len(line) + 1 and ends[0] == 0 and ends[-1] == gray.shape[1]
            h.update(np.asarray(gray.shape, dtype="<i4").tobytes())
            h.update(gray.tobytes())
            h.update(np.asarray(ends, dtype="<i4").tobytes())
            for j, (lo, hi) in enumerate(zip(ends[:-1], ends[1:], strict=True)):
                assert hi > lo
                x = gray[:, lo:hi]
                original = Glyph.from_image(Image.fromarray(x))
                outer, center = glyph_views(original)
                reduced = np.rint(np.array(outer, dtype="f8").reshape(16, 3, 16, 3).mean((1, 3))).astype(
                    "u1"
                )
                small.append(np.concatenate((center.flatten(), reduced.flatten())))
                radiometry.append(tone(np.asarray(original.original().convert("L"))))
                letters.append(alpha[part[line[j][2]]])
        i += len(part)
    assert h.hexdigest() == r["original"] and rows == r["lines"] and len(letters) == r["n"]
    return np.stack(small), np.stack(radiometry), np.array(letters, dtype="<u2")


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert not schedule.VALID.exists() and cv2.getNumThreads() == 1
    result = m.confirmed(pin)
    assert sha(build.HERE) == result["script"]
    answers = schedule.roster(result)
    assert len(answers) == result["selected"]
    expected = list(m.sample())
    pos = 0
    alpha = m.alphabet()
    address = Counter()
    examples = {}
    for old, r in zip(expected, answers, strict=True):
        part = "validation" if old["validation"] else "fit"
        assert r["partition"] == part and r["offset"] == pos
        assert (old["collection"], old["identity"], old["index"]) == (
            r["collection"],
            r["identity"],
            r["index"],
        )
        assert r["n"] == sum(e[-1] for e in r["lines"])
        # The full document digest belongs to the signed input manifest.
        r = dict(r, address=old["address"])
        pos += r["n"]
        address[r["partition"]] += r["n"]
        if r["n"]:
            key = r["collection"] + "/" + part
            examples.setdefault(key, r)
            if part == "fit":
                examples[r["collection"] + "/last"] = r
    assert dict(address) == result["partitions"]
    assert len(examples) == 3 * len(m.flow.COLLECTIONS)
    mat, tone_, target = [
        np.memmap(m.FOLDER / file, dtype=dt, mode="r", shape=shape)
        for file, dt, shape in (
            ("matrix.u8", "u1", (pos, m.WIDTH)),
            ("contrast.f16", "<f2", (pos, m.EXTRA)),
            ("targets.u16", "<u2", (pos,)),
        )
    ]
    assert np.all(target < len(alpha))
    for i in range(0, pos, 16000):
        value = tone_[i : i + 16000]
        assert np.isfinite(value).all() and np.all(value >= 0)
    current = None
    observed = Counter()
    for v in examples.values():
        if v["collection"] != current:
            current = v["collection"]
            source = m.flow.Corpus(current, "fit")
        text = m.document(source, v)
        assert m.flow.h("".join(text.split()).casefold()) == v["body"]
        x, tone2, y = check_document(v, text, alpha)
        u = slice(v["offset"], v["offset"] + v["n"])
        assert (
            np.array_equal(x, mat[u])
            and np.array_equal(tone2, tone_[u])
            and np.array_equal(y, target[u])
        )
        observed.update(documents=1, letters=len(y), lines=len(v["lines"]))
    report = dict(
        print=pin,
        script=sha(HERE),
        schedule=sha(schedule.HERE),
        rule=schedule.contract(result),
        sizes=dict(address),
        checked=dict(observed),
        all_labels=len(target),
        cost=receipt(cg, t),
    )
    write(schedule.VALID, report)
    print(sha(schedule.VALID), report["rule"], report["checked"], report["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
