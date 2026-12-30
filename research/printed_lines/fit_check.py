"""Repaint the registered strips and check both full courses and deployable states."""

from collections import Counter
from hashlib import sha256
import sys

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from rapidfuzz.distance import Levenshtein
from equisymbol import line_alphabet as a, line_encoder as enc
from . import strips as d, study as s
from .study import c


def replay(spec):
    assert d.DRAW == spec["count"] == 98304
    n = spec["count"]
    targets = np.fromfile(s.file(spec, d.CODES), np.uint8).reshape(n, 73)
    tiles = np.memmap(s.file(spec, d.INK), np.uint8, mode="r", shape=(n, 32, 768))
    rows = list(s.rows(spec, d.LOG))
    fields = list(d.fields())
    assert len(rows) == n and len(fields) == spec["available"]
    alphabet = a.glyphs()
    assert spec["alphabet"] == a.alphabet_sha()
    lookup = {ch: idx for idx, (_, ch, _) in enumerate(alphabet, 1)}
    assert len(lookup) == 95 and set(lookup) == set(map(chr, range(32, 127)))
    faces = d.faces()
    names = np.repeat(np.arange(len(faces)), [w for _, w in faces])
    random = np.random.default_rng(spec["seed"])
    counts = Counter()
    changed = []
    used = set()
    fseen = set()
    rechecked = 0
    for i, row in enumerate(rows):
        doc, loc, key, pos, word = fields[int(random.integers(0, len(fields)))]
        fi = int(names[int(random.integers(0, len(names)))])
        size = int(random.integers(14, 36))
        start, printed = d.phrase_pick(word, random)
        assert (
            row["source"],
            row["location"],
            row["key"],
            row["offset"],
            row["first"],
            row["font"],
            row["size"],
        ) == (doc, loc, key, pos, start, fi, size)
        assert word[start : start + row["marks"]] == printed
        label = bytes(lookup.get(ch, 96) for ch in printed)
        assert len(label) == targets[i, 0] == row["marks"]
        assert (
            targets[i, 1 : 1 + len(label)].tobytes() == label
            and not targets[i, 1 + len(label) :].any()
        )
        assert row["label"] == sha256(label).hexdigest()
        assert len(label) + sum(token == r for token, r in zip(label, label[1:])) <= 192
        # Use the original random transformations with independent replay of all addresses.
        for z, path in enumerate((faces[fi][0], *d.FALLBACKS)):
            try:
                canvas, w = d.render(printed, path, size, random)
            except ValueError as error:
                if str(error) != "Missing or truncated print":
                    raise
                continue
            if z:
                changed.append({"ordinal": i, "font": path.name})
            break
        else:
            raise ValueError(i)
        assert row["width"] == w and row["ink"] == sha256(tiles[i]).hexdigest()
        assert np.array_equal(tiles[i], canvas) and canvas.any()
        rechecked += 1
        counts.update(label)
        used.add(doc)
        fseen.add(fi)
        if (i + 1) % 16384 == 0:
            print("checked", i + 1, flush=True)
    assert (
        dict(counts) == {int(k): v for k, v in spec["histogram"].items()}
        and changed == spec["font_changes"]
    )
    assert len(used) == spec["papers"] and sum(counts.values()) == spec["marks"]
    return (
        dict(
            images=rechecked,
            marks=sum(counts.values()),
            unknown=counts[96],
            articles=len(used),
            fonts=len(fseen),
            changes=changed,
        ),
        np.array(tiles[:64]),
        targets[:64].copy(),
    )


def audit(run, x, y):
    assert (
        run["verified"]
        and run["steps"] == 12288
        and run["passes"] == 12
        and run["batch"] == 96
        and run["exposures"] == 1179648
    )
    course = np.load(s.file(run, run["arm"] + "-course.npy"), allow_pickle=False)
    assert course.shape == (12288, 6) and np.isfinite(course).all()
    j = np.arange(1, 12289)
    assert np.array_equal(j, course[:, 0])
    rates = np.where(
        j <= 512,
        0.001 * j / 512,
        0.00005 + 0.000475 * (1 + np.cos(np.pi * (j - 512) / 11776)),
    )
    gap = float(np.max(abs(course[:, 1] - rates)))
    assert (
        gap < 2.0e-17
        and np.all(np.diff(course[:, -1]) > 0)
        and course[-1, -1] <= run["duration"]
    )
    assert np.all(course[:, 2] >= -1e-6) and np.all(course[:, 4] >= 0)
    if run["arm"] == "lines":
        assert not np.any(course[:, 3]) and run["predictor"] == run["teacher"] == 0
    else:
        assert (
            np.all(course[:, 3] > 0)
            and run["predictor"] > 0
            and run["teacher"] == run["parameters"]
        )
    assert len(run["diagnostics"]) == 13
    w = s.file(run, run["arm"] + ".safetensors")
    assert run["release_bytes"] == w.stat().st_size
    state = load_file(str(w))
    m = enc.Eye().eval()
    m.load_state_dict(state, strict=True)
    digest = sha256()
    for key, tensor in m.state_dict().items():
        assert torch.isfinite(tensor).all()
        digest.update(key.encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    assert run["state"] == digest.hexdigest() != run["initial"]
    assert run["parameters"] == sum(p.numel() for p in m.parameters())
    with torch.inference_mode():
        v = m(torch.from_numpy(x))
        assert torch.isfinite(v).all()
        ids = v.argmax(-1).numpy()
        assert ids.shape == (64, 192)
        scores = []
        for codes, target in zip(ids, y, strict=True):
            winners = codes[np.r_[True, codes[1:] != codes[:-1]]]
            guess = bytes(int(z) for z in winners if z)
            text = target[1 : 1 + target[0]].tobytes()
            scores.append(Levenshtein.distance(guess, text))
    return dict(
        state=run["state"],
        parameters=run["parameters"],
        rate_difference=gap,
        updates=len(course),
        cpu_float32_edit=sum(scores),
        cpu_exact=scores.count(0),
        gpu=run["diagnostics"][-1],
        verified=True,
    )


def main(pin):
    t, b = s.begin(
        "fit-check",
        s.R / "fit_check.py",
        s.R / "strips.py",
        "equisymbol/line_alphabet.py",
        "equisymbol/line_encoder.py",
        c.check(s.path("predict"), pin),
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = s.read("predict", pin)
    simple = s.read("lines", p["other"])
    assert all(
        p[k] == simple[k]
        for k in (
            "course",
            "initial",
            "strips",
            "preflight",
            "alphabet",
            "parameters",
            "passes",
            "steps",
            "glyphs",
            "batch",
        )
    )
    assert p["state"] != simple["state"]
    pre = s.read("preflight", p["preflight"])
    assert pre["qualified"] and pre["release"] == p["strips"]
    spec = s.read("strips", p["strips"])
    assert p["glyphs"] == 12 * spec["marks"]
    g = np.random.Generator(np.random.PCG64(30270116))
    h = sha256()
    for epoch in range(12):
        order = g.permutation(98304).astype("<i4")
        assert np.array_equal(np.sort(order), np.arange(98304))
        h.update(order.tobytes())
    assert h.hexdigest() == p["course"] == pre["course"]
    source, x, y = replay(spec)
    releases = {run["arm"]: audit(run, x, y) for run in (simple, p)}
    s.finish(
        "fit-check",
        t,
        b,
        camera=pin,
        other=p["other"],
        replayed=source,
        course=h.hexdigest(),
        releases=releases,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
