"""Encode the fixed CPU lens and verify the exact inverse on the entire alphabet."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from equisymbol import visual_cache as cache
from radial.stream_unlabelled_reader import CAMERA, CAMERA_SHA, camera
from radial.stream_reading_pixels import coarse, glyph_views
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

PUBLIC = Path("evidence/stream-v1/visual-language")
PRIVATE = Path(".local/stream-v1/visual-language")
OUT = PUBLIC / "optical.json"
PATH = PRIVATE / "optical.bin"
RULE = "8aad4deff41640982f5bd1b726ee602d1ed91c06153e0463cb777fe63bcb788f"
CODE = (
    "equisymbol/visual_cache.py",
    "equisymbol/optics.py",
    "equisymbol/context_reader.py",
    "radial/stream_typebank.py",
    "radial/stream_reading_pixels.py",
    "radial/stream_unlabelled_reader.py",
    "research/visual_language/cache.py",
)


def binding(rule):
    if not __debug__ or rule != RULE or sha(PUBLIC / "reuse.md") != rule or sha(CAMERA) != CAMERA_SHA:
        raise ValueError("Unverified reference preparation")
    return dict(rule=rule, eye=CAMERA_SHA, code={k: sha(k) for k in CODE})


def audit(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Supply independent table digest")
    d = read(OUT)
    assert d["bindings"] == binding(RULE) and d["table"] == sha(PATH)
    assert d["glyphs"] == 28534 and d["bytes"] == PATH.stat().st_size == 32 + 512 * d["glyphs"]
    return d


def main(pin):
    start = perf_counter()
    root = cpu()
    if OUT.exists() or PATH.exists():
        raise FileExistsError("Retain the original measurement table")
    settings = binding(pin)
    glyphs = cache.references()
    assert len(glyphs) == 28534
    eye = camera(device="cpu")
    observations = cache.optical(eye, glyphs)
    assert observations.shape == (28534, 384)
    measured = perf_counter() - start
    payload = cache.encode(glyphs, observations)
    digest = sha256(payload).hexdigest()
    now = perf_counter()
    fixed = cache.Table.restore(glyphs, payload, digest)
    ms = (perf_counter() - now) * 1e3
    array, miss = fixed.lookup(eye, glyphs)
    assert not miss and torch.equal(array, observations)
    # Reparse the binary representation without the serving decoder.
    n = len(glyphs)
    high = np.frombuffer(payload, dtype="<f2", offset=32, count=n * 128).reshape(n, 128)
    low = np.frombuffer(payload, dtype="u1", offset=32 + n * 256).reshape(n, 256)
    assert np.array_equal(high.astype(np.float32), observations.numpy()[:, :128])
    assert np.array_equal(
        (low.astype(np.float32) / 255).astype(np.float16), observations.numpy()[:, 128:]
    )
    for a in range(0, n, 256):
        full = np.stack([glyph_views(g)[0] for g in glyphs[a : a + 256]])
        assert np.array_equal(low[a : a + 256], coarse(full).reshape(len(full), 256))
    assert settings == binding(pin)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with PATH.open("xb") as f:
        f.write(payload)
    assert digest == sha(PATH)
    record = dict(
        bindings=settings,
        glyphs=n,
        values=observations.numel(),
        unique_bitmaps=len(fixed.first),
        bytes=len(payload),
        table=digest,
        stamp=payload[:32].hex(),
        observations=sha256(observations.numpy().tobytes()).hexdigest(),
        features_seconds=measured,
        unpack_ms=ms,
        version=str(torch.__version__),
        cost=receipt(root, start),
    )
    assert record["cost"]["seconds"] < 1800 and not record["cost"]["swap_bytes"]
    write(OUT, record)
    assert audit(sha(OUT)) == record
    print("compiled", n, len(payload), measured, ms, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
