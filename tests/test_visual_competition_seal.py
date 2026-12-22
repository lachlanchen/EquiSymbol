from collections import Counter
import itertools
from pathlib import Path
import random

import orjson
import pytest

from equisymbol.visual_dialogue import visual_competition as law
from research.visual_competition import seal, reference


def test_attaining_completions():
    r = random.Random(928)
    for w in ([1], [5, 4, 1, 1], [3, 3, 3], [8, 6, 3, 3, 3], [5, 1, 1], [39, 6, 5]):
        for k in range(len(w) + 1):
            for v in itertools.product((5, 6, 7), repeat=k):
                seen = dict(enumerate(v))
                assert seal.complete(w, seen) == law.certify(w, seen)
    for _ in range(120):
        w = [r.randint(1, 5000) for _ in range(96)]
        ids = sorted(range(96), key=lambda j: -w[j])
        for n in range(0, 97, 8):
            seen = {i: r.randint(0, 19) for i in ids[:n]}
            assert law.certify(w, seen) == seal.complete(w, seen)


@pytest.mark.skipif(
    not (reference.ROOT / reference.WEIGHT).exists()
    or not Path("models/glyph-stream/glyph-reentry/matcher.safetensors").exists(),
    reason="Optional pinned comparison files",
)
def test_actual_scorers_and_independent_readback(monkeypatch):
    import io
    from zipfile import ZipFile
    from PIL import Image, ImageDraw
    from research.visual_competition import study as s, score as a
    import numpy as np
    import torch

    torch.set_num_threads(1)
    reader = a.ref.Reference.load()
    m = s.visual.restore("matcher", s.prior.weight("matcher"), "cpu")
    photo = Image.new("RGB", (512, 384), "white")
    boxes = [
        [x * 64, y * 32, (x + 1) * 64, (y + 1) * 32]
        for x in range(8)
        for y in range(12)
    ]
    for i, b in enumerate(boxes):
        ImageDraw.Draw(photo).text((b[0] + 2, b[1] + 3), str(i) + " Gate", "black")
    x, p = a.auxiliary(m, "cpu", photo, boxes, "Gate")
    cue = {k: s.visual.affinity(x, x[q]) for q, k in enumerate(s.prior.VIEWS)}
    b = s.visual.scores(
        np.ones(96), cue["intact"], np.linspace(-2, 0, 96), cue["exchanged"]
    )
    old = dict(
        ordinal=0,
        boxes=boxes,
        id="fixture-1",
        queries={k: {"packet": k} for k in s.prior.VIEWS},
        rgb="sample",
        size=[512, 384],
    )
    names = {"intact": "Gate", "exchanged": "79"}
    monkeypatch.setattr(a, "timed", lambda fn: (fn(), 5))
    with ZipFile(io.BytesIO(), "w") as z:
        bnk = s.original.Bank(z)
        row = a.evaluate(reader, m, "cpu", old, photo, names, x, cue, b, bnk)

        restored = orjson.loads(orjson.dumps(row))
        stats = Counter()
        seen = set()
        seal.verify((old, photo, names, x, cue, b), restored, z, seen, stats, Counter())
        assert stats["questions"] == 1 and stats["answers"] == 17 and seen == bnk.seen
        restored["choices"]["recheck"] = (restored["choices"]["recheck"] + 1) % 96
        with pytest.raises(AssertionError):
            seal.verify(
                (old, photo, names, x, cue, b), restored, z, set(), Counter(), Counter()
            )
