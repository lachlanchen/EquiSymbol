"""Verify the raw-score and returned-ink closure independently on small and full-sized synthetic pages."""

from collections import Counter
from io import BytesIO
import itertools
import math
import numpy as np
from PIL import Image
import pytest
import torch
from research import audit_ilm_pairs as audit
from research import emit_ilm_pairs as emit


@pytest.mark.parametrize("n,seed", [(1, 0), (19, 1), (11, 3), (86, 12), (8271, 722)])
def test_exact_recount(n, seed):
    rng = np.random.default_rng(seed)
    lines = rng.integers(0, 2, n, dtype=np.int32).cumsum() // 4
    lines -= lines[0]
    starts, ok = audit.partition(lines)
    x = rng.standard_normal((1, 4, 2, len(ok)), dtype=np.float32)
    if seed == 3:
        x.fill(0)
    x[..., ~ok] = -np.inf
    wire = BytesIO()
    emit.save_array(wire, x)
    wire.seek(0)
    values = emit.get_array(wire, x.shape)
    assert np.array_equal(x, values)
    ans = {
        k: emit.solutions(torch.from_numpy(x), torch.from_numpy(lines)[None], k == "grouped")
        for k in audit.data.MODES
    }
    all_counts = Counter()
    errors = Counter()
    for i, z in enumerate(values[0]):
        responses = {k: v[i] for k, v in ans.items()}
        audit.best(z, starts, lines, ok, responses, all_counts, errors)
        if n <= 20:
            for k, r in responses.items():

                def row(i):
                    return np.searchsorted(starts, i, side="right") - 1

                def score(pair):
                    a, b = pair
                    return (
                        float(z[0, a])
                        + float(z[1, b])
                        + (math.log(r["factor"]) if row(a) == row(b) else 0)
                    )

                legal = np.flatnonzero(ok)
                brute = max(itertools.product(legal, repeat=2), key=score)
                assert list(map(lambda j: -2 if j == n * 32 else int(j), brute)) == r["positions"]
    assert all_counts["solutions"] == 8
    assert all_counts["finite"] == 8 * ok.sum()
    ans["grouped"][0]["joint"] += 0.25
    with pytest.raises(ValueError):
        audit.best(x[0, 0], starts, lines, ok, {k: v[0] for k, v in ans.items()}, all_counts, errors)


def test_pixel_and_absence(tmp_path, monkeypatch):
    monkeypatch.setattr(emit, "OUTPUT", tmp_path)
    (tmp_path / "pixels").mkdir()
    page = Image.fromarray(np.random.default_rng(50).integers(0, 256, (101, 138, 4), np.uint8))
    boxes = np.array([[1, 1, 30, 32], [32, 1, 65, 32], [66, 2, 83, 30], [10, 40, 56, 86]])
    taken = {}
    addresses = {0, 1, 33, 96}
    for j in addresses:
        emit.render(page, boxes, j, taken)
    assert emit.render(page, boxes, -2, taken) is None
    counts = Counter()
    lines = [0, 0, 0, 1]
    audit.output_pixels(addresses, taken, page, boxes, lines, counts)
    assert counts["intervals"] == 4 and counts["original_ink"] == 6
    next((tmp_path / "pixels").iterdir()).write_bytes(b"damaged")
    with pytest.raises(ValueError):
        audit.output_pixels(addresses, taken, page, boxes, lines, counts)


def test_one_call_per_repeated_prompt():
    info = [dict(query=k) for k in "abcaedddcf"]
    assert list(emit.batches(info, 14000)) == [[0, 1], [2, 4], [5, 9]]
    assert list(emit.batches(info, 40000)) == [[0], [1], [2], [4], [5], [9]]
