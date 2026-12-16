"""Original physical keys, off-atlas images and adversarial approximate neighbours."""

from pathlib import Path
import json
import subprocess

import numpy as np
import torch

from equisymbol.relations import encoder
from radial import build_recheck as optical
from radial.ilm.impressions import mask
from radial.stream_folio import Glyph


def images():
    rng = np.random.default_rng(223814)
    for w, h in [
        (1, 1),
        (1, 38),
        (31, 1),
        (14, 22),
        (32, 32),
        (23, 49),
        (178, 71),
        (90, 123),
        (4096, 7),
        (5, 4096),
    ]:
        raw = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
        for opacity in (None, 0, 255):
            if opacity is not None:
                raw[:, :, 3] = opacity
            yield Glyph(w, h, raw.tobytes())
    for difference in (0, 7, 8, 128, 255):
        raw = np.full((37, 31, 4), 255, dtype=np.uint8)
        raw[2:-1, 7:15, :3] -= difference
        yield Glyph(31, 37, raw.tobytes())
    # An asymmetric drawing with an unassigned shape and a reversed version.
    raw = np.full((128, 128, 4), 255, dtype=np.uint8)
    for j in range(12, 106):
        raw[j, j // 2 : j // 2 + 6, :3] = 25
        raw[45:52, j, :3] = 0
    raw[23:106, 78:81, :3] = 46
    yield Glyph(128, 128, raw.tobytes())
    raw[:, :, :3] = 255 - raw[:, :, :3]
    yield Glyph(128, 128, raw.tobytes())


def test_recheck(tmp_path):
    for diagnostic in (False, True):
        state = optical.runtime(verify=diagnostic)
        (tmp_path / ("diagnostic" if diagnostic else "client")).write_bytes(state["wasm"])
        if diagnostic:
            assert (tmp_path / "weights").read_bytes() == state["weights"]
        else:
            (tmp_path / "weights").write_bytes(state["weights"])
    atlas = optical.web.inventory()["atlas"][: 129 * 256]
    rng = np.random.default_rng(5291)
    one = rng.bytes(256)
    atlas += one * 2
    n = len(atlas) // 256
    (tmp_path / "atlas").write_bytes(atlas)
    levels = np.unpackbits(np.frombuffer(atlas, dtype=np.uint8)).reshape(-1, 1024, 2) @ np.array(
        [170, 85], dtype=np.uint8
    )
    keys = []
    for level in levels:
        px = np.repeat(level[:, None], 4, axis=1)
        px[:, 3] = 255
        keys.append(mask(Glyph(32, 32, px.tobytes())))
    probes = []
    expected = []
    for i, g in enumerate(images()):
        name = f"crop-{i}"
        sample = mask(g)
        (tmp_path / name).write_bytes(g.rgba)
        probes.append([name, g.width, g.height, sample is None])
        expected.append(sample)
    (tmp_path / "settings.json").write_text(json.dumps(dict(n=n, images=probes)))
    subprocess.run(["node", Path(__file__).with_name("recheck.cjs"), tmp_path], check=True, timeout=60)
    assert (tmp_path / "reference").read_bytes() == b"".join(keys)
    given = np.fromfile(tmp_path / "masks", dtype=np.uint8).reshape(-1, 1024)
    for j, ref in enumerate(expected):
        assert given[j].tobytes() == (ref or bytes(1024)), probes[j]
    raw = b"".join(keys + [v for v in expected if v is not None])
    samples = (
        torch.tensor(np.frombuffer(raw, dtype=np.uint8).reshape(-1, 32, 32), dtype=torch.float32) / 255
    )
    with torch.inference_mode():
        correct = encoder()(samples).numpy()
    result = np.frombuffer(
        (tmp_path / "full").read_bytes() + (tmp_path / "vectors").read_bytes(), dtype="<f4"
    ).reshape(-1, 64)
    np.testing.assert_allclose(result, correct, rtol=0, atol=3e-6)
