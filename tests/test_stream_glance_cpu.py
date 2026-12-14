"""Geometry and end-to-end parity on generated weights. No scored inputs."""

from base64 import b64encode
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file
import torch

from radial import quote_glance_cpu as cli
from radial import stream_glance_cpu as native
from radial.stream_glance_reader import Reader, Selector
from radial.stream_folio import Glyph, Folio
from radial.stream_thumbnail import slow


def available():
    if platform.system() != "Linux" or platform.machine() != "x86_64" or not shutil.which("g++"):
        return False
    return "avx2" in Path("/proc/cpuinfo").read_text()


pytestmark = pytest.mark.skipif(not available(), reason="optional Linux AVX2 serving path")


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(724)
    rep = Reader(Selector("shift").eval().requires_grad_(False))
    state = {k: v.numpy() for k, v in rep.layer.state_dict().items()}
    lib = native.native()
    return rep, native.Reader(state, lib=lib), state


def random_cells():
    rng = np.random.default_rng(327)
    return [
        Glyph(w, h, rng.bytes(w * h * 4))
        for w, h in [
            (1, 1),
            (11, 29),
            (32, 32),
            (82, 114),
            (1, 8),
            (133, 24),
            (40, 40),
            (128, 128),
            (3, 129),
        ]
    ] + [Glyph(32, 32, rng.bytes(4096)) for _ in range(140)]


def test_camera(models):
    _, small, _ = models
    g = random_cells()
    assert np.array_equal(native.planes(small.library, g), np.stack([slow(x) for x in g]))


@pytest.mark.parametrize(
    "length,qsize",
    [
        (2, 1),
        (3, 1),
        (4, 2),
        (5, 2),
        (6, 3),
        (7, 2),
        (8, 5),
        (9, 6),
        (10, 9),
        (29, 17),
        (45, 28),
        (119, 7),
        (129, 16),
        (193, 17),
        (200, 33),
        (304, 106),
        (711, 89),
        (956, 17),
        (957, 498),
        (958, 5),
        (959, 911),
        (960, 958),
        (960, 5),
    ],
)
def test_logits(models, length, qsize):
    eager, fast, _ = models
    rng = np.random.default_rng(length)
    bank = random_cells()
    order = rng.integers(0, len(bank), length)
    q = Folio(tuple(bank[i] for i in order[:qsize]))
    p = Folio(tuple(bank[i] for i in order[qsize:]))
    cache = fast.page(p)
    f = fast.observe(q, p)
    s = eager.observe([(q, p)])
    assert np.array_equal(s.bank.numpy()[1:], f.pictures)
    assert np.array_equal(s.page.layout.numpy()[0].astype("f") / 255, f.margins)
    assert np.array_equal(s.page.source.numpy()[0] - 1, f.index)
    expected = eager.layer(s.page, s.bank)[0, qsize * 96 :].reshape(-1, 96).numpy()
    got = fast.logits(f)
    assert np.array_equal(np.isneginf(got), np.isneginf(expected))
    np.testing.assert_allclose(got, expected, rtol=0, atol=3.0e-6)
    a = fast.select(q, p, cache)
    b = eager.select(q, p)
    assert a.coordinate == b.coordinate and a.pictures == b.pictures
    assert abs(a.probability - b.probability) < 1.0e-5
    picked = Folio(tuple(replace(g, text="甲") for g in p.cells))
    assert fast.select(q, picked) == a
    assert a.pictures == p.take(range(a.start, a.stop))


def test_illegal_observation(models):
    _, m, state = models
    g = random_cells()
    a = Folio(tuple(g[:3]))
    b = Folio(tuple(g[2:]))
    x = m.observe(a, b)
    for field in [
        x._replace(index=x.index[::2]),
        x._replace(margins=x.margins.astype("d")),
        x._replace(query=-1),
        x._replace(index=x.index + 1000),
    ]:
        with pytest.raises(ValueError):
            m.logits(field)
    with pytest.raises(ValueError):
        m.observe(a, Folio((g[0],) * 958))
    with pytest.raises(ValueError):
        native.packed(state | {"extra": np.zeros(5, dtype="f")})


def test_byte_boundaries():
    from radial.stream_shaping import Shaper

    printed = Shaper()("朝日")
    i, j = printed.locate(1, 2)
    answer = SimpleNamespace(pictures=printed.cells.take([i]), start=i, stop=j)
    result = cli.project(answer, printed, [(0, 4), (4, 6)])
    assert result["text"] == "日"
    assert result["tokens"] == [{"index": 0, "bounds": [3, 4]}, {"index": 1, "bounds": [0, 2]}]


def test_independent_bin(models, tmp_path):
    _, m, state = models
    dest = tmp_path / native.FOLDER
    dest.mkdir(parents=True)
    model = tmp_path / "test.safetensors"
    save_file(state, model)
    record = dict(
        arm="shift",
        stage="find",
        steps=13575,
        total=13575,
        file=model.name,
        weights=native.digest(model),
        parameters=native.PARAMETERS,
    )
    receipt = dest / "find-shift.json"
    receipt.write_text(json.dumps(record))
    lib = tmp_path / "module.so"
    digest = native.build(lib)
    args = [
        sys.executable,
        "-m",
        "radial.quote_glance_cpu",
        "--kernel",
        str(lib),
        digest,
        "--root",
        str(tmp_path),
        "--fit",
        native.digest(receipt),
    ]
    src = tmp_path / "page.json"
    text = "字有古今異體。"
    src.write_text(json.dumps([b64encode(bytes([v])).decode() for v in text.encode()]))

    def call(words, name):
        folder = tmp_path / name
        r = subprocess.run(
            [*args, *words, "--output", str(folder)], capture_output=True, text=True, timeout=20
        )
        assert r.returncode == 0, r.stderr
        info = json.loads(r.stdout)
        assert info["files"] == {
            k: sha256((folder / k).read_bytes()).hexdigest()
            for k in ("answer.png", "answer.html", "answer.edge")
        }
        assert not info["torch_imported"]
        return info

    first = call(["--question", "何字", "--source-bytes", str(src)], "first")
    assert first["projection"]["text"] in text and first["projection"]["tokens"]
    second = call(
        [
            "--question-sheet",
            str(tmp_path / "first/answer.html"),
            "--source-frame",
            str(tmp_path / "first/answer.png"),
        ],
        "second",
    )
    assert second["question"] == second["source"] == first["answer"]
    assert second["projection"] is None
    with pytest.raises(ValueError):
        native.Library(lib, "0" * 64)
