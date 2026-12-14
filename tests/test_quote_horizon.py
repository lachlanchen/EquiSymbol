"""Test transport splits without requiring a trained reader or a camera."""

import json
from types import SimpleNamespace
import numpy as np

from radial import quote_horizon as cli
from radial.stream_horizon import solve
from radial.stream_horizon_reader import draw
from radial.glyph_input import GlyphInput


def test_output_boundary(tmp_path, monkeypatch):
    class PickLong:
        reader = SimpleNamespace(
            layer=SimpleNamespace(dimensions=lambda: {}), sensor=SimpleNamespace(digest="test")
        )

        def predict(self, q, p, *, exhaust):
            f = np.zeros((len(p), 66))
            f[2, 0] = 80
            f[-2, 1] = 80
            return draw(p, solve(f, np.zeros(96)))

    monkeypatch.setattr(cli.Horizon, "load", lambda *a, **kw: PickLong())
    s = "ab" + "text " * 821 + "x"
    src = tmp_path / "source.txt"
    src.write_text(s)
    target = tmp_path / "return"
    opts = cli.arguments(
        ["--fit", "x", "--question", "when", "--source-file", str(src), "--output", str(target)]
    )[1]
    result = cli.run(opts)
    assert result["reading"]["text"] == s[2:-1]
    r = json.loads((target / "selection.json").read_bytes())
    assert r["end"] - r["begin"] == len(r["addresses"]) == len(s) - 3
    assert len(r["segments"]) == 5
    layer = GlyphInput()
    parts = [("--stream", str(target / (info["prefix"] + ".html"))) for info in r["segments"]]
    assert cli.assemble(layer, parts).fingerprint == result["visual"]
