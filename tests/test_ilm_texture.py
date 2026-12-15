"""Unlabelled synthetic swaths. No dictionary, references or page metadata."""

from __future__ import annotations
import json
import subprocess
import numpy as np
import pytest
from PIL import Image

from radial.ilm import texture, spacing
from radial.stream_folio import Folio, Glyph


def ask(m, pitch=999, strength=0.6):
    js = (
        texture.HOOK.read_text()
        + r"""
const mask=require('node:fs').readFileSync(0);
const [w,h,pitch,strength]=process.argv.slice(1).map(Number);
const page={w,h,mask};
const control={v:false,high:h,pitch,strength,tilt:0};
const diagnosis={};
const chosen=LineTexture.decide(page,control,control,{v:true,high:w,tilt:.001},diagnosis);
process.stdout.write(JSON.stringify({chosen,diagnosis}));
"""
    )
    h, w = m.shape
    p = subprocess.run(
        ["node", "-e", js, str(w), str(h), str(pitch), str(strength)],
        input=m.astype(np.uint8).tobytes(),
        check=True,
        timeout=10,
        stdout=subprocess.PIPE,
    )
    return json.loads(p.stdout)


def draw(period):
    gen = np.random.default_rng(761)
    y, x = np.indices((24 * period, 447))
    local = (y + ((x > 220) * 5)) % period
    return (local < period * 0.43) & (gen.uniform(size=x.shape) < 0.44)


@pytest.mark.parametrize("period", [13, 24, 35])
@pytest.mark.parametrize("vertical", [True, False])
def test_orthogonal(period, vertical):
    mask = draw(period)
    if vertical:
        mask = mask.T
    out = ask(mask)
    state = out["diagnosis"]
    assert state["changed"] and state["test"]["swaths"] == 8
    assert out["chosen"]["v"] == vertical and out["chosen"]["pitch"] == period
    # Independent swath response check at the proposed period.
    x = mask.T if vertical else mask
    width = x.shape[1]
    f = np.arange(width) * 8 // width
    profile = np.stack([np.sqrt(np.minimum(0.5, x[:, f == i].mean(1))) for i in range(8)])
    use = max(1, len(x) // 1000)

    def blur(w):
        return np.stack([np.convolve(v, np.full(2 * w + 1, 1 / (2 * w + 1)), "same") for v in profile])

    d = blur(use) - blur(use * 6)

    def recover(k):
        return ((d[:, k:] * d[:, :-k]).sum(1) / (d**2).sum(1)).mean()

    assert state["test"]["peak"] == pytest.approx(recover(period), abs=2e-12)
    assert state["test"]["opposite"] == pytest.approx(recover((period + 1) // 2), abs=2e-12)
    assert state["test"]["echo"] == pytest.approx(
        max(recover(2 * period + j) for j in range(-2, 3)), abs=2e-12
    )


def test_raw_guards():
    m = draw(24)
    assert ask(m, 24, 0.31)["diagnosis"]["changed"]
    assert not ask(m, 24, 0.32)["diagnosis"]["unreliable"]
    assert not ask(m[:, :95])["diagnosis"]["changed"]
    noise = np.random.default_rng(17).random(m.shape) < 0.3
    assert not ask(noise)["diagnosis"]["changed"]
    m[:, 160:] = False
    assert not ask(m)["diagnosis"]["changed"]
    y, x = np.indices((320, 320))
    ambiguous = (x % 16 < 6) & (y % 16 < 6)
    assert not ask(ambiguous)["diagnosis"]["changed"]


def test_unmodified_path_and_carrier():
    raw = Folio((Glyph(4, 3, bytes(range(48))),))
    camera = texture.DenseInput()
    assert camera.stream(raw.framed()).visual == raw
    assert camera.stream("a").visual == spacing.SpacedInput().stream("a").visual
    with pytest.raises(ValueError):
        camera.inspect(raw.framed())
    with pytest.raises(ValueError):
        texture.analyze(Image.new("L", (200, 210)))
    small = Image.fromarray(np.where(draw(24)[:90, :], 0, 255).astype(np.uint8)).convert("RGBA")
    report = camera.inspect(small)
    assert not report.decision["changed"]
    assert report.layout.bands == spacing.analyze(small).layout.bands
    assert texture.analyze(small, only_changed=True).layout is None
    assert report.layout.stream().visual == camera.stream(small).visual
