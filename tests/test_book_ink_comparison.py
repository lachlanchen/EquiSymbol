"""No benchmark material needed. The renderer and weights are the release ones."""

from io import BytesIO
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import pytest

from radial.stream_folio import Folio, Glyph
from radial import stream_scroll as law
from research import check_book_numerics as check


def sample():
    bank = []
    for i in range(17):
        image = Image.new("RGBA", (27, 27), "white")
        pen = ImageDraw.Draw(image)
        pen.line((2, i, 26 - i, 19), fill="black", width=3)
        image.putpixel((i, 21), (i, 50, 80, 0))
        bank.append(Glyph.from_image(image))
    return tuple(bank)


def test_real_anonymous_scores_and_changed_pixels():
    node = shutil.which("node")
    if (
        node is None
        or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 20
    ):
        pytest.skip("requires modern Node (20+)")
    assert Path("docs/reader.html").is_file()
    ink = sample()
    q = Folio(ink[:9])
    with check.worker() as (call, params):
        assert params == "0d8021720e28c729fa1eb3eef8f7ade0a33f1a41065863456f7c44089701395f"
        for n in (1, 94, 951, 952, 1615):
            page = (ink * 100)[:n]
            response = call(q, page)
            out = check.verify(q, page, response)
            assert out["candidates"] == law.legal(n)
            assert (n > 951) == (out["windows"] > 1)
        # Exercise the archive path and a controlled logit change without
        # assuming different logits must change the winning address.
        _, packet, _, drawing, bands = response
        raw_file = BytesIO()
        self = check.run.Tape(raw_file, (len(q), n))
        for (a, _), values in zip(law.windows(len(q), n), bands, strict=True):
            adjusted = values.copy()
            adjusted[0, 0] += 1e-3
            self("window", a, adjusted)
        self("global", 0, np.where(law.mask(n), 0.0, -np.inf).astype(np.float32))
        blocks = self.finish()
        rows = [
            np.frombuffer(raw_file.getvalue()[v["offset"] : v["offset"] + v["bytes"]], "<f4").reshape(
                v["n"], 96
            )
            for v in blocks[:-1]
        ]
        pred, _ = law.combine(len(q), n, rows, arms=("aligned",))
        winner = pred["aligned"]
        answer = winner.address.cells(page)
        info = type(
            "Reply",
            (),
            {
                "packet": winner.address.pack(),
                "left": winner.address.left,
                "visual": answer,
                "score": winner.score,
            },
        )
        archive = BytesIO()
        with ZipFile(archive, "w") as z:
            ref = check.run.answer(info, page, z, set())
        with ZipFile(archive, "r") as z:
            got = check.compare(
                q, page, lambda *_: response, dict(arms=dict(aligned=ref), logits=blocks), raw_file, z
            )
            assert 0 < got["max_logit_delta"] < 0.002
            assert (got["packet_identical"], got["rgba_identical"]) == (
                winner.address.pack() == packet,
                drawing == answer,
            )
            blocks[0]["sha"] = sha256(b"changed").hexdigest()
            with pytest.raises(AssertionError):
                check.compare(
                    q,
                    page,
                    lambda *_: response,
                    dict(arms=dict(aligned=ref), logits=blocks),
                    raw_file,
                    z,
                )


def test_length_shortfall_stays_in_denominator():
    stats = check.stats([{"eligible": False}] * 2)
    assert stats["requested"] == 2 and stats["eligible"] == 0 and stats["length_excluded"] == 2
    assert stats["max_reduction_delta"] is None
