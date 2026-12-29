"""Simulated detector, genuine glyph protocol and source pixel closure."""

from copy import deepcopy
from zipfile import ZipFile
import numpy as np
from PIL import Image
import pytest
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from equisymbol.visible_reply import Carrier
from equisymbol.document_eye import retina, observe
from research.reading_trace import freeze as f, study as t, grade, recount
from research.reading_glance.study import c, e, z


def test_private_chain(tmp_path, monkeypatch):
    monkeypatch.setattr(z, "W", tmp_path)
    rng = np.random.default_rng(37)
    page = Image.fromarray(rng.integers(0, 256, (26, 80, 3), dtype="u1"))
    coords = np.array(
        [[10, 10, 18, 12], [29, 12, 18, 12], [54, 12, 18, 12]], np.float32
    )
    frames = retina.frames(coords, page.size)
    glyphs = [page.crop(tuple(x)) for x in frames]
    units = [dict(index=0, size=list(page.size), binary=b"X" * 128)]
    with ZipFile(tmp_path / e.BANK, "w") as bank, ZipFile(
        tmp_path / e.SCORES, "w"
    ) as post:
        stored = dict(
            mark=observe.sharp([0, 1, 0]),
            ask=observe.sharp([1]),
            coords=coords,
            frames=frames,
            readback=np.array([0, 1, 0]),
            rgb=np.frombuffer(b"".join(im.tobytes() for im in glyphs), "u1"),
        )
        h = e.store(bank, 0, stored)
        k = e.store(
            post,
            0,
            {
                "predict_normal": np.array([[0.99], [0.9], [0.001]]),
                "predict_other_q": np.array([[0.001], [0.01], [0.998]]),
            },
        )
    compact = dict(files={name: c.sha(tmp_path / name) for name in (e.BANK, e.SCORES)})
    native = [dict(bank=h, scores=k)]
    row = dict(source="test", question="formed", arms={})
    buf = tmp_path / "input.zip"
    out = tmp_path / "saved.zip"
    with ZipFile(buf, "w") as archive:
        for key in t.WRITERS:
            ink = Folio.typed("甲乙", lexicon().alphabet.spelling.tiles)
            data = Carrier.make(lexicon(), ink).payload
            archive.writestr(f"0/{key}/written.eqg", data)
            row["arms"][key] = dict(
                files={"written.eqg": c.digest(data)}, answer={"valid": True}
            )
    with ZipFile(buf) as inp, ZipFile(out, "w") as album:
        (sample,) = f.collect([row], units, compact, native, ["甲", "乙"], inp, album)
    sample = c.orjson.loads(c.orjson.dumps(sample))
    assert sample["same"] and sample["chosen"] == "wide"
    grade.validate(sample, native[0], stored)
    first = sample["writers"]["wide"]["normal"]
    assert first["sites"] == [0, 1]
    source = Folio(tuple(Glyph.from_image(im) for im in glyphs[:2]))
    with ZipFile(out) as archive:
        assert f.check_packet(archive, "0/wide/normal/", first, source) == 2
        with pytest.raises(ArithmeticError):
            f.check_packet(archive, "0/wide/normal/", first, source.take([1, 0]))
    first["rectangles"][1][0] += 1
    with pytest.raises(AssertionError):
        grade.validate(sample, native[0], stored)


def test_address_and_answer_are_separate():
    def row(i):
        q = int(i % 3 == 0)
        addr = {"grid": dict(hits=0, sites=1, address=0, full=0, missing=0, returned=1)}
        for writer in t.WRITERS:
            for way in t.WAYS:
                a = way == "normal"
                addr[writer + "/" + way] = dict(
                    hits=int(a),
                    sites=1,
                    address=float(a),
                    full=1,
                    missing=0,
                    returned=1,
                )
        replies = {
            k: dict(
                stopped=True, status="stop", normalized=q, seconds=0.01, lcs=q * 0.9
            )
            for k in ("chosen", *t.WRITERS)
        }
        return dict(
            positive=1,
            addresses=addr,
            replies=replies,
            chosen="wide",
            agree=True,
            same=True,
        )

    cases = [row(i) for i in range(48)]
    report = grade.summarize(cases)
    assert report["decision"] == dict(address_gain=True, replace_wide=False)
    assert report["shared_misses"]["same_and_both_full"] == 32
    assert recount.independent(cases, report)["paired"] == 10
    bad = deepcopy(report)
    bad["paired_address"]["guided"]["grid"]["limits"][1] = 0
    with pytest.raises(AssertionError):
        recount.independent(cases, bad)
