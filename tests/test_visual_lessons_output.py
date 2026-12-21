# ruff: noqa: F811
from statistics import mean
import pytest
from research.visual_lessons import study as s, fit, emit, seal
from research.visual_dialogue import common as c
from equisymbol import sightline_model as site
from equisymbol.visual_dialogue import shared_reader, reading, ink, layout, lesson
from test_shared_reader import loaded, page  # noqa:F401
from radial.stream_folio import png


def test_counts():
    cohort = {"chart": [None] * 960, "scene": [None] * 256}
    work = list(emit.plan(cohort))
    assert len(work) == s.ALL // emit.N and len(set(work)) == len(work)
    assert work[0] == ("original", "chart", "photograph", 0)
    assert work[-1] == ("power", "scene", "typed", 192)
    assert work[9664 // emit.N - 1] == ("continued", "scene", "typed", 192)
    assert all(x[3] % 64 == 0 for x in work)
    r = [
        dict(
            step=i,
            rate=lesson.rate(i, 7, fit.fit.Settings.peak),
            answers=16,
            actions=56,
            correct=24,
            distance=0.37,
            nll=1.94,
            norm=0.3,
        )
        for i in range(1, 8)
    ]
    assert fit.audit(r, 112, 7)["mean_nll"] == pytest.approx(mean(x["nll"] for x in r))
    with pytest.raises(AssertionError):
        fit.audit([r[0], r[0]], 112, 2)


def test_live_reader_all_three_roles(tmp_path, monkeypatch, loaded, page):
    monkeypatch.setattr(s, "W", tmp_path)
    (tmp_path / "output").mkdir()
    picture = page.picture()
    a = png(picture)
    altered = picture.copy()
    altered.putpixel((11, 12), (1, 2, 3))
    b = png(altered)
    pair = {c.digest(x): x for x in (a, b)}
    monkeypatch.setattr(emit.prepare, "picture", lambda r: pair[r["file"]])

    def record(i, data):
        q = "What?" if i == 0 else "Who?"
        shown = reading.take(q + shared_reader.SUFFIX)
        return dict(
            task="chart",
            index=i,
            question=q,
            donor=1 - i,
            identity=c.identity(q),
            printed=ink.visual_hash(shown.picture()),
            rgb=ink.visual_hash(ink.photo(data)),
            file=c.digest(data),
        )

    table = dict(chart=[record(i, x) for i, x in enumerate((a, b))], scene=[])
    seal.verify_inputs(table)
    stamp = dict(weights={"original": None})
    with site.armed(loaded) as app:
        # Tiny network. Substitute only page segmentation with an empty measured layer.
        old = app.inspect

        def inspect(x):
            if isinstance(x, bytes):
                return reading.take(layout.Page.take(ink.photo(x), ()))
            return old(x)

        monkeypatch.setattr(app, "inspect", inspect)
        for v in s.VIEWS:
            key = ("original", "chart", v, 0)
            rec = emit.write(app, key, table, stamp)
            assert rec["count"] == 2
            replay = list(seal.replay(table, key, rec, stamp, True))
            assert len(replay) == 2
            assert replay[0]["page"] == table["chart"][int(v == "exchanged")]["rgb"]
            assert replay[0]["typed"] == (v == "typed")
            with pytest.raises(ValueError):
                emit.verify(rec, key, table, dict(weights={}))
            (emit.part(key) / emit.PACKETS).write_bytes(b"truncated")
            with pytest.raises(ValueError):
                list(seal.replay(table, key, rec, stamp, True))
