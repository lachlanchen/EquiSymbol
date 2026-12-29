"""A photographed selection must retain the real source pixels at the returned sites."""

from collections import Counter
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pytest
from PIL import Image

from equisymbol.document_eye import connected
from research.reading_bonds import check, grade, seal, write as w


@pytest.mark.parametrize("broken", [False, True])
def test_complete_length_and_observed_path(broken):
    rng = np.random.default_rng(729)
    a = rng.uniform(size=(379, 16)).astype("f")
    a[0, -1] = 0
    a[1:, -1] *= 0.999
    a[4:6, 0] = [1.0, 0.0]
    law = connected.law(a, break_links=broken)
    action = law.choose()
    expected, score, drift = seal.full_decision(law)
    assert expected == action.sites.tolist() and action.reward == pytest.approx(
        score, abs=1e-10
    )
    assert drift < 1e-12
    for hit in (rng.integers(0, 2, len(a)).astype(bool), a[:, 0] < 0.0, a[:, 0] <= 1.0):
        assert check.conditional(a, hit, broken) == pytest.approx(
            -law.log_terms(hit).mean(), abs=1e-11
        )


def test_photo_packet():
    pixels = Image.fromarray(
        np.random.default_rng(793).integers(0, 256, (42, 130, 3), dtype="uint8")
    )
    feature = np.zeros((4, 13), np.float32)
    feature[:, 0] = np.arange(4)
    feature[:, 5] = 1.0
    src = w.Page(
        0,
        dict(
            frames=np.array([(i * 31, 3, i * 31 + 29, 38) for i in range(4)]),
            mark=feature,
            predict=feature[::-1].copy(),
        ),
        pixels,
        {},
    )
    labels = list("日乙四水")
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        a = w.material(0, "coupled", src, [1, 3], labels, archive)
        b = w.material(0, "mode", src, [], labels, archive)
    assert a["readings"] == dict(mark="乙水", predict="四日")
    with ZipFile(buf) as archive:
        log = Counter()
        seen = set()
        seal.board(0, "coupled", a, src, labels, archive, seen, log)
        seal.board(0, "mode", b, src, labels, archive, seen, log)
        assert log["replies"] == log["empty"] == 1 and log["marks"] == 2
        assert seen == set(archive.namelist())
        src.image.putpixel((45, 10), (7, 7, 7))
        with pytest.raises(AssertionError):
            seal.board(0, "coupled", a, src, labels, archive, set(), Counter())


def test_intervals_and_repeated_panels():
    def row(i):
        def test(k):
            correct = 1.0 if k == "coupled" or i == 0 else 0.0
            m = {v: correct for v in grade.METRICS}
            return dict(mark=m, predict=m, runs=1, complete=1, sites=1)

        return dict(grades={k: test(k) for k in w.MODES}, path_nats={})

    rows = [row(i) for i in range(11)]
    r = grade.compare(rows)
    assert check.intervals(r, rows) < 1e-11
    assert grade.tests(dict(screen=r, neighbors=r))["deploy"]
    r["mark"]["versus"]["broken"]["address"]["low"] = 0.0
    assert not grade.tests(dict(screen=r, neighbors=r))["decoding"]
    with pytest.raises(AssertionError):
        check.intervals(r, rows)
