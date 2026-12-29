"""Original site coordinates, unknown drawings, separators and damaged answers."""

from types import SimpleNamespace
import pytest
from PIL import Image
import torch
from research.reading_refocus import write
from equisymbol import printed_answer as paper
from equisymbol.ink_span import camera
from equisymbol import leaf


def fixture(monkeypatch, missing=False, limit=False):
    eye = object()

    def scan(net, image, mode):
        assert net.optical is eye
        if mode:
            sites = [] if missing else [(0, 0, 7, 8), (7, 0, 20, 8), (20, 0, 42, 8)]
        else:
            sites = [(0, 0, 1, 1)] * (129 if limit else 1)
        return camera.Sequence(sites, torch.arange(len(sites)), None, None)

    def decide(a, b):
        assert list(a) == [0, 1, 2] and list(b) == [0]
        return 1, 3, 1.25

    monkeypatch.setattr(paper.camera_intervals, "scan", scan)
    net = SimpleNamespace(
        optical=eye, language=SimpleNamespace(directions=torch.zeros(1), passage=decide)
    )
    desk = SimpleNamespace(reader=SimpleNamespace(model=net), adaptive=net)
    im = Image.new("RGB", (42, 8), "white")
    im.putpixel((16, 7), (0, 7, 12))
    im.putpixel((33, 0), (211, 9, 204))
    return desk, im


def test_picture(monkeypatch):
    desk, page = fixture(monkeypatch)
    row = paper.extract(desk, leaf.png(page), "图中有什么？")
    assert row.adaptive == (True, False)
    assert row.model > 0 and row.frame > 0 and row.delivery > 0
    a = row.answer
    assert a.status == "complete" and a.span == (1, 3)
    assert row.boxes == [(7, 0, 20, 8), (20, 0, 42, 8)]
    leaf.check_answer(page, row.boxes, a.png, a.eqg, a.places)
    page.putpixel((33, 0), (211, 9, 203))
    with pytest.raises(ArithmeticError):
        leaf.check_answer(page, row.boxes, a.png, a.eqg, a.places)


@pytest.mark.parametrize(
    "missing,limit,status",
    [(True, False, "no_passage"), (False, True, "question_limit")],
)
def test_no_fabricated_reply(monkeypatch, missing, limit, status):
    desk, page = fixture(monkeypatch, missing, limit)
    z = paper.extract(desk, leaf.png(page), "图中有什么？")
    assert z.answer.status == status and not z.boxes and z.answer.png is None
    assert z.answer.eqg is None and z.answer.span is None


def test_adaptive_desk(monkeypatch):
    desk, page = fixture(monkeypatch)
    desk.adaptive = None
    with pytest.raises(ValueError, match="adapter"):
        paper.extract(desk, leaf.png(page), "图中有什么？")


def test_rotation():
    assert len(write.ALL) == 7
    assert set(write.ALL) == set(write.cycle(i)[0] for i in range(7))
    assert all(set(write.cycle(i)) == set(write.ALL) for i in range(576))


def test_paired_four_and_speed():
    from research.reading_refocus import grade, review

    measurements = {}
    for arm in (*write.ALL, "ink"):
        for form in ("grid", "serif", "jpeg"):
            if arm == "ink" and form == "grid":
                continue
            seq = []
            for j in range(192):
                ok = form == "grid" or arm.startswith("focus") or j % 4 < 2
                seq.append(
                    dict(
                        article=j // 2,
                        question=j,
                        hit=int(ok),
                        seconds=200 if arm == "ink" else 0.9,
                        frame=0.1,
                    )
                )
            measurements[arm + "/" + form] = seq
    four, paired = grade.compare(measurements)
    assert four["focus1"] == 96 and four["ink"] == 48
    results = grade.decision(paired)
    assert results["offer"] and results["hundred"] and results["mechanism"]
    hits, times = grade.matrix(measurements)
    assert (
        review.statistics(
            dict(seed=512243, paired=paired, decision=results), hits, times
        )
        > 60
    )
    paired["first"]["values"]["grid"]["interval"][0] = -0.03
    paired["aligned"]["values"]["four"]["interval"][0] = 0.0
    paired["hundred"]["values"]["jpeg"]["times"]["interval"][0] = 100.0
    results = grade.decision(paired)
    assert not results["offer"] and not results["mechanism"] and not results["hundred"]


def test_fail_closed_pixels(monkeypatch):
    from research.reading_refocus import seal

    desk, page = fixture(monkeypatch)
    row = paper.extract(desk, leaf.png(page), "图中有什么？")
    product = row.answer
    files = {"answer.png": product.png, "answer.eqg": product.eqg}
    details = dict(
        frame=row.frame,
        seconds=row.model + row.delivery,
        model=row.model,
        delivery=row.delivery,
        hashes=dict.fromkeys(files),
        source=product.passage,
        complete=True,
        interval=product.span,
        boxes=row.boxes,
        answer_boxes=product.places,
        stop="complete",
        status="complete",
    )
    assert seal.valid(page, details, files) == 2
    with pytest.raises(AssertionError):
        seal.valid(page, dict(details, interval=[0, 2]), files)
    page.putpixel((17, 1), (0, 0, 0))
    with pytest.raises(AssertionError):
        seal.valid(page, details, files)
