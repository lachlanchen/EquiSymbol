"""No held inputs. Test what the fixed counterfactual comparison actually changes."""

import random
import numpy as np
import pytest
import torch
from research.absent_point import fit, grade, prepare, reserve
from research.absent_point.study import p
from research.point_and_read import render
from equisymbol.visual_dialogue import ink


def test_same_visible_gradient_and_no_hidden_control_gradient():
    x = torch.linspace(-1.0, 0.5, 6 * 256 * 3).view(6, 256, 3).requires_grad_()
    uv = torch.tensor([[[30, 16], [43, 17]], [[33, 13], [41, 21]]], dtype=torch.float32)
    loss, v, extra = fit.locations(x, uv, 0)
    grad = torch.autograd.grad(loss, x)[0]
    loss2, v2, extra2 = fit.locations(x, uv, 1)
    grad2 = torch.autograd.grad(loss2, x)[0]
    assert torch.equal(extra, extra2) and torch.equal(v, v2)
    assert loss == v and torch.equal(loss2, v + extra / 2)
    assert torch.equal(grad[[0, 1, 3, 4]], grad2[[0, 1, 3, 4]])
    assert not grad[2::3].count_nonzero()
    assert (grad2[2::3, -1, 0] < 0).all()
    assert (grad2[2::3, :-1, 0] > 0).all()
    assert not grad2[2::3, :-1, 1:].count_nonzero()
    assert grad2[2::3, -1, 1:].count_nonzero() == 4


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_fixed_frames_hide_subject_but_leave_words(lang):
    for i in range(12):
        stem = reserve.wording(lang, i, list(p.volume.STAGES)[:2])
        a = reserve.emit(stem, "海", 1 + i % 6, True)
        b = reserve.emit(stem, "天", 1 + i % 6, True)
        assert a[2]["erased"] == b[2]["erased"]
        assert a[2]["standard"] != b[2]["standard"]
        assert a[2]["serif"] != b[2]["serif"]
        for photo in a[2].values():
            plane = p.m.unroll(ink.photo(photo))
            assert plane.focus(2044, 16) is None


@pytest.mark.parametrize("damage", range(7))
def test_new_generator(damage):
    rng = random.Random(damage)
    for i in range(6):
        lang = ("en", "zh")[i % 2]
        stem = prepare.sentence(rng, lang, rng.sample(sorted(p.volume.STAGES), i % 4))
        assert stem.count(render.MARK) == 1
        xs, coords = prepare.photos(
            stem, rng.sample("天空海鳥古金", 2), i % 3 == 1, 642, damage
        )
        assert xs.shape == (3, 32, 2048) and np.asarray(coords).shape == (2, 2)
        assert len({z.tobytes() for z in xs}) == 3


def test_pair_weighting_and_effect():
    # Treat each erased pair in the two actual orders as one two-entry unit.
    ix = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
    result = grade.contrast([1, 1, 0, 1], [0, 1, 1, 0], 2, ix)
    assert result == dict(
        gains=2, losses=1, delta=0.25, interval=pytest.approx([0.01875, 0.48125])
    )


def test_rejection_mass_does_not_require_a_threshold_change():
    assert p.m.centre(255) == 2044
    assert not p.m.certified(0.5, 1.0)
    assert p.m.certified(0.501, 1.0)


def test_pair_reconstruction_and_equal_erased_copies():
    from research.absent_point import recount

    rows = []
    observations = {}
    names = ("previous", "control", "absence")
    for i in range(4):
        for side in ("standard", "serif", "erased"):
            for order in ("first", "second", "absent"):
                if order == "absent" and side == "erased":
                    continue
                arms = {}
                for name in names:
                    pose = side != "erased" and order != "absent"
                    hit = side != "erased" and (
                        name != "control" or order == "absent" or i != 0
                    )
                    issued = pose or (side == "erased" and name == "control")
                    arms[name] = dict(
                        head=None,
                        status="A",
                        first=0,
                        eqg=None,
                        cells=[],
                        hit=hit,
                        opened=hit,
                        stop="complete" if issued else "abstain",
                        issued=issued,
                        ordered=True,
                        margin_mode=False,
                        margin_empty=False,
                        margin_majority=False,
                        margin_mass=0.003,
                    )
                observations[i, side, order] = {
                    name: (v["hit"], v["issued"], False) for name, v in arms.items()
                }
                rows.append(
                    dict(
                        view=side,
                        direction=order,
                        group=i // 2,
                        family=i,
                        split="fresh",
                        style=i // 2,
                        source=f"{i//2}-{order}",
                        arms=arms,
                    )
                )
    seed = 20261230
    sample = np.random.default_rng(seed).integers(2, size=(10000, 2))
    scores = grade.tally(rows, names, sample)
    assert scores["comparisons"]["control"]["safe"]["gains"] == 4
    assert scores["arms"]["control"]["groups_four"] == 1
    assert recount.verify_rates(observations, scores, seed, True) == 8
    rows[-1]["arms"]["absence"]["issued"] = True
    rows[-1]["arms"]["absence"]["stop"] = "complete"
    with pytest.raises(AssertionError):
        grade.tally(rows, names, sample)


def test_triplet_upper_envelope():
    from research.absent_point.attention import check

    w = 1 / 3
    assert check(w, w, w) == pytest.approx((4 / 27, 0))
    for q, r, t in np.random.default_rng(31022).random((100, 3)):
        value, lower = check(q, r, t)
        assert value <= 4 / 27 + lower
    assert check(1.0, 0.0, 0.0) == (1.0, 2.0)


def test_round_trip_from_raw_camera(tmp_path, monkeypatch):
    from equisymbol import point_and_read, white_cuts
    from radial.stream_folio import png
    from research.absent_point import study, seal
    from research.absent_point.study import c

    monkeypatch.setattr(study, "W", tmp_path)
    reader = point_and_read.Quotes()
    for h in ("山", "水"):
        raw = png(
            ink.snapshot(f"请依次展示“{h}”的甲骨文和金文原图，再用中文简短说明区别。")
        )
        seen = []
        hook = reader.reader.net.register_forward_hook(
            lambda module, args, returned: seen.append(returned[1].detach())
        )
        ans = reader.ask(white_cuts.photograph(raw))
        hook.remove()
        folder = tmp_path / "previous" / h
        folder.parent.mkdir(exist_ok=True)
        ans.save(folder)
        logit = seen[0][0, :, 0].numpy().astype(np.float64)
        score = np.exp(logit - logit.max())
        row = dict(
            key=h,
            receipt=c.sha(folder / "reply.json"),
            margin_mode=(logit.argmax() == 255),
            margin_mass=score[-1] / score.sum(),
        )
        checked = seal.check("previous", row, raw, reader.book)
        assert checked["focus"]["order"]["captions"]
        assert checked["stop"] == "complete"


def test_paired_serif_advances_exact():
    # First word pair which varied by a pixel in the old corpus builder.
    frame = "书上的“○”有哪些原图？"
    subjects = ["贮", "茲"]
    widths = [ink.letter(x, True).width for x in subjects]
    assert widths == [28, 29]
    imgs, box = prepare.paired_print(frame, subjects, True, 642)
    inverse, box2 = prepare.paired_print(frame, subjects[::-1], True, 642)
    assert box == box2
    x, y, r, b = box
    for a, z, char, width in zip(imgs, inverse[::-1], subjects, widths):
        assert a.tobytes() == z.tobytes()
        mark = ink.letter(char, True)
        im = ink.shape(width, mark.height, mark.rgba)[0]
        assert a.crop((x, y, x + width, b)).tobytes() == im.tobytes()
        a.paste("white", box)
    assert imgs[0].tobytes() == imgs[1].tobytes()
    for serif in [True, False]:
        lines, loc = prepare.paired_print(frame, ["海", "天"], serif, 256)
        for line, h in zip(lines, "海天"):
            _, saved, addr = render.printed(frame, h, serif, 256)
            assert addr == loc and saved.tobytes() == line.tobytes()
