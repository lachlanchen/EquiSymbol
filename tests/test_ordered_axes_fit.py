"""Numerical fixtures with no evaluation data or fitted weights."""

from io import BytesIO
import numpy as np
import torch
from research.ordered_axes import (
    fit,
    restore,
    grade,
    selection,
    seal,
    study,
    write,
    replay,
    recount,
)
from equisymbol.visual_dialogue import ordered_axes as a


def test_orders_and_pullback():
    rng = np.random.default_rng(191)
    x = rng.normal(size=(6, 2, 2, a.SIZE))
    y = torch.from_numpy(np.array([[1.0, 1.0], [-1.0, 1.0]] * 3))
    centre, scale, features = fit.observations(x)
    net = fit.network()
    loss, cost = fit.loss(net, features, y)
    (loss + 0.1 * cost).backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    f = BytesIO()
    fit.file(f, net, centre, scale)
    f.seek(0)
    with np.load(f, allow_pickle=False) as fd:
        model = a.Model(
            fd["centre"], fd["scale"], tuple(fd["v" + str(i)] for i in range(6))
        )
    original = fit.project(net(features)).detach().numpy()
    for i in range(len(x)):
        for j in range(2):
            assert np.allclose(
                model.predict(x[i, j]), original[i, j], atol=1e-12, rtol=0.0
            )
            assert np.allclose(
                restore.scalar(model, x[i, j]), original[i, j], atol=1e-12, rtol=0.0
            )
    assert torch.allclose(net(features.flip(2)), net(features).flip(2))


def test_both_views_in_either_face():
    for face in (True, False):
        a, b = fit.short(
            "井中映出了月亮和山石。",
            "月亮在什么地方？",
            np.random.default_rng(33),
            face,
        )
        assert a.width == b.width and a.tobytes() != b.tobytes()


def test_subject_equal_draws():
    assert (
        callable(replay.main)
        and callable(write.main)
        and callable(seal.main)
        and callable(recount.main)
    )
    assert set(study.SUBJECTS).isdisjoint(selection.previous.SUBJECTS)
    group = np.concatenate(
        [np.repeat(name, 40 + i) for i, name in enumerate(study.SUBJECTS)]
    )
    values = {
        f"{face}/{how}": (group == group[0]).astype(float) * (how == "automatic")
        for face in (*study.FACES, "grids")
        for how in study.VARIANTS
    }
    d, interaction = grade.paired(values, group)
    assert len(d) == 20 and d["grids/automatic-raw"]["ci"] == [0.125, 0.125]
    assert interaction["ci"] == [0.0, 0.0]
