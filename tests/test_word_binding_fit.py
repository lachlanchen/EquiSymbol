import numpy as np
import torch
from research.word_binding import fit, observe, study, source
from equisymbol.visual_dialogue import binding_eyes as eye


def test_labels():
    boxes = np.array([[0, 0, 4, 4], [6, 7, 10, 11], [5, 5, 11, 11]])
    k, b, v = observe.training_label(boxes, [5, 6, 10, 11], (12, 12))
    assert k == 2 and abs(b - 25 / 36) < 1e-7 and v.tolist() == [True, False, False]
    k, b, v = observe.training_label(boxes, [4, 4, 5, 5], (12, 12))
    assert k == 0 and b == 0 and v.all()


def test_real_picture_path():
    r = dict(question="Which company is at the top?")
    assert source.window_stats([r])["questions"] == 1
    p = source.picture(r)
    assert len(eye.windows(p)[1]) == r["windows"] and r["windows"] > 3
    assert study.PINS.items() <= study.bind().items()
    study.c.verify(study.PINS)


def test_steps():
    for n in (2, 63, 64, 65, 128, 11129):
        q = fit.schedule(n)
        assert fit.digest(q) == fit.digest(fit.schedule(n))
        assert len(q) == 16
        for epoch in q:
            assert min(map(len, epoch)) >= 2
            assert np.array_equal(np.sort(np.concatenate(epoch)), np.arange(n))
    assert abs(fit.rate(5, 100) - 0.0008) < 1.0e-12
    assert abs(fit.rate(100, 100) - 0.00004) < 1.0e-12


def test_smoke():
    arrays = observe.shapes(3, 2)
    arrays["slot"][:] = [0, 1, 1]
    arrays["count"][:] = [3, 2, 2]
    arrays["length"][:] = [1, 6, 2]
    arrays["index"][:] = [2, 0, 1]
    arrays["best"][:] = [0.5, 0.75, 0.1]
    arrays["visible"][0, 0] = True
    rng = np.random.default_rng(2)
    for k in ("scene", "question", "target"):
        arrays[k][:] = rng.standard_normal(arrays[k].shape) * 0.05
    data = {k: torch.from_numpy(v) for k, v in arrays.items()}
    steps = fit.schedule(3)[:2]
    outputs = [
        fit.train(mode, steps, data, torch.device("cpu")) for mode in study.CONDITIONS
    ]
    assert len({r["initial"] for state, r in outputs}) == 1
    assert len({r["terminal"] for state, r in outputs}) == len(study.CONDITIONS)
    assert (
        len(
            {
                r["history"][0]["location"]
                for _, r in outputs
                if r is not outputs[-1][1] and r is not outputs[1][1]
            }
        )
        == 1
    )
