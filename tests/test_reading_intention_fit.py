from collections import Counter
import io

import torch
import pytest
from safetensors.torch import save
from research.reading_intention import fit as t, prepare as p, project as f


def dataset():
    torch.manual_seed(9)
    y = torch.tensor([1, 2, 0, 0, 1, 2, 0, 0, 0, 0] * 10)
    z = torch.randn((100, 8)) + torch.eye(8)[y] * 3
    x = z[:, None].expand(-1, 4, -1).clone() + torch.randn((100, 4, 8))
    return x, z, y


def test_question_difference_stops_gradient_and_removes_word_prompts():
    _, z, _ = dataset()
    t0 = t.contrasts(z.requires_grad_(True))
    assert not t0.requires_grad
    assert torch.all(t0.view(-1, 10, 8)[:, 8:] == 0)
    later = z.detach().clone()
    later[3, :] *= -1
    v = t.contrasts(later)
    torch.testing.assert_close(t0[4:], v[4:])
    assert torch.all(v[:4] != t0[:4])
    torch.testing.assert_close(v[:4].norm(dim=1), torch.ones(4))
    with pytest.raises(ValueError):
        t.contrasts(z[:-1])


def test_check_instruction_alignment():
    _, _, y = dataset()
    rows = [
        dict(i=i, slot=i % 10, task=v, family=str(i // 10))
        for i, v in enumerate(y.tolist())
    ]
    torch.testing.assert_close(t.targets(rows, "cpu"), y)
    rows[12]["family"] = "next"
    with pytest.raises(ValueError):
        t.targets(rows, "cpu")


def test_interval_schedule():
    assert t.schedule(64, 1280) == 0.001 and t.schedule(1280, 1280) == pytest.approx(
        0.00005
    )
    assert t.schedule(1, 1280) < t.schedule(2, 1280)
    with pytest.raises(ValueError):
        t.schedule(0, 1280)


def test_same_policy_before_learning_different_gradients():
    x, z, y = dataset()
    net, record = t.fit("photo", x, t.contrasts(z), y, batch=10, epochs=12, hidden=12)
    first, other = t.fit(
        "meaning", x, t.contrasts(z), y, batch=10, epochs=12, hidden=12
    )
    assert record["initial"] == other["initial"]
    assert record["parameters"] == other["parameters"] < other["optimized"]
    assert record["steps"] == other["steps"] == 120
    assert [r["order"] for r in record["order"]] == [r["order"] for r in other["order"]]
    assert record["order"][-1]["loss"] < record["order"][0]["loss"]
    assert save(first.state_dict()) != save(net.state_dict())
    replay, _ = t.fit("photo", x, t.contrasts(-z), y, batch=10, epochs=12, hidden=12)
    assert save(replay.state_dict()) == save(net.state_dict())


def test_bounded_windows_and_original_pixels():
    assert [len(window) for window in f.windows(range(33))] == [16, 16, 1]
    image = p.ink.snapshot("How have houses changed?")
    meta = {"picture": p.ink.visual_hash(image)}
    with p.ZipFile(io.BytesIO(), "w") as z:
        p.put(z, set(), meta, image)
        assert p.picture(z, meta).tobytes() == image.tobytes()
        assert Counter(z.namelist()) == {meta["png"] + ".png": 1}
        meta["picture"] = "0" * 64
        with pytest.raises(ValueError):
            p.picture(z, meta)
