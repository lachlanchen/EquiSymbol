import random
from research.visual_subject_role import lessons as l, test_frames, study as s, train
from research.visual_dialogue import common as c


def test_fixed_order_and_controlled_swap():
    all_held = {
        c.identity(t)
        for frames in [test_frames.EN, test_frames.ZH]
        for group in frames
        for t in group
    }
    symbols = [chr(i) for i in range(0x4E90, 0x4FB0)]
    for lang in ("zh", "en"):
        assert l.doubles(lang)
        for two in (False, True):
            rng = random.Random(s.SEED)
            occupied = set()
            for i in range(8):
                labels, pics = train.make_set(
                    rng, lang, two, symbols, all_held, occupied
                )
                assert len(occupied) == 4 * (1 + i)
                a, b, d, e = labels["labels"]
                assert a["centre"] == b["centre"] and d["centre"] == e["centre"]
                assert all(c.identity(v) not in all_held for v in labels["frames"])
                assert len(pics) == 4
                x = [z["word"] for z in labels["labels"]]
                if two:
                    assert x[0] != x[1] and x[::-1] == x
                else:
                    assert len(set(x)) == 4 and a["centre"] == e["centre"]


def test_closed_training_schedule(tmp_path):
    d = train.freeze(
        tmp_path, dict(names=["文"], rgb=[], questions=[], templates=[]), 12
    )
    assert d["images"] == 48 and list(d["kinds"].values()) == [3, 3, 3, 3]
    assert "centre_rejections" in d
    assert not any(d["overlap"].values())
    assert len(list(c.consume(tmp_path / train.ROWS, d["files"][train.ROWS]))) == 12


def test_whole_moved_quartet_is_excluded(monkeypatch):
    from collections import Counter

    render = train.paper.render
    calls = []

    def displaced(*args):
        image, xy = render(*args)
        calls.append(train.ink.visual_hash(image))
        if len(calls) == 1:
            xy[0][0] += 1e-5
        return image, xy

    monkeypatch.setattr(train.paper, "render", displaced)
    rejected = Counter()
    occupied = set()
    rng = random.Random(s.SEED)
    symbols = [chr(i) for i in range(0x4E90, 0x4FB0)]
    train.make_set(rng, "zh", True, symbols, set(), occupied, rejected)
    assert (
        len(calls) >= 8 and len(occupied) == 4 and set(calls[:4]).isdisjoint(occupied)
    )
    assert 0 < rejected["max_coordinate_drift_px"] < 0.001
