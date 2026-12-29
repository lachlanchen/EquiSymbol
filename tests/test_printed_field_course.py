from collections import Counter
import hashlib
from random import Random

import torch
from research.printed_fields import train as u, prompts as p, teach as t, reserve
from equisymbol.document_eye import field_sight as m


def test_evidence_counts_and_schedule():
    for name, (n, lr) in u.SCHEDULE.items():
        rates = [u.rate(name, i) for i in range(1, n + 1)]
        assert max(rates) == lr and rates[-1] == 0.05 * lr
    steps = [u.letters(i) for i in range(1, 6001)]
    assert Counter(steps) == dict(book=2300, plain=1600, short=700, long=1400)
    assert set(p.FRAMES).isdisjoint(reserve.QUESTIONS)
    assert len(p.FRAMES) == len(set(p.FRAMES)) == 37
    q = list(p.curriculum([{"word": "domestic"}]))
    assert len(q) == p.COUNT + p.PRINTS and all(x["word"] in x["text"] for x in q)
    assert not any(q["word"] != "domestic" and len(q["word"]) > 4 for q in q)


def test_all_styles_and_frames():
    assert all(s.is_file() for s in p.FONTS)
    for j, task in enumerate(p.FRAMES):
        s = task.format("‘reading’")
        method = ["tiles", "damaged", "print", "additional"][j % 4]
        x = m.query_strip(p.stamp(s, Random(j), method))
        assert x.shape in ((32, m.STRIP), (32, m.LONG)) and x.max() > 150


def test_training_shapes_checkpoint_and_dense_gradient():
    torch.manual_seed(11)
    reader = m.Reader()
    raw, before = u.check_weights(reader)
    assert (
        u.stable(reader.state_dict()) == before
        and len(hashlib.sha256(raw).digest()) == 32
    )
    x = torch.randint(0, 256, (4, 32, m.STRIP), dtype=torch.uint8)
    aug = u.distort(x)
    assert x.shape == aug.shape and torch.isfinite(aug).all()
    letters = t.shapes(["red", "green", "yellow", "blue"])
    loss = t.read_loss(reader.word(aug), letters)
    loss.backward()
    assert all(
        g.grad is not None and torch.isfinite(g.grad).all()
        for g in reader.word.parameters()
    )
    with torch.no_grad():
        for w in reader.word.parameters():
            w.sub_(1e-4 * w.grad)
    assert u.stable(reader.state_dict()) != before
