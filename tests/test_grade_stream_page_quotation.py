"""Independent score and physical-address checks on non-evaluation inputs."""

from io import BytesIO

import numpy as np
import pytest
import torch

from research import emit_stream_page_quotation as emit, grade_stream_page_quotation as grade
from research.stream_exam_kit import load_rows
from radial.stream_visual_quotation import Quoter
from radial.stream_visual_encoder import Configuration, Context


def test_scores_and_tie():
    y = torch.full((6, 96), -torch.inf)
    allowed = torch.arange(96)[None] + torch.arange(4)[:, None] < 4
    y[2:] = torch.zeros((4, 96)).masked_fill(~allowed, -torch.inf)
    f = BytesIO()
    assert emit.store_logits("pages", f, [dict(sizes=[2, 4], scores={})], y.reshape(1, -1)) == 10
    p = dict(left=0, right=1, probability=0.1, runner_up=0.1)
    assert grade.verify_score(f.getvalue(), 4, p) == (10, 10, 0.0)
    for name, fake in (("left", 1), ("right", 2), ("probability", 0.11)):
        with pytest.raises(ValueError):
            grade.verify_score(f.getvalue(), 4, p | {name: fake})
    y[-1, 1] = 5.0
    with pytest.raises(ValueError):
        grade.verify_score(y[2:].numpy().tobytes(), 4, p)


def test_compare():
    def item(hit):
        return dict(
            exact=hit,
            literal=hit,
            normalized=hit,
            other=False,
            collision=False,
            valid=True,
            unencoded=True,
            touches=hit,
            contains=hit,
            inside=hit,
            sha256=str(hit),
            overlap=float(hit),
        )

    n = 32
    rows = [
        dict(
            doc=i // 2,
            slot=i % 2,
            arms=dict(
                pages=item(True),
                random=item(i % 2 == 0),
                fast=item(i < n),
                **{"pages-erased": item(False)},
            ),
        )
        for i in range(n * 2)
    ]
    q = grade.summarize(rows)
    assert q["measures"]["pages"]["both"] == n and q["measures"]["random"]["both"] == 0
    assert q["differences"]["pages/random"]["paired"]["lower"] == 1
    assert q["differences"]["pages/random"]["single"]["upper"] == 0.5
    assert grade.decide({k: dict(mixed=q) for k in ("en", "zh")})["transfer"]
    for row in rows:
        row["arms"]["fast"] = item(True)
    q = grade.summarize(rows)
    assert not grade.decide({k: dict(mixed=q) for k in ("en", "zh")})["practical_numerical"]


def test_mixed_picture_archive(tmp_path, monkeypatch):
    from radial.stream_folio import Glyph, Folio
    from PIL import Image

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        emit,
        "restore",
        lambda arm, pin, device: Quoter(
            arm, Context(Configuration(channels=8, hidden=72, depth=1, heads=2, restore=32))
        ).eval(),
    )
    torch.manual_seed(943)
    _, joint = emit.lexicon()

    def render(text):
        return joint.alphabet.spelling.render(text.encode())

    ink = Image.new("L", (25, 24), 255)
    a = np.arange(13)
    for k in a.tolist():
        ink.putpixel((k + 1, 3 + k), 0)
    mark = Glyph.from_image(ink)
    q = render("When?")
    p = Folio(render("in ").cells + (mark,) + render("time").cells)
    inputs = [
        dict(index=i, source="fixture", question="question", view=t)
        for i, t in enumerate(["mixed", "typed"])
    ]

    def resolve(joint, x):
        return q, p

    summary = emit.emit([""] * 3, torch.device("cpu"), inputs, tmp_path, joint, resolve)
    results = list(load_rows(tmp_path / "answers.jsonl.gz", summary["files"]["answers.jsonl.gz"]))
    verified = grade.recover_raw(tmp_path, summary, inputs, results, joint, resolve)
    assert verified["scores"] == 9 * len(p) * (len(p) + 1) // 2
    assert len(results[0]["arms"]) == 6 and len(results[1]["arms"]) == 3
    results[0]["arms"]["pages"]["right"] += 1
    with pytest.raises(AssertionError):
        grade.recover_raw(tmp_path, summary, inputs, results, joint, resolve)
