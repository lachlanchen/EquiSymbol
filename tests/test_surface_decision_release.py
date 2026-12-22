from copy import deepcopy
from collections import Counter
from pathlib import Path
from io import BytesIO
import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

from equisymbol import read_surface
from equisymbol.visual_dialogue import reading
from radial.ilm.tokens import vocabulary, Pieces
from radial.stream_folio import png
from research.bilingual_evidence import metrics, recount as old
from research.surface_decision import (
    emit,
    native,
    seal,
    timing,
    recount,
    score,
    service,
    study,
)


def test_decisions_in_protocol_order(tmp_path, monkeypatch):
    study.c.verify(study.PINS)
    solver = native.Solver()
    photo = Image.fromarray(
        np.random.default_rng(3).integers(0, 256, (36, 40, 3), dtype=np.uint8)
    )
    boxes = np.asarray(
        [
            [0, 0, 5, 7],
            [13, 10, 25, 16],
            [14, 10, 26, 16],
            [12, 10, 24, 16],
            [36, 30, 39, 32],
        ],
        np.int32,
    )
    d = {key: np.zeros(len(boxes), dtype=dt) for key, dt in emit.observed.ARRAY.items()}
    d.update(boxes=boxes, ids=np.arange(len(boxes), dtype=np.int32))
    d["blank"][:] = [1.05, 1, 0, 0, -999]
    d["answer"][0] = 0.65
    d["foreign_q"][0] = 1
    d["foreign_y"][0] = 2
    d["location"][2] = 2.4
    fields = emit.observed.scores(d)
    raw = emit.observed.Original(photo).choices(boxes, fields)
    record = dict(text="Lily", stop="close", valid=True)
    issued, _ = emit.decide(solver, d, raw, photo, record)
    assert issued["question"]["choice"] == 1
    assert issued["question_top"]["choice"] == issued["question_same"]["choice"] == 0
    assert issued["combined"]["text"] == "Lily" and issued["question"]["text"] == ""
    assert (
        issued["combined_foreign"]["stop"] == "close"
        and not issued["question"]["complete"]
    )
    count, tests, probe = seal.audit(solver, raw, d, np.asarray(photo), record, issued)
    assert (
        count > 1
        and tests > 0
        and probe["question"]["peak"] < probe["question"]["winner"]
    )
    bad = deepcopy(issued)
    bad["combined"]["glyph"] = issued["question_top"]["glyph"]
    with pytest.raises(ValueError):
        seal.audit(solver, raw, d, np.asarray(photo), record, bad)
    row = dict(arms=issued, rgb="source", language="en", ordinal=0, sites=len(boxes))
    group = [row, dict(row, language="zh", ordinal=1)]
    panel = timing.measure(
        group, [(i, boxes, fields["question"]) for i in range(2)], solver
    )
    assert panel[0]["full"] == 10
    report = timing.describe(panel, "all", 1200465)
    assert report["photos"] == 1 and report["cases"] == 2
    y = dict(answer="Lily", evidence=metrics.quad(boxes[1]))
    assert score.available(boxes, y["evidence"]) and recount.ceiling(
        boxes, y["evidence"]
    ) == (True, True)
    for x in group:
        x.update(grade=metrics.grade(x, y), available=True, supports=probe)
    record = score.describe(group, 106)
    expected = record["contrasts"]["question/question_top"]
    assert expected["hit"]["low"] == 1 and expected["clc"]["high"] == 0
    assert recount.checks(group, record, 106)["contrasts"] == len(score.PAIRS) * 8
    counts = Counter()
    old.original(y, row, row, counts)
    assert counts["entries"] == 11
    monkeypatch.setattr(study, "W", tmp_path)
    f = tmp_path / "items.jsonl.gz"
    h = study.c.rows(f, group)
    assert list(study.c.consume(f, h)) == group


def test_ceiling_against_original_polygons():
    rng = np.random.default_rng(578)
    for i in range(55):
        pts = rng.integers(-5, 70, (i + 1, 2))
        boxes = np.column_stack([pts, pts + rng.integers(1, 59, pts.shape)])
        target = rng.integers(-19, 98, 8).tolist()
        expected = any(metrics.overlap(rect, target)[0] >= 0.5 for rect in boxes)
        assert (
            score.available(boxes, target)
            == expected
            == recount.ceiling(boxes, target)[0]
        )
    for poly in [[0] * 8, metrics.quad([0, 0, 8, 10])]:
        boxes = np.array([[0, 0, 4, 10]])
        assert (
            score.available(boxes, poly)
            == recount.ceiling(boxes, poly)[0]
            == bool(max(poly))
        )


def test_cli_and_installed_reader():
    from tempfile import TemporaryDirectory

    # The minimal installation hardlinks immutable weights on this filesystem.
    with TemporaryDirectory(dir=".") as child:
        _installed(Path(child).resolve())


def _installed(tmp_path):
    torch.set_num_threads(1)
    pic = Image.new("RGB", (256, 144), "#f3fbfe")
    ImageDraw.Draw(pic).text((80, 64), "Equilibrium  42", fill="#13122d")
    raw = png(pic)
    words = "What number follows the word?"
    service.install(tmp_path / "package")
    folder = tmp_path / "inputs"
    folder.mkdir()
    item = folder / "0"
    item.mkdir()
    (item / "photo").write_bytes(raw)
    out = tmp_path / "call"
    (tmp_path / "photo").write_bytes(raw)
    read_surface.main(
        ["--text", words, "--page", str(tmp_path / "photo"), "--out", str(out)]
    )
    answer = reading.opaque((out / "answer.eqg").read_bytes())
    (item / "answer.eqg").write_bytes((out / "answer.eqg").read_bytes())
    cmd = read_surface.Reader.load("cpu")
    open_page = cmd.open(pic)
    q = reading.opaque((out / "question.eqg").read_bytes())
    token = Pieces.native(vocabulary().encode(words))
    assert open_page.ask(q).report == open_page.ask(token).report
    assert open_page.ask(q).glyph.digest == answer.cells[0].digest
    assert open_page.ask(Image.open(BytesIO(raw))).report["selected"] == "question"
    assert open_page.ask(q, answer=answer).report["selected"] == "corrected"
    reply = study.c.read(out / "reply.json")
    service.parent.verify_page(raw, out, reply)
    with pytest.raises(ValueError):
        open_page.ask(Image.new("RGB", (24, 16), "white"))
    info = folder / "requests"
    study.c.save(info, [words])
    run = service.command(tmp_path / "package", folder, info, cmd.pin)
    assert run["items"][0]["one"] == reply
    assert Path("equisymbol/read_surface.py").is_file()
