from zipfile import ZipFile
from io import BytesIO
import json
from PIL import Image
import numpy as np
import torch
import pytest
from equisymbol.document_eye import observe as v, answer, reader, overlap
from equisymbol.ink_span.context import Reader
from research.document_eye import (
    evidence as e,
    study as z,
    grade,
    recount,
    seal,
    write,
    pathways as p,
    atlas,
)
from research.document_eye.study import c


class Sensor:
    def page(self, photo):
        boxes = np.float32(
            [[10, 15, 14, 16], [28, 15, 14, 16], [46, 15, 14, 16], [62, 12, 12, 12]]
        )
        if photo.width == 84:
            boxes = boxes[:0]
        if photo.width == 92:
            boxes = boxes[1:]
        marks = v.annotated(np.arange(len(boxes)) % 3, boxes, photo.size)
        return v.View(photo.size, boxes, marks, len(boxes))

    def ask(self, binary, shapes):
        return v.sharp([binary[0]] * (len(binary) // 128))

    def cells(self, cells):
        return v.sharp([cell.getpixel((1, 1))[0] % 3 for cell in cells])


def test_seal_and_recount(tmp_path, monkeypatch):
    monkeypatch.setattr(z, "W", tmp_path)
    monkeypatch.setattr(write, "timebox", lambda fn, *args: (fn(*args), 0.0))
    monkeypatch.setattr(p, "shapes", lambda: {})
    qa = []
    refs = {}
    names = ["手", "木", "林"]
    vocab = {ch: i for i, ch in enumerate(names)}
    monkeypatch.setattr(atlas, "names", lambda: (vocab, names))
    monkeypatch.setattr(grade, "truth", lambda source, units: refs)
    src = tmp_path / "sample.zip"
    with ZipFile(src, "w") as archive:
        for i, width in enumerate((80, 84, 92)):
            pic = Image.fromarray(
                np.random.default_rng(i).integers(
                    0, 256, (40, width, 3), dtype=np.uint8
                )
            )
            f = BytesIO()
            pic.save(f, "PNG")
            raw = f.getvalue()
            sha = c.digest(raw)
            archive.writestr(sha, raw)
            q = bytes([i]) * (128 * (i + 1))
            qa.append(
                dict(index=i, size=list(pic.size), sha=sha, ink=c.digest(q), binary=q)
            )
            refs[i] = dict(
                document=["▁手", "木", "▁林", "◇"],
                document_bbox=[
                    [3, 17, 7, 23],
                    [21, 35, 7, 23],
                    [39, 53, 7, 23],
                    [56, 68, 6, 18],
                ],
                labels=["B", "O", "B", "O"],
                answer=["手", "林"],
            )
    source = dict(files={"sample.zip": c.sha(src)})
    bank = tmp_path / e.BANK
    scores = tmp_path / e.SCORES
    rows = write.survey(bank, Sensor(), src, qa)
    torch.manual_seed(345)
    net = Reader(12, depth=1)
    net.directions.normal_(0, 0.1)
    net.marker.normal_(0, 0.1)
    nets = {name: reader.PageReader(net).eval() for name in p.METHODS}
    for m in nets.values():
        torch.nn.init.normal_(m.field.shape.weight, std=0.002)
    write.run(bank, scores, rows, nets, net.eval())
    output = dict(
        files={
            e.BANK: c.sha(bank),
            e.SCORES: c.sha(scores),
            e.RECORD: c.rows(tmp_path / e.RECORD, rows),
        },
        answers=39,
    )
    fingerprints, details = seal.cameras(qa, output, source)
    counts, stops = seal.outputs(qa, output, fingerprints)
    assert (
        details["frames"] == 7 and counts["answers"] == 39 and stops["no_marks"] == 13
    )
    read = list(grade.grade(output, qa, refs))
    assert read[0]["sensor"]["available"] == 2 and read[2]["sensor"]["available"] == 1
    report = dict(
        files={grade.CHECKS: c.rows(tmp_path / grade.CHECKS, read)},
        sensor=grade.summary_sensor(read),
        questions=len(read),
        seed=z.SEED,
        **grade.summarize_grades(read),
    )
    original, verified = recount.verify_grades(report, output, source, qa)
    assert verified["decisions"] == 39 and verified["max_delta"] < 1e-8
    check = recount.paired(report, original)
    assert check["intervals"] == 65
    json.dumps([report, verified, check])
    with scores.open("ab") as f:
        f.write(b"broken")
    with pytest.raises((ValueError, OSError, AssertionError, RuntimeError)):
        seal.outputs(qa, output, fingerprints)


def test_real_length_objectives():
    rng = np.random.default_rng(678)
    for n in (2, 36, 120, 783, 1832):
        a = rng.random((n, 15), dtype=np.float32)
        a[:, 1:] -= 0.45
        for key, ids in answer.select(a, True).items():
            assert recount.independent(a, key, ids.tolist()) < 1e-8
    p1 = np.zeros((600, 3), np.float32)
    p1[410:, 0] = 283
    p1[430, 1] = 1
    p1[460, 2] = 1
    ids = answer.quoted(p1).tolist()
    assert ids == list(range(303, 334))
    assert recount.independent(p1, "prior", ids) == 0
    positions = [4, 6, 7, 19]
    w = np.zeros((32, 15), np.float32)
    w[positions, 0] = 1
    w[positions, 1:] = overlap.phi(4)
    assert answer.select(w, True)["grid"].tolist() == positions
    with pytest.raises(AssertionError):
        recount.independent(w, "grid", positions[1:])


def test_character_order_multiplicity_and_fullwidth():
    x = grade.evaluate("林木木Ｐ", "木木林p", 2, 4, 4)
    assert (
        x["address"] == 0.5
        and x["bag"] == 1
        and x["lcs"] == 0.75
        and x["normalized"] == 0
    )
    for a, b in [
        ("•", ""),
        ("", ""),
        ("二AＡ", "Ａ二a"),
        ("年末", "末年"),
        ("林林林木", "木林木"),
    ]:
        r = grade.evaluate(a, b, 2, 6, 5)
        assert dict(r, runs=1) == recount.numbers(a, b, list(range(6)), 5, 2)
