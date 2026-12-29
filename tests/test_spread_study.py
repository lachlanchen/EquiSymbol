"""Use a local generated PDF to check all address and aggregation contracts."""

from math import prod
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np
from PIL import Image
from research.reading_spreads import encode, rank, write, seal, score, check, study as u
from research.reading_spreads.study import d, c
from equisymbol.document_eye import pages


class Screen:
    def __init__(self):
        self.rng = np.random.default_rng(4)

    def encode(self, media, query):
        z = self.rng.normal(size=2048).astype("f")
        return z / np.linalg.norm(z), dict(patches=0 if isinstance(media, str) else 1)

    def ask(self, q, *, page, mode):
        question = encode.earlier.picture(q)
        dims = [list(seal.grid(page.size, 2560)), list(seal.grid(question.size, 384))]
        key = pages.identity(page)
        shape = {k: k.encode() for k in write.CORE}
        r = dict(
            question=pages.identity(question),
            writer="ink",
            view=key,
            limit=96,
            budget=2560,
            bands=None,
            grids=dims,
            page_positions=prod(dims[0]),
            question_positions=prod(dims[1]),
            answer=dict(valid=True, text="Open.", stop="stop"),
            files={k: c.digest(v) for k, v in shape.items()},
        )
        return SimpleNamespace(
            record=dict(written=dict(wide=r), evidence=dict(source=dict(rgb=key))),
            files={"wide-" + k: v for k, v in shape.items()},
        )


def test_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(u, "W", tmp_path)
    monkeypatch.setattr(d, "P", tmp_path)
    (tmp_path / "vectors").mkdir()
    (tmp_path / "answers").mkdir()
    src = tmp_path / "s.pdf"
    a, b, e, f = [
        Image.new("RGB", (136, 160), color)
        for color in ("blue", "red", "green", "pink")
    ]
    a.save(src, "PDF", save_all=True, append_images=[b, e, f])
    q = "Where is it?"
    job = dict(
        name="s",
        sha=c.sha(src),
        count=4,
        group=0,
        questions=[
            dict(text=q, ink=pages.identity(encode.earlier.picture(q)), row=i)
            for i in (0, 1)
        ],
    )
    screen = Screen()
    release = dict(bindings={}, files=encode.encode(screen, job, (None, {}), {}))
    frame, z, _ = encode.validate(job, release, (None, {}))
    items, _ = rank.compare(frame, job, z)
    rank.exhaustive(frame, z, items)
    refs = [
        dict(group=0, row=0, pages=[1, 4], valid=True),
        dict(group=0, row=1, pages=[2, 7], valid=False),
    ]
    plan = dict(questions=2, invalid=1)
    data = ({}, plan, [job], release, dict(enumerate(items)), dict(enumerate(refs)))
    monkeypatch.setattr(write, "inputs", lambda pin: data)
    name = write.name(0)
    with (tmp_path / name).open("wb") as h:
        write.run(h, screen, job, *data[3:], {}, "pin")
    with ZipFile(tmp_path / name) as zf:
        rows = write.read(zf, {}, "pin", 0)["cards"]
        assert sum(len(a["media"]) for a in rows) == 17
        sel = rows[0]["media"]
        assert sel["replace_first"]["numbers"] == [2, 4]
        assert sel["replace_second"]["numbers"] == [1, 2]
    full = dict(
        rank="pin",
        bindings={},
        files={name: c.sha(tmp_path / name)},
        logical=17,
        actual=sum(len(a["pixels"]) for a in rows),
    )
    monkeypatch.setattr(seal.visible, "replay", lambda r, assets: 2)
    active, totals = seal.replay(full)
    assert totals["logical"] == 17 and totals["actual"] < 17
    monkeypatch.setattr(d, "V2_FILE", tmp_path / "v2.json")
    examples = [
        dict(question=q, doc_id="doc", answer=k, evidence_pages=str(r["pages"]))
        for k, r in zip(("open", "open."), refs)
    ]
    monkeypatch.setattr(d, "V2", c.save(d.V2_FILE, examples))
    monkeypatch.setattr(u, "read", lambda key, pin: full)
    job["name"] = c.digest("doc")
    ref = dict(
        files={seal.ROWS: c.rows(tmp_path / seal.ROWS, active)}, rank="pin", write="x"
    )
    grades, _ = score.join(ref)
    assert check.ratings(active, dict(enumerate(items)), examples) == grades
    assert not grades[1]["arms"]["typed_one"]["answer"]
    assert (
        not grades[0]["arms"]["both"]["answer"]
        and grades[0]["arms"]["both"]["book_answer"]
    )
    report = score.summarize(grades)
    assert not any(report["decision"].values())
    assert check.audit(grades, report) == len(score.CHECKS) * len(score.NAMES)


def test_weighting_and_thresholds():
    cases = []
    for g in range(48):
        for j in range(5 if g == 0 else 1):
            arms = {
                k: {m: bool(k in ("both", "picture_pair") and g) for m in score.NAMES}
                for k in u.ALL
            }
            cases.append(dict(group=g, row=len(cases), valid=True, arms=arms))
    report = score.summarize(cases)
    assert report["mean"]["picture_pair"]["answer"] == 47 / 48
    assert report["totals"]["picture_pair"]["answer"] == 47
    assert all(report["decision"].values())
    check.audit(cases, report)
