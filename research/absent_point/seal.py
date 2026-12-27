"""Verify original questions, portable inputs and every emitted drawing before grading."""

import sys
import orjson
from collections import Counter
from statistics import median

from radial.stream_folio import png
from equisymbol.visual_dialogue import ink
from research.named_drawings.grade import marks
from research.white_cuts import study as wc
from . import study as s, write as w
from .study import c, p


def check(arm, row, original, book):
    path = s.W / arm / row["key"]
    r = c.read(path / "reply.json", row["receipt"])
    cells = marks(path, r)
    raw = ink.photo(original)
    assert ink.visual_hash(raw) == ink.visual_hash(
        ink.photo((path / "question.png").read_bytes())
    )
    packet = {
        k.removeprefix("source/question/"): (path / k).read_bytes()
        for k in r["files"]
        if k.startswith("source/question/")
    }
    sample = wc.audit(packet, raw)
    assert (
        r["stop"] == ("complete" if cells else "abstain")
        and bool(cells) == r["complete"]
    )
    focus = r["focus"]
    first = focus["points"][0]
    assert row["margin_mode"] == (first["frame"] == 255)
    assert 0 <= row["margin_mass"] <= first["weight"]
    if row["margin_mode"]:
        assert abs(row["margin_mass"] - first["weight"]) < 1e-12
    margin_empty = bool(row["margin_mode"] and first["location"] is None)
    margin_majority = bool(margin_empty and row["margin_mass"] > 0.5)
    # An off-line site consuming over half of the probability leaves no
    # optical title with enough mass to pass the joint majority test.
    if margin_majority:
        assert focus["title"] is None and not cells
    if sheet := r.get("sheet"):
        head = sheet["title"]
        table = p.prior.table(book, head)
        assert focus["title"] == head and r["answer"]["sequence"] == focus["order"]
        assert orjson.loads(orjson.dumps(table.records())) == sheet["entries"] and (
            path / "reference.png"
        ).read_bytes() == png(table.render()[0])
        assert (
            cells
            == r["answer"]["cells"]
            == [table.rows[j - 1].ink.digest for j in r["answer"]["rows"]]
        )
    else:
        head = None
        assert not cells and r["answer"] is None
        assert r["status"] == (
            "uncertain" if focus["title"] is None else "title_absent"
        )
    return dict(
        head=head,
        cells=cells,
        stop=r["stop"],
        status=r["status"],
        focus=focus,
        packet=r["files"].get("answer.eqg"),
        margin_empty=margin_empty,
        margin_majority=margin_majority,
        transport=sample,
    )


def main(previous, control, absence):
    pins = dict(previous=previous, control=control, absence=absence)
    t, b = s.begin(
        "sealed",
        s.R / "seal.py",
        s.R / "write.py",
        p.prior.R / "grade.py",
        wc.R / "study.py",
        *(s.path("write-" + name) for name in pins),
    )
    records = {k: s.read("write-" + k, h) for k, h in pins.items()}
    assert (
        len({(r["control"], r["absence"], r["reservation"]) for r in records.values()})
        == 1
    )
    plan = w.plans(records["previous"]["reservation"])
    book = p.atlas.Atlas()
    verified = {}
    for arm, d in records.items():
        folder = s.W / arm
        raw = c.consume(folder / "answers.jsonl.gz", d["ledger"])
        checked = []
        for (split, i, side, h, src), row in zip(w.jobs(plan, arm), raw, strict=True):
            assert row["key"] == f"{split}-{i}-{side}" and row["seconds"] > 0
            assert (row["split"], row["index"], row["view"], row["source"]) == (
                split,
                i,
                side,
                h,
            )
            data = c.check(src / f"{i}-{side}.png", h).read_bytes()
            checked.append(dict(**row, **check(arm, row, data, book)))
        fresh = [r["seconds"] for r in checked if r["split"] == "fresh"]
        assert len(fresh) == d["fresh"] and d["all_calls"] == len(checked)
        assert d["warm"] == median(fresh[1:]) and abs(sum(fresh) - d["total"]) < 1e-8
        verified[arm] = dict(
            ledger=c.rows(folder / "verified.jsonl.gz", checked),
            calls=Counter(r["split"] for r in checked),
            issued=sum(bool(r["cells"]) for r in checked),
            verified_pixels=sum(r["transport"]["pixels"] for r in checked),
        )
        print(arm, verified[arm], flush=True)
    s.publish(
        "sealed",
        t,
        b,
        pins=pins,
        reservation=records["previous"]["reservation"],
        arms=verified,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
