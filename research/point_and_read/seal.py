"""Check printed inputs and output packets before joining expected sequences."""

import sys
from radial.stream_folio import png
from equisymbol.visual_dialogue import ink
from research.named_drawings.grade import marks
from . import study as s, write as w
from .study import c


def verified(book, arm, row, raw):
    path = s.W / arm / row["key"]
    r = c.read(path / "reply.json", row["reply"])
    cells = marks(path, r)
    assert (
        r["stop"] == ("complete" if cells else "abstain")
        and bool(cells) == r["complete"]
    )
    if isinstance(raw, bytes):
        assert ink.visual_hash(ink.photo(raw)) == ink.visual_hash(
            ink.photo((path / "question.png").read_bytes())
        )
    sheet = r.get("sheet")
    head = sheet and sheet["title"]
    if sheet:
        table = s.prior.table(book, head)
        assert (path / "reference.png").read_bytes() == png(table.render()[0])
        assert r["answer"]["sequence"] == row["sequence"]
        assert cells == r["answer"]["cells"]
        assert cells == [table.rows[j - 1].ink.digest for j in r["answer"]["rows"]]
    else:
        assert not cells and r["answer"] is None
    if arm == "compact":
        assert r["focus"]["order"] == row["sequence"]
        assert (
            head is None and r["status"] in ("uncertain", "title_absent")
        ) or head == r["focus"]["title"]
    return dict(
        head=head,
        cells=cells,
        stop=r["stop"],
        status=r["status"],
        focus=r.get("focus"),
        answer=r["files"].get("answer.eqg"),
    )


def main(small, large):
    pins = dict(compact=small, original=large)
    t, b = s.begin(
        "sealed",
        s.R / "seal.py",
        s.prior.R / "grade.py",
        *(s.path(arm) for arm in pins),
    )
    arms = {arm: s.read(arm, pin) for arm, pin in pins.items()}
    cfg = arms["compact"]
    assert (
        cfg["fit"] == arms["original"]["fit"]
        and cfg["reservation"] == arms["original"]["reservation"]
    )
    plan = s.read("reservation", cfg["reservation"])
    expected = list(w.cases(plan))
    book = s.atlas.Atlas()
    output = {}
    for arm, z in arms.items():
        assert z["observations"] == len(expected)
        stream = c.consume(s.W / arm / "timing.jsonl.gz", z["ledger"])
        cleaned = []
        for job, r in zip(expected, stream, strict=True):
            i, side, h = job
            assert r["source"] == h and r["key"] == f"{i}-{side}" and r["seconds"] > 0
            image = c.check(s.BANK / (r["key"] + ".png"), h).read_bytes()
            cleaned.append(dict(**r, **verified(book, arm, r, image)))
        example = verified(book, arm, z["example"], w.HORSE)
        output[arm] = dict(
            calls=len(cleaned),
            ledger=c.rows(s.W / arm / "checked.jsonl.gz", cleaned),
            example=example,
        )
    s.publish(
        "sealed",
        t,
        b,
        pins=pins,
        fit=cfg["fit"],
        reservation=cfg["reservation"],
        arms=output,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
