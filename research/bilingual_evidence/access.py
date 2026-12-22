"""The only reference join is downstream of *both* visual experiments."""

import json
from . import edition, seal, source, small, write, match, study as s
from .study import c
from research.conditional_ink import emit, seal as learned, study as u

BASE = (*write.m.RULES, *match.ARMS, *small.ARMS)
FROZEN = ("combined", *small.ARMS)
FIELD = (*emit.ARMS, *("original_" + k for k in FROZEN))
LANGUAGES = ("all", "en", "zh")
PHOTOS = ("sources", "write", "match", "small", "seal")


def extract(response, order, compact, new):
    rec = response["record"]
    text = rec["text"] or ""
    assert rec["valid"] == (
        rec["text"] is not None and rec["stop"] in ("stop", "close")
    )

    def writer(d):
        return {
            name: dict(
                box=out["box"],
                glyph=out["glyph"],
                text=text,
                stop=rec["stop"],
                complete=rec["valid"],
            )
            for name, out in d["arms"].items()
        }

    old = writer(response) | writer(order)
    for k, out in compact["arms"].items():
        assert out["stop"] in ("end", "limit")
        old[k] = dict(
            box=out["box"],
            glyph=out["glyph"],
            text=out["text"],
            stop=out["stop"],
            complete=out["stop"] == "end" and "�" not in out["text"],
        )
    conditional = writer(new) | {"original_" + k: old[k] for k in FROZEN}
    if set(old) != set(BASE) or set(conditional) != set(FIELD):
        raise ValueError("Missing issued condition")
    # For a combination comparison the writing is held fixed. On the pure
    # pointing route only geometric measures describe the compact product.
    return old, conditional


def complete(rows, series, dense, *, with_field):
    cases = []
    old = seal.native(rows, series)
    new = learned.native(rows, dense)
    for i, (r, (a, b, y), p) in enumerate(zip(rows, old, new, strict=True)):
        if r["ordinal"] != i or a["packet"] != b["input"] or a["packet"] != p["answer"]:
            raise ValueError("Answer series disagree")
        arms = extract(a, b, y, p)[int(with_field)]
        cases.append(
            dict(
                ordinal=i,
                rgb=r["rgb"],
                language=r["language"],
                arms=arms,
                supporting=b["support"] | dict(optical=b["tile"] is not None),
                seen=r["exposure"],
                proof=p["proof"] if with_field else None,
                moves={
                    k: dict(
                        site=p["arms"][k]["choice"] != p["arms"][other]["choice"],
                        crop=p["arms"][k]["glyph"] != p["arms"][other]["glyph"],
                    )
                    for k, other in (
                        ("corrected", "doubled"),
                        ("combined", "combined_doubled"),
                    )
                }
                if with_field
                else None,
                donor_visible=p["cue"]["foreign_y"]["present"],
                visible=p["cue"]["answer"]["present"],
                unlabelled=a["record"]["anonymous"],
                printable=r["natural"],
                donor=r["donor"],
            )
        )
    # zip(strict=True) also exhausts frame.groups, including the final
    # truncation check for every block and the private binary arrays.
    if len(cases) != s.N:
        raise ValueError("Incomplete releases")
    return cases


def references(records, cases):
    # No key or evidence field is accessed until the corresponding records
    # for all methods, all cases and both languages have been authenticated.
    gt = json.loads(edition.original("test.json").read_bytes())
    if len(gt) != 4000 or len(records) != s.N or len(cases) != s.N:
        raise ValueError("Unexpected release")
    raw = []
    for page in gt:
        for item in page["annotation"]:
            r = records[len(raw)]
            if (r["image"], r["image_id"], r["id"], r["question"]) != (
                page["image"],
                page["id"],
                item["question_id"],
                item["question"],
            ):
                raise ValueError("Question order changed")
            if r["language"] != source.language(item["question"]):
                raise ValueError("Question language")
            if not isinstance(item["answer"], str) or len(item["evidence"]) != 8:
                raise ValueError("Expected an answer and quadrilateral")
            raw.append(item)
    if len(raw) != len(cases):
        raise ValueError("Missing references")
    return raw


def pin(a, b, with_field):
    if not (a and b):
        raise ValueError("Need both physical checksums")
    rows, series, first = seal.closed(a)
    other, dense, second = learned.closed(b)
    if other != rows or dense["writer"] != c.read(s.path("seal"), a)["writer"]:
        raise ValueError("Branches do not share a writer")
    bound = first | second | c.pins([s.R / "access.py"])
    assert all(p.items() <= bound.items() for p in (first, second))
    cases = complete(rows, series, dense, with_field=with_field)
    answers = references(rows, cases)
    return cases, answers, series, dense, bound


def sizes(series, dense, field):
    w, e, small = series
    writer = w["gpu"]["model"]["parameters"]
    edge = write.edge.read("fit", w["edge"])["models"]
    head = edge["distribution"]["parameters"]
    parts = e["parameters"]
    match = parts["detector"] + parts["matcher"]
    assert writer == 8783292038 and match == 13100522 and head == 107845
    deployed = small["parameters"]["each"]
    original = writer + head + match
    out = dict(
        writer=writer,
        head=head,
        search=match,
        parseq=parts["parseq"],
        original=original,
        frozen_small=deployed,
        original_with_parseq=original + parts["parseq"],
    )
    if field:
        count = dense["parameters"]
        out.update(
            question=count,
            corrected=writer + count,
            combined=writer + head + count,
            question_ratio=writer / count,
        )
    return out


def config(which):
    if which == "fixed":
        return s, BASE, 1200456
    if which == "field":
        return u, FIELD, 1200459
    raise ValueError("Unknown study")
