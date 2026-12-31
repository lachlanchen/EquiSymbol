"""Account for the letters and digits actually passed to each reader, without document contents."""

from collections import Counter, defaultdict
import sys

from . import study as s
from .study import c


def counts(result, release):
    pages = list(c.consume(s.NATIVE, release["replies"]))
    scores = list(c.consume(s.MICRO, result["rows"]))
    assert len(pages) == len(scores) == result["n"]
    totals = Counter()
    observations = Counter()
    group = defaultdict(Counter)
    outcomes = {x: Counter() for x in s.ARM}
    for index, (row, answer) in enumerate(zip(pages, scores, strict=True)):
        assert row["ordinal"] == answer["ordinal"] == index
        v = row["view"]
        details = v["page"]
        d = details["counts"]
        totals.update(d)
        src = v["ink"]
        proposed = v["layer"]["proposal"]
        missing = v["layer"]["masked"]
        assert d.get("named", 0) + d.get("unknown", 0) == details["positions"]
        assert (len_page := src["marks"] if src else 0) == details["positions"]
        assert bool(src) == bool(proposed)
        unknown = d.get("unknown", 0)
        cut = d.get("truncated", 0)
        tag = (
            "no_layer"
            if src is None
            else "limited"
            if unknown or cut or missing
            else "available"
        )
        group[tag]["pages"] += 1
        observations.update({f"status_{details['status']}": 1})
        observations.update(
            pages=1,
            positions=len_page,
            unreadable=int(unknown > 0),
            truncated=int(cut > 0),
            masked=int(missing > 0),
            masked_count=missing,
            stream_marks=(proposed["marks"] if proposed else 0),
            anonymous=(src["unidentified"] if src else 0),
        )
        donor = row["donor"]
        assert scores[donor]["source"] != answer["source"]
        for k in s.ARM:
            item = row["arms"][k]
            a = answer["readings"][k]
            assert item["image"] == (None if k == "glyphs" else v["render"])
            expected = (
                proposed
                if k in {"glyphs", "both"}
                else pages[donor]["view"]["layer"]["proposal"]
                if k == "exchanged"
                else None
            )
            assert item["layer"] == expected
            correct = a["exact"]
            group[tag][k] += int(correct)
            outcomes[k].update(
                responses=1,
                input_layer=int(item["layer"] is not None),
                image=int(item["image"] is not None),
                exact=int(correct),
                literal=int(a["parsed"] and not a["computes"]),
                right_literal=int(correct and not a["computes"]),
                correct_computation=int(correct and a["computes"]),
                wrong_despite_trace=int(not correct and a["traced"]),
                all_terms=int(a["traced"]),
                terms=a["terms"],
                located=a["located"],
                exact_scale_only=int(a["unit"] and not a["value"]),
                wrong_unit=int(not a["unit"] and a["value"]),
            )
    for k, v in outcomes.items():
        metrics = result["models"][k]
        for m in ("exact", "terms", "located"):
            assert v[m] == metrics["counts"][m]
        assert v["correct_computation"] == metrics["calculation_correct"]
        assert v["wrong_despite_trace"] + metrics["traced_correct"] == v["all_terms"]
        assert v["wrong_unit"] + v["exact"] == metrics["counts"]["value"]
    return dict(
        detected=dict(totals),
        over_pages=dict(observations),
        by_input=dict(group),
        by_arm=outcomes,
    )


def main(pin):
    assert __debug__
    clock, b = s.begin(
        "projection",
        s.file("verification"),
        s.file("result"),
        s.file("answers"),
        s.ROOT / "projection.py",
        s.PDF,
        s.MODEL,
    )
    audited = s.read("verification", pin)
    result = s.read("result", audited["result"])
    answers = s.read("answers", result["answers"])
    assert audited["pages"] == result["n"] == answers["rows"]
    assert audited["replies"] == answers["calls"]
    stats = counts(result, answers)
    s.end("projection", clock, b, verification=pin, result=audited["result"], **stats)


if __name__ == "__main__":
    main(*sys.argv[1:])
