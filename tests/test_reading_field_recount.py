"""Synthetic cases only. No validation labels or original images."""

from itertools import product
from collections import defaultdict
from copy import deepcopy
import pytest

from research.reading_field import mark, recount


def test_alternatives_unicode_and_partial_stops():
    for text, reason in product(
        (None, "", "  ", "A b c", "A B", "A C", "日月", "x" * 128, "🙂a"),
        ("stop", "close", "length"),
    ):
        reply = {
            "text": text,
            "stop": reason,
            "valid": text is not None and reason != "length",
        }
        for refs in (
            ["a\nb", "ABC", "xyz"],
            ["日火"],
            ["    "],
            ["🙂q"],
            ["xx", "a b c"],
        ):
            assert mark.grade(reply, refs) == recount.compare(reply, refs)
    assert (
        recount.compare({"text": "AB", "stop": "stop", "valid": True}, ["AC"])["anls"]
        == 0
    )
    assert recount.compare({"text": "ABY", "stop": "close", "valid": True}, ["ABC"])[
        "anls"
    ] == pytest.approx(2 / 3)


def test_repeat_image_bootstrap_and_gate():
    names = [s + "-" + m for s, c in recount.WANTED.items() for m in c]
    pages = defaultdict(list)
    ledger = []
    for q in range(35):
        case = {}
        for j, name in enumerate(names):
            reply = (
                ["abc", "aba", "bad", "ABc", "abc "][(q + 2 * j + q // (j + 2)) % 5]
                if j != 3
                else "abc"
            )
            case[name] = mark.grade(dict(text=reply, stop="stop", valid=True), ["abc"])
        label = str(q // (q % 4 + 1))
        ledger.append(dict(scores=case, picture=label))
        pages[label].append(case)
    x = mark.summarize(ledger)
    got = recount.check_stats(pages, x)
    assert got["matched_scores"] == 315 and got["intervals"] == 29
    assert got["maximum_error"] < 1e-14
    for wrong in ("bound", "gain", "decision"):
        r = deepcopy(x)
        if wrong == "bound":
            r["field_minus"]["2b"]["overview"]["exact"]["bounds"][1] += 0.01
        elif wrong == "gain":
            r["large_minus_small"]["whole"]["anls"]["gain"] += 1
        else:
            r["offer"] = not r["offer"]
        with pytest.raises(AssertionError):
            recount.check_stats(pages, r)
