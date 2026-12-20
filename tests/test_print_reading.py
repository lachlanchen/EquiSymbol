"""Checks on small invented inputs. No held questions or model generation."""

from decimal import Decimal
from research.print_reading import selection as s


def test_last_line_numbers():
    for text, correct in (
        (" 1,300,000 ", 1300000),
        ("－３", None),
        ("1,45.6", None),
        ("1,234.00", 1234),
        ("0.5 kg", None),
        ("6 and 7", None),
        ("2e4", None),
        ("-0.250", Decimal("-.25")),
        ("inf", None),
        ("-.5", None),
    ):
        assert s.number(text) == correct


def test_hash_sampling_without_label_ranking():
    group = "en"

    def cases(ref):
        return [
            s.question(str(i), q, q, group, ref if i != 4 else None, i)
            for i, q in enumerate(["a", "b", "c", "d", "e", " A! "])
        ]

    def choose(ref):
        selected, info = s.choose(cases(ref), s.FIT, group, {"b"}, {"3"}, 2)
        assert (
            info["duplicate"]
            == info["previous"]
            == info["eligibility"]
            == info["within_training"]
            == 1
        )
        assert {s.old.clean(r["question"]) for r in selected} == {"a", "c"}
        return [r["id"] for r in selected]

    assert choose("3") == choose("30")
