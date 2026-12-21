from collections import Counter
import pytest
from research.checked_answers import assess as a, recount as b, study as s


def case(row, pattern):
    # Ordered photograph Ink/Original/Answer/Shuffle, then typed same.
    ledger = {}
    scores = {k: {} for k in s.ALL}
    for view, chars in zip(s.VIEWS, pattern.split(), strict=True):
        for arm, text in zip(s.ALL, chars, strict=True):
            raw = text if text != "x" else "a"
            natural = text != "x"
            candidate = dict(
                text=raw,
                stop="close" if natural else "cap",
                visible="ink-" + raw,
                feedback=[ord(text), 0],
            )
            ledger[view, arm] = candidate
            n = {"a": 4, "b": 2, "c": 0, "x": 4}[text]
            scores[arm][view] = dict(
                usable=natural,
                matched=n,
                primary=min(1.0, 0.3 * n) if natural else 0.0,
                **candidate,
            )
    return dict(row=row, photo=f"scene{row//4}", scores=scores), ledger


def test_exhaustive_witness_and_integer_recount(monkeypatch):
    patterns = [
        "aaaa aaaa",
        "aaax acca",
        "aacc caaa",
        "aabc bcaa",
        "ccac aacc",
        "axba axxx",
        "acxb bbbb",
        "xxxx axcc",
        "axaa cccc",
        "ccca ccca",
        "aaaa aaxa",
        "bbbb bbbb",
    ]
    data = [case(i, p) for i, p in enumerate(patterns * 10)]
    submitted = [a.select(r) for r in data]
    for r, decision in zip(data, submitted, strict=True):
        assert b.independently(r, decision) == decision["credit"]
    assert submitted[1]["credit"]["pooled"] == 10
    assert submitted[1]["credit"]["crossed"] == -1
    assert submitted[9]["credit"]["crossed"] == 0
    assert submitted[11]["credit"]["crossed"] == 6
    monkeypatch.setattr(s, "DRAWS", 253)
    report = a.summarize(submitted) | dict(diagnostics=a.diagnostics(submitted))
    assert report["diagnostics"]["six_wrong"] == 10
    observation = b.numerical(data, submitted, report, draws=s.DRAWS)
    assert observation["histogram"] == Counter(len(r["calls"]) for r in submitted)
    damaged = submitted[0] | dict(actions=1)
    with pytest.raises(AssertionError):
        b.independently(data[0], damaged)
