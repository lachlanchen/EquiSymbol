"""Count source intervals which could end with a separate stop."""

from equisymbol.answer_runs.tape import BARRIER
from equisymbol.phrase_ink.alphabet import MAX_MARKS


def possible(values, budget=MAX_MARKS):
    previous = total = 0
    for code in reversed(values):
        previous = previous + 1 if code != BARRIER else 0
        total += min(previous, max(0, budget - 1))
    return total


def blocks(values, budget=MAX_MARKS):
    def term(n):
        limit = max(0, min(n, budget - 1))
        return limit * (2 * n - limit + 1) // 2

    text = "".join("w" if k != BARRIER else "." for k in values)
    return sum(term(len(t)) for t in text.split("."))


def counts(before, after, budget=MAX_MARKS):
    assert len(before) == len(after)
    assert all(x == BARRIER or x == y for x, y in zip(before, after))
    old, new = possible(before, budget), possible(after, budget)
    assert old == blocks(before, budget) and new == blocks(after, budget)
    added = before.count(BARRIER) - after.count(BARRIER)
    assert old <= new and (budget < 2 or new - old >= added)
    return dict(
        old_positions=old,
        new_positions=new,
        added_marks=added,
        added_positions=new - old,
    )
