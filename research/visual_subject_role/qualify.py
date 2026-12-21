"""Seal every editorial decision before deciding which models to fit."""

from collections import Counter
from pathlib import Path
import os
import orjson
from .collect import digest, save, BASE, PLAN, RUNS, S, HAN, rank

SCREEN = "3448cb8a8e879a7bc873acdd439ae763a61cca42163421f15c903b1d5dd9cf7d"
LIST = "cc70a0ce3b8e191360413d181013a2bd65a29ecbd08b6f0ab509bf01a0996ba2"


def checked(f, h):
    if not f.is_file() or digest(f) != h:
        raise ValueError("Changed source or review")
    return orjson.loads(f.read_bytes())


def counts(rows):
    selected = [v for v in rows if v["at"] is not None]
    chars = Counter(v["target"] for v in selected)
    return dict(
        reviewed=len(rows),
        kept=len(selected),
        rejected=len(rows) - len(selected),
        types=len(chars),
        largest=max(chars.values(), default=0),
        multiple_han=sum(v["han"] > 1 for v in selected),
        categories=dict(Counter(v["kind"] for v in selected)),
        initial=sum(v["at"] == 0 for v in selected),
        last=sum(v["at"] == len(v["text"]) - 1 for v in selected),
    )


def decisions(rows, choices):
    if list(sorted(set(i for i, _, _ in choices))) != [i for i, _, _ in choices] or any(
        not 0 <= i < len(rows) for i, _, _ in choices
    ):
        raise ValueError("Require once-only review positions")
    index = {i: (c, k) for i, c, k in choices}
    reviewed = []
    for i, r in enumerate(rows):
        line = r["text"]
        target, kind = index.get(i, (None, None))
        if target is not None and (
            not HAN.fullmatch(target)
            or line.count(target) != 1
            or kind not in ("form", "reading", "usage")
        ):
            raise ValueError(f"Check index {i}")
        reviewed.append(
            dict(
                r,
                i=i,
                target=target,
                kind=kind,
                at=line.index(target) if target else None,
                han=len(HAN.findall(line)),
            )
        )
    return reviewed


def prepare():
    screen = checked(S / "screen.json", SCREEN)
    if screen["plan"] != PLAN or digest(S / "sources.md") != PLAN:
        raise ValueError("Registration")
    rows = checked(BASE / "screen.json", screen["roster"])
    assert len(set(" ".join(r["text"].split()) for r in rows)) == len(rows)
    assert [r["src"] for r in rows] == [
        s for s in RUNS for _ in range(screen["sizes"][s]["review"])
    ]
    for src in RUNS:
        order = [rank(src, r["key"]) for r in rows if r["src"] == src]
        assert (
            sorted(set(order)) == order == [r["rank"] for r in rows if r["src"] == src]
        )
    return decisions(rows, checked(BASE / "selection.json", LIST))


def main():
    os.umask(0o077)
    rows = prepare()
    review = BASE / "review.json"
    save(review, rows)
    groups = {
        "all": counts(rows),
        **{src: counts([v for v in rows if v["src"] == src]) for src in RUNS},
    }
    summary = dict(
        screen=SCREEN,
        choices=LIST,
        review=digest(review),
        checker=digest(Path(__file__)),
        kind="Single model reviewer, questionnaire text only, no predictions or book lookup",
        groups=groups,
    )
    f = S / "qualification.json"
    save(f, summary)
    f.chmod(0o644)
    print(digest(f), groups)


if __name__ == "__main__":
    main()
