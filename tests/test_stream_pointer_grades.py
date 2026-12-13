from itertools import product

import numpy as np
import pytest

from research import check_stream_image_pointer as check
from research import grade_stream_image_pointer as grade


def test_reading_error_and_picture_are_different_targets():
    correct = dict(sha256="a", left=3, right=5, stop="edge", anonymous=[1])
    observed = grade.grade(correct, "abcXY", "abc*Y", ["XY"], ["ab"], {"a"}, {"b"})
    assert observed["exact"] and not observed["spelling"]
    assert (observed["reading_edits"], observed["characters"], observed["changed"]) == (1, 2, 1)
    miss = grade.grade(None, "abcXY", "abc*Y", ["XY"], ["ab"], {"a"}, {"b"})
    assert not miss["exact"] and not miss["valid"] and miss["edits"] == 2
    assert check.best_errors("", ["ab", "aaabb"]) == (2, 2)


def test_all_transitions_and_192_intervals():
    cases = []
    for track, lang, view, i in product(
        ["new", "repeat"], ["en", "zh"], ["typed", "mixed", "print"], range(12)
    ):
        d, slot = divmod(i, 2)
        calls = {}
        for j, a in enumerate(grade.ARMS):
            start = (i + j) % 2
            actual = dict(
                sha256="a" if start == 1 else "b",
                left=start,
                right=start + 1,
                stop="edge",
                anonymous=[0],
            )
            calls[a] = grade.grade(actual, "水火", "氷火", ["火"], ["水"], {"a"}, {"b"})
        cases.append(
            dict(
                arms=calls,
                slot=slot,
                doc=d,
                task=track,
                lang=lang,
                view=view,
                needs_ink=True,
                can_use_ink=True,
                same_possible=False,
                observations=dict(native=1, partner=1),
                length=2,
                query=1,
                page_errors=1,
                query_errors=0,
                names_available=True,
            )
        )
    outcomes = grade.summaries(cases)
    decision = grade.decide(outcomes)
    assert not any(decision["primary"].values())
    answer = dict(results=outcomes, decision=decision)
    assert check.summarize(cases, answer)["intervals"] == 192
    answer["results"]["new"]["en"]["mixed"]["measures"]["partner"]["exact"] += 1
    with pytest.raises(AssertionError):
        check.summarize(cases, answer)


def test_replay_prefers_first_and_rejects_truncated_band():
    n = 172
    scores = np.zeros((n, 96), dtype="<f4")
    valid = np.arange(96) + np.arange(n)[:, None] < n
    scores[~valid] = -np.inf
    where, prob, other, terms, ties = check.replay(scores.tobytes(), n)
    assert where == (0, 1) and terms == ties == valid.sum() and prob == other == pytest.approx(1 / terms)
    scores[33, 62] = 80
    where, prob, other, terms, ties = check.replay(scores.tobytes(), n)
    assert where == (33, 96) and ties == 1 and prob > 0.999999
    scores[150, 60] = 17
    with pytest.raises(AssertionError):
        check.replay(scores.tobytes(), n)
