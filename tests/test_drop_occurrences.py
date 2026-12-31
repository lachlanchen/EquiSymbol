"""DROP release integrity, no model outputs or annotations required."""

import pytest
from research.paragraph_arithmetic import course, occurrence


@pytest.mark.skipif(
    not (course.s.W / "drop.zip").is_file(), reason="Original DROP archive unavailable"
)
def test_occurrences_preserve_original_questions():
    raw = course.corpus("dev")
    resolved = occurrence.annotated()
    assert list(raw) == list(resolved)
    changes = []
    keys = set()
    for name, source in raw.items():
        fixed = resolved[name]
        assert source["passage"] == fixed["passage"]
        for first, after in zip(source["qa_pairs"], fixed["qa_pairs"], strict=True):
            assert first["question"] == after["question"]
            assert after["query_id"] not in keys
            keys.add(after["query_id"])
            if after["query_id"] != first["query_id"]:
                changes.append(
                    after["query_id"].startswith(first["query_id"] + "#occurrence-")
                )
    assert changes == [True] and len(keys) == 9536
