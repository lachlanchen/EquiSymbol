"""Path resolution does not interpret a question as a filename."""

from pathlib import Path
import pytest
from tools.reader_entry import caller_paths


def resolve(*args, key="search"):
    return caller_paths(key, args, Path("/docs/papers"))


def test_absolute_and_relative():
    assert resolve(
        "--first",
        "2",
        "Handbook 3.pdf",
        "notes.json",
        "why = X?",
        "--answer",
        "--out",
        "answers here",
        "--question-file=../Q.png",
    ) == [
        "--first=2",
        "/docs/papers/Handbook 3.pdf",
        "notes.json",
        "why = X?",
        "--answer",
        "--out=/docs/papers/answers here",
        "--question-file=/docs/papers/../Q.png",
    ]
    assert resolve("--out=/scratch/Q", "--", "-foo", "--ask") == [
        "--out=/scratch/Q",
        "--",
        "/docs/papers/-foo",
        "--ask",
    ]


def test_keep_mixed_order():
    assert resolve(
        "--network",
        "english",
        "--page",
        "a=/b",
        "--ask",
        "what?",
        "--read",
        "q.png",
        "--ask=--read",
        "--out",
        "Z",
        key="study",
    ) == [
        "--network=english",
        "--page=/docs/papers/a=/b",
        "--ask=what?",
        "--read=/docs/papers/q.png",
        "--ask=--read",
        "--out=/docs/papers/Z",
    ]
    assert resolve(
        "--page=/a", "--page=b", "--compare", "--read", "q", "--out", "d", key="volume"
    ) == [
        "--page=/a",
        "--page=/docs/papers/b",
        "--compare",
        "--read=/docs/papers/q",
        "--out=/docs/papers/d",
    ]


def test_bad_option_never_becomes_a_filename():
    for args in (("--out", "--answer"), ("--out",), ("--rea", "input"), ("--page=",)):
        with pytest.raises(SystemExit):
            resolve(*args)
