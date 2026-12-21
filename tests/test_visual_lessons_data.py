import json
from pathlib import Path
import pytest

from equisymbol.visual_dialogue import lesson_data as l, reading


def test_source_reloads_changed_files(tmp_path):
    x = tmp_path / "answers.jsonl"
    original = b"one image"
    p = tmp_path / "scan.png"
    p.write_bytes(original)
    items = [
        {"page": "scan.png", "question": "Why?", "answer": "Rain."},
        {"page_text": "text", "question": "哪天?", "answer": "周五", "phrase": True},
    ]
    x.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
    rows = l.Source(x)
    assert rows.identity == l.Source(x).identity
    assert len(rows) == 2 and rows[0] == (items[0] | {"page": original})
    assert rows[1]["page"] == "text" and rows[1]["answer"] == "周五"
    p.write_bytes(b"another")
    assert rows.identity != l.Source(x).identity
    with pytest.raises(ValueError, match="Picture changed"):
        rows[0]
    x.write_text(x.read_text().replace("哪天", "日期"))
    with pytest.raises(ValueError, match="Lesson changed"):
        rows[1]


def test_uses_real_packets(tmp_path):
    payload = reading.take("Tuesday").assets()["glyphs.eqg"]
    (tmp_path / "file.eqg").write_bytes(payload)
    x = tmp_path / "requests.jsonl"
    x.write_text(
        json.dumps(
            dict(
                question="What day?",
                question_image="file.eqg",
                answer_glyphs="file.eqg",
            )
        )
    )
    row = l.Source(x)[0]
    assert reading.take(row["pictured"]).spelling() == row["answer"] == "Tuesday"
    assert not isinstance(row["pictured"], (str, Path))


@pytest.mark.parametrize(
    "bad",
    [
        "{}",
        '{"question":"a","question":"b","answer":"3"}',
        '{"question":"a","page":"../outside","answer":"3"}',
        '{"question":"a","answer":1}',
        '{"question":"a","answer":"x","phrase":true}',
        '{"question":"a","page_text":"x","page":"a.jpg","answer":"3"}',
    ],
)
def test_rejects_ambiguity(bad):
    with pytest.raises(ValueError):
        l.parse(bad.encode())
