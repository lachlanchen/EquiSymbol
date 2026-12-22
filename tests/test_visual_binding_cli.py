from types import SimpleNamespace
from PIL import Image
import pytest
from equisymbol import read_title as c


class NoOpening:
    selector = None
    mode = "replace"

    def locate(self, picture):
        item = c.v.eye.Opening(None, "mixed", (0, 1), ((10, 15), (35, 15)), (0, 54))
        return {"replace": item}, dict(labels=[0, 54], roles=[0.0, 1.0], odds=0.1)


def test_drawing_overlay_does_not_touch_question():
    pic = Image.new("RGB", (50, 30), "white")
    stream = SimpleNamespace(picture=lambda: pic)
    answer, d = c.choose(NoOpening(), None, stream)
    actual = answer.answer(None, pic)
    assert actual.status == "unread_title" and actual.reply is None
    view = c.marked(pic, actual.opening)
    assert view.tobytes() != pic.tobytes()
    assert d["request"] == c.ink.visual_hash(pic)
    assert d["evidence"] == {"odds": 0.1}
    with pytest.raises(ValueError):
        answer.answer(None, view)


def test_empty_result_includes_exact_question_not_a_fallback_answer():
    result, marked, decision = c.read(NoOpening(), None, "abc")
    assert result.record["status"] == "unread_title"
    assert set(result.files) == {"input/glyphs.eqg", "question.png"}
    assert result.record["request"] == decision["request"]
    assert result.files["question.png"] != marked
