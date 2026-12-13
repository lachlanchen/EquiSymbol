from PIL import Image
import pytest
from radial.stream_folio import Glyph
from research.project_stream_reading_transfer import donors, target_images


def test_exchange_stays_within_task_language_and_corpus():
    cases = [
        dict(task=t, lang=language, origin=o, id="/".join((t, language, o, str(i))), unit=h, source=body)
        for t in ("read", "translate")
        for language in ("en", "zh")
        for o in ("a", "b")
        for i, (h, body) in enumerate([("a", "first"), ("a", "second"), ("b", "first"), ("c", "third")])
    ]
    donors(cases)
    assert cases[0]["donor"] == "read/en/a/3"
    for case in cases:
        assert case["donor"].rsplit("/", 1)[0] == case["id"].rsplit("/", 1)[0]
    with pytest.raises(ValueError):
        donors(cases[:2])


def test_missing_type_is_reported_not_transcribed():
    class Font:
        @staticmethod
        def cell(c):
            if c == "b":
                return None
            return Glyph.from_image(Image.new("L", (4, 4), 33))

    sheet, gaps = target_images("abab", Font())
    assert gaps == [1, 3] and len(sheet) == 4
    assert sheet.project() == "\ufffc" * 4
