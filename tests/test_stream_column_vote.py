from radial.stream_column_vote import Survey, sample_indices, han
from PIL import Image
from types import SimpleNamespace
import pytest


def test_indices_and_histogram():
    assert sample_indices(48) == list(range(48))
    for n in (64, 113, 114, 397):
        assert len(set(sample_indices(n))) == 48
        assert all(0 <= x < n for x in sample_indices(n))
    with pytest.raises(ValueError):
        sample_indices(20)
    assert han("水") and han("𠮷") and han("金")
    assert not any(map(han, ("", "a", "十月", "1", "，", None)))
    assert Survey(76, 0.70, 0.8, 36).accept(0.75)
    assert not Survey(76, 0.70, 0.8, 35).accept(0.75)
    assert not Survey(76, 0.70, None, None).accept(0.6)


def test_skip_classifier_if_spacing_already_rejected():
    from radial.stream_column_vote import Route

    rt = Route(SimpleNamespace(), level=0.55, direction=1.1)
    v, marks = rt.survey(Image.new("L", (120, 90), 240))
    assert not marks and not v.accept(0.4)
