import pytest
from research.survey_reader.display import verify_artifacts
from research.visual_dialogue import common as c


def test_overlapping_names_require_an_independent_identical_browser_payload(tmp_path):
    (tmp_path / "fig.png").write_bytes(b"screen")
    raw = dict(
        screens={"fig": c.digest(b"screen")}, downloads={"fig.png": c.digest(b"answer")}
    )
    with pytest.raises(ValueError):
        verify_artifacts(tmp_path, raw)
    (tmp_path / "other.png").write_bytes(b"answer")
    raw["downloads"]["other.png"] = c.digest(b"answer")
    assert verify_artifacts(tmp_path, raw) == {"fig.png": "other.png"}
    (tmp_path / "other.png").write_bytes(b"wrong")
    with pytest.raises(ValueError):
        verify_artifacts(tmp_path, raw)
