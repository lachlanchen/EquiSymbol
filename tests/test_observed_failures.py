from types import SimpleNamespace
import pytest

from equisymbol.observed_failures import Camera
from equisymbol.local_glance import Camera as Archived


def test_empty_is_a_complete_failure_and_retains_next_image():
    class Probe(Camera):
        def __init__(self):
            self.step, self.mode, self.camera = 2, "look", object()

        def prepare(self, image):
            if not image:
                raise ValueError("More proposals than observed columns")
            if image < 0:
                raise TypeError("Unhandled model fault")
            return SimpleNamespace(
                read=lambda k, m: (k, m), pack=lambda x, c, f: (x, c, f)
            )

    camera = Probe()
    missing, valid = list(camera.read([0, 32]))
    assert (
        missing.reading is None
        and not missing.lines
        and missing.reason == "More proposals than observed columns"
    )
    assert valid == next(Archived.read(camera, [32]))
    assert valid == (32, camera.camera, (2, "look"))
    with pytest.raises(TypeError, match="Unhandled"):
        list(camera.read([-1]))
