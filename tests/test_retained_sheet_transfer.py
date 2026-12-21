from copy import deepcopy
import numpy as np
import pytest
from PIL import Image
from equisymbol.visual_dialogue import site_estimator as e, reading_field as field
from research.retained_sheet import audit, emit


def test_every_condition():
    image = Image.fromarray(
        np.random.default_rng(345).integers(256, size=(216, 187), dtype=np.uint8)
    )
    rng = np.random.default_rng(23)
    for mode in e.MODES:
        shape = field.grid(image.size, e.DENSE.get(mode, 2560))
        a = rng.random((shape[0] * shape[1] + 1, 2)).astype(np.float32)
        a = (a / a.sum(0)).astype(np.float32)
        selection = e.choose(mode, shape, image=image, prediction=a)
        row = selection.record()
        audit.selection(mode, row, image)
        broken = deepcopy(row)
        broken["keep"][0] = broken["keep"][-1]
        with pytest.raises(AssertionError):
            audit.selection(mode, broken, image)
        if mode == "response":
            broken = deepcopy(row)
            broken["certificate"]["numerator"] = "42"
            with pytest.raises(ValueError):
                audit.selection(mode, broken, image)


def test_order_rotates():
    assert emit.order(0) == emit.order(7) == e.MODES
    for i in range(7):
        assert tuple(emit.order(j)[i] for j in range(7)) == emit.order(i)
