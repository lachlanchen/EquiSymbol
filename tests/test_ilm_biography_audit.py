"""Independent integer-window projection checks. No publisher files required."""

import numpy as np
from radial.ilm.regions import Grid
from research.ilm_biography_optics import teacher
from research.audit_biography_optics import scalar


def test_interval_projection():
    r = np.random.default_rng(60324)
    for n in [1, 2, 6, 29, 31, 32, 33, 65]:
        for rep in range(64):
            top = r.integers(0, 220, (n, 2))
            size = r.integers(1, 52, (n, 2))
            boxes = np.c_[top, top + size]
            if rep % 7 == 0:
                boxes[:] = boxes[0]
            lines = np.arange(n) // (n if rep % 2 == 0 else 15)

            def reference():
                a, b = r.uniform(0, 260, 2)
                w, h = r.uniform(0.01, 80, 2)
                return [a, b, a + w, b + h]

            truth = boxes[-1].tolist() if rep % 3 == 0 else reference()
            cells = [reference() for _ in range(4)]
            extra = r.uniform(0, 220, (6, 2)).tolist()
            label = dict(
                id="x", heading_box=truth, date_box=truth, heading_cells=cells, date_cells=cells
            )
            a = teacher(Grid(boxes, lines), label, extra)["date"]
            b = scalar(boxes.tolist(), lines.tolist(), truth, cells, extra)
            assert abs(a.pop("iou") - b.pop("iou")) < 1e-12
            assert a == b
