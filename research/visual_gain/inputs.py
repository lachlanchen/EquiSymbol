"""Original training, assessment and implementation pins."""

from research.visual_dialogue import capture, common as c
from . import roster as q

PANEL = "8fe01c3084122a3ef2a30b329c278973561f09f0f5720af4091ed4ba3a4b4388"
ANSWERS = "26f7b9e7ddb3a88b3af8383a90df194ba8323916d00c7f8198d283adb173e8c2"
PREDICT = "7d3e3d8896e8733bbf9c84b6cf7d4d50cc328f3c2e1061b239418fad18bdbc2e"
EARLIER = "d34271b31a96c3c191c6770880592f966e75f4f1b0c8944ce7c12d68585610e9"
PREVIOUS = "acc3f21aa12806e01d4f2ea8afa99a8e9995c0098f4ed70b9bcc1f60a27f2066"
POPULATION = "f4850bf6474e42377ade1f7d5a645e4c4d2d2e24a26dc4284d21c2b36eb7bedd"
WEIGHT = q.W / "policy.f64"
CAL = ("untouched", "predict")
ARMS = CAL + ("adaptive",)


def bind(tensors):
    files, cases, arms = capture.matched(PANEL, ANSWERS, PREDICT)
    summary = c.read(q.E / "planes.json", tensors)
    assert summary["cohort"] == POPULATION
    files.update(summary["bindings"])
    files[str(q.E / "planes.json")] = tensors
    files[str(c.E / "freeze.json")] = EARLIER
    files[str(c.E / "result.json")] = PREVIOUS
    files.update(
        c.pins(
            (
                q.R / "inputs.py",
                q.R / "collect.py",
                q.R / "regress.py",
                c.M / "benefit.py",
                c.R / "grade.py",
            )
        )
    )
    c.verify(files)
    return files, cases, arms
