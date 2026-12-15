"""Independent CPU counts use the CPU parent on all eight older groups."""

import numpy as np
from research.line_context import objective, materials, host


def test_rotate():
    y = np.array([[1, 1, 6, 5, 0], [2, 3, 9, 5, 0], [2, 6, 2, 0, 9]], dtype="i4")
    g = objective.Rotation(y)
    v = materials.permutation(
        y.ravel(), [{"rotation": g.epoch(8125244 + 100003 + j)[1]} for j in range(16)]
    )
    assert v["sites"] == 10 and v["identities"] == 5 and v["singletons"] == 1


def test_host():
    data = []
    for group in ("earlier", "browser", "second"):
        for language in ("en", "zh"):
            for face in ("sans", "serif") if group == "earlier" else ("ming", "regular"):
                for i in range(512 if group == "earlier" else 256):
                    old = i < 109 if (group, language, face) == ("browser", "en", "ming") else True
                    data.append(
                        dict(
                            cohort=group,
                            unit=i % 256,
                            language=language,
                            face=face,
                            index=i,
                            split="test",
                            baseline=None
                            if group == "second"
                            else {"working": {"title": old, "record": True}},
                            reader={"working": {"title": True, "record": True}},
                        )
                    )
    for i in range(624):
        data.append(
            dict(
                cohort="paragraph",
                reader=dict(working={"compact_errors": 2}, compact_count=356 + int(i < 64)),
                baseline=dict(working={"compact_errors": 2}),
            )
        )
    assert host.operational(data, "print")["decision"]["qualified"]
    data[-1]["reader"]["working"]["compact_errors"] += 667
    x = host.operational(data, "print")["decision"]
    assert not x["qualified"] and not x["conditions"]["prose"]
