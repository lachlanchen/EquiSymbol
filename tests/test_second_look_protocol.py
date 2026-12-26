"""Physical paired-window and article-level grading fixtures."""

from itertools import product
import numpy as np

from research.second_look import grade, project, recount, study
from research.twin_print import draw
from equisymbol.visual_dialogue import change_field as change


def table(improved):
    flags = []
    old = {}
    for i, k, p, face, j in product(
        range(96), study.MODES, grade.PLACES, draw.LAYOUTS, range(2)
    ):
        x = i % 2 == 0 or (j == 0 and p == "first")
        if k == "predicted" and improved:
            x = True
        if p == "end" and k == "full":
            for name in ("original", "plane"):
                old[name, i, j, face] = dict(exact=x)
        flags.append(
            dict(
                view=k,
                article=i,
                question=j,
                layout=face,
                place=p,
                exact=x,
                eligible=True,
                natural=True,
                clear=True,
            )
        )
    return flags, old


def test_joint_rule():
    for v in [False, True]:
        data = grade.trial(*table(v))
        assert data["passed"] == v
        assert data["scores"]["predicted"]["eight"] == (96 if v else 48)
        assert data["scores"]["full"]["eight"] == 48
        assert len(data["intervals"]) == 6
        for k in ("last/eight", "full/eight", "full/end"):
            t = data["intervals"][k]
            assert t["delta"] == (0.5 if v else 0)
            assert t["gains"] == (48 if v else 0)


def test_window_check():
    sample = dict(
        passage="山不在高。" * 46,
        examples=[dict(question="何处？"), dict(question="何时？")],
    )
    detector = change.Model().eval()
    for face in draw.LAYOUTS:
        for p in grade.PLACES:
            masks = list(grade.location(sample, p, face))
            assert len(masks) == 2 and all(x.sum() > 0 for x in masks)
            if p == "first":
                assert all(np.flatnonzero(mask).max() < 96 for mask in masks)
            for j, q in enumerate(sample["examples"]):
                args = sample["passage"], q["question"], face
                raw = (
                    draw.page(*args)
                    if p == "end"
                    else project.prints.insert(*project.prints.fields(*args))
                )
                assert raw.height == len(masks[j])
                view = detector.read(raw)
                assert (view.top, view.mass) == recount.locate(raw, view.rows[::8])
                assert (
                    len(list(project.variants(dict(panel="pilot"), view, raw.height)))
                    == 1
                )
                assert (
                    len(
                        list(project.variants(dict(panel="reserved"), view, raw.height))
                    )
                    == 3
                )
