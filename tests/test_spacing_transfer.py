"""Joint panel and an independent interval computation on small fixtures."""

from itertools import product
from types import SimpleNamespace as S

from PIL import Image
import pytest
from research.spacing_transfer import grade, project, recount, seal, study as s
from research.visual_dialogue import common as c


def test_parity():
    n = 6
    docs = [(dict(id=i), ["a", "b"]) for i in range(n)]
    raw = []
    flags = []
    for arm, v, i, j, z in product(s.ARMS, grade.VIEWS, range(n), range(2), range(2)):
        face = grade.draw.LAYOUTS[z]
        exact = arm == "original" and v == "flow" and z == 0 or (i + j + z) % 3 == 0
        text = docs[i][1][j if exact else 1 - j]
        raw.append(
            dict(
                arm=arm,
                version=v,
                row=4 * i + 2 * j + z,
                case=i,
                stop=next(iter(c.STOP)),
                answer=" " + text,
                clear=True,
                size=2,
                steps=2,
                packet=text,
                visible=text,
            )
        )
        flags.append(
            dict(
                arm=arm,
                view=v,
                article=i,
                q=j,
                face=face,
                stop=True,
                clear=True,
                eligible=True,
                steps=2,
                packet=text,
                ink=text,
                limit=False,
                exact=exact,
                companion=not exact,
            )
        )
    info = grade.report(flags, n)
    assert recount.verify(info, raw, flags, docs) == 32
    assert info["replicated"]
    info["contrasts"]["affinity"]["fixed_cells"]["interaction"]["upper"] += 1e-6
    with pytest.raises(AssertionError):
        recount.verify(info, raw, flags, docs)


def test_both_layouts():
    for face in grade.draw.LAYOUTS:
        im = grade.draw.page("海洋和天空。", "天空是什么颜色？", face)
        rebuilt, order = project.moved(im)
        assert order.recover(rebuilt).tobytes() == im.tobytes()
    with pytest.raises(ValueError, match="patch limit"):
        project.moved(Image.new("RGB", (1536, 3000), "white"))


def test_missing():
    with pytest.raises(AssertionError):
        seal.check([S()])
