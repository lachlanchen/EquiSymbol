import torch
import pytest
from equisymbol.visual_dialogue import prompt
from research.follow_ink import serve, individual
from test_follow_ink_grade import check


def test_cell_authentication():
    plane = prompt.Plane(torch.zeros((4, 1536)), (1, 2, 2))
    p = prompt.Prompt((prompt.IMAGE_ID, 6), (plane,))
    serve.check_prompt(p, p)
    with pytest.raises(ValueError):
        serve.check_prompt(p, prompt.Prompt((prompt.IMAGE_ID, 4), (plane,)))
    z = plane.values.clone()
    z[3, 4] = 1e-10
    with pytest.raises(ValueError):
        serve.check_prompt(p, prompt.Prompt(p.ids, (prompt.Plane(z, plane.grid),)))


def test_article_first():
    items = []
    for lang, n in (("en", 64), ("zh", 40)):
        for i in range(n * 2):
            answer = {}
            for a in ("public", "write"):
                answer[a] = {}
                for v in serve.VIEWS:
                    good = a == "write" and i < n and v != "exchanged"
                    if v == "exchanged" and i == 0 and a == "write":
                        good = True
                    answer[a][v] = dict(
                        check("今A" if good else "x"), same=True, same_image=True
                    )
            items.append(dict(lang=lang, key=i // 2, answers=answer))
    r = individual.study(items, "write")
    assert r["passed"]
    assert r["languages"]["en"]["write"]["primary"] == 31
    assert r["languages"]["zh"]["write"]["primary"] == 19
    assert r["mean"]["delta"] == pytest.approx((19 / 40 + 31 / 64) / 2)
