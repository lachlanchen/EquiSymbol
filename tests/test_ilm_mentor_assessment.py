import numpy as np
from research import grade_ilm_mentor as g
from research import recount_ilm_mentor as c


def test_public_contract():
    assert len(g.run.NAMES) == 12
    assert set(g.run.NAMES) == set(c.IDS)
    assert len(set(g.run.FILES)) == 14
    assert g.DRAWS == 10000 and g.BOOT == 604211


def test_double_recount():
    rng = np.random.default_rng(1776)
    panel = []
    rec = {}
    for lang, n in (("en", 188), ("zh", 325)):
        here = []
        for j in range(n):
            for k in range(2):
                raw = rng.integers(2, size=(12, 3))
                item = dict(
                    article=str(j),
                    slot=k,
                    language=lang,
                    section="mixed",
                    view="mixed",
                    q_pixels=str(k),
                    p_pixels=str(j),
                )
                item["arms"] = {
                    name: dict(exact=bool(x), left=int(a), right=int(b + 2))
                    for name, (x, a, b) in zip(c.IDS, raw, strict=True)
                }
                panel.append(item)
                here.append((j * 6 + 2 + k, str(j), raw.reshape(4, 3, 3)))
        rec[lang] = here
    scored = g.simultaneous(panel, 211)
    for k, a in rec.items():
        checks = c.double(a)
        drift, n = c.verify(*checks, scored[k], draws=211)
        assert drift < 1.0e-14 and n == 3
        p = [d for d in panel if d["language"] == k]
        r = g.panel(p, 211)
        assert c.verify(*c.panels(a), r, draws=211)[1] == 3


def test_limits():
    def tests(m=0.01):
        return dict(
            tests={
                k: dict(ci=[m, 0.02])
                for k in [
                    "hidden-moved",
                    "hidden-detached",
                    "hidden-visible",
                    "hidden.intact-hidden.changed",
                ]
            }
        )

    cut = {k: tests() for k in [g.ZH, g.EN, g.DR, "mixed/mixed/zh", "mixed/mixed/en"]}
    erase = {k: tests() for k in ["extra/erased/zh", "mixed/erased/zh"]}
    for lower in [0.002, -0.009, -0.01]:
        both = {"zh": tests(lower)}
        a = g.criteria(cut, erase, both)
        assert a == c.switches(cut, erase, both)
        assert a["passed"] == (lower > -0.01)
    cut[g.ZH] = tests(0.0)
    assert not g.criteria(cut, erase, {"zh": tests()})["passed"]
