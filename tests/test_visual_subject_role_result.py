from collections import Counter, defaultdict
import json
import numpy as np
import pytest
from research.visual_subject_role import result as g, recount as r


def test_signed_coefficients():
    rng = np.random.default_rng(739)
    for a, b, c, e in rng.normal(size=(200, 4)):
        z = [float(a + s * b + t * c + s * t * e) for s in (1, -1) for t in (1, -1)]
        item = g.decomposition(z)
        assert [item[k] for k in "abce"] == pytest.approx([a, b, c, e])
        assert item["margin"] == pytest.approx(min(z[0], z[1], -z[2], -z[3]))
    assert g.decomposition([10.0, -2.0, 5.0, -4.0])["margin"] < 0
    assert g.decomposition([10.0, -2.0, 5.0, -4.0])["b"] > 0


def test_certificate_and_tie():
    probes = [
        dict(d=d, gap=d, mode=True, right=i != 3, nll=0.01)
        for i, d in enumerate([3.0, 2.0, -3.0, -2.0])
    ]
    assert g.four(probes)["certified"] and not g.four(probes)["all_titles"]
    stats = defaultdict(Counter)
    r.proofs(probes, stats)
    assert stats["certified"]["n"] == 1 and not stats["certified"]["all_titles"]
    for p in probes:
        p["nll"] = 0.0
    probes[-1].update(nll=np.log(2), mode=False)
    assert not g.four(probes)["certified"]
    with pytest.raises(AssertionError):
        g.four(probes[:3])


def sample(k=33):
    for i in range(k):
        n = i % 3 + 1
        for j in range(n):
            yield dict(
                cluster=k - i,
                group=1,
                point=int(i % 11 == 3),
                previous=int(i % 17 == 1),
                **{"global": int(i % 9 == 0), "local": int(i % 8 == 2)},
                reversed=0,
            )


def test_paired_uncertainty():
    cells = list(sample())
    pairs = [
        (r["cluster"], {k: v for k, v in r.items() if k != "cluster"}) for r in cells
    ]
    base = g.compare(cells)
    assert base["success"]["group"] == 66 and base["groups"] == 33
    d, data = r.paired(pairs[::-1], base)
    assert d < 1e-12 and data["group_minus_reversed"] == [1.0, 1.0]
    panel = {k: base for k in ("natural", "cross_zh", "cross_en", "retain")}
    assert g.decide(panel)["promote"]
    base["comparisons"]["group_minus_point"]["lo"] = 0
    assert not g.decide(panel)["promote"]


def test_all_units():
    items = []
    for part in ("natural", "cross", "retain"):
        for uid in range(5):
            for lang in ["zh"] if part == "natural" else ["zh", "en"]:
                for j in range(4 if part == "cross" else 2):
                    entry = dict(
                        nll=0.05,
                        mode=True,
                        d=5.0 if j < 2 else -3.0,
                        right=j != 3,
                        partner=j == 3,
                        within=True,
                        distance=0,
                        absent=False,
                        abstain=False,
                        replay_name=True,
                        replay_point=True,
                    )
                    items.append(
                        dict(
                            part=part,
                            group=uid,
                            source="major",
                            kind="reading",
                            multi=True,
                            nonfirst=True,
                            first=False,
                            last=True,
                            title=str(uid),
                            serif=bool(j % 2),
                            swap=bool(j % 2),
                            lang=lang,
                            present=bool(j % 2),
                            target=j // 2,
                            joint_full=False,
                            previous_full=False,
                            results=dict.fromkeys(g.s.READERS, entry),
                        )
                    )
    data = g.assess(items)
    json.dumps(data, allow_nan=False)
    assert not data["decision"]["promote"]
    assert data["relationships"]["zh"]["group"]["conditional"]["all_pairwise"]["n"] == 5
    assert data["panels"]["cross_en"]["success"]["group"] == 0
    assert data["panels"]["natural"]["success"]["group"] == 5
    assert data["panels"]["retain"]["n"] == 20
