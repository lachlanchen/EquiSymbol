import pytest
from research.optical_scale import replay as r, recount
from itertools import product


def fixture():
    xs = []
    for i, (k, j, v, h) in enumerate(product(r.STRATA, range(4), r.VIEWS, range(2))):
        ns = {
            m: {
                t: int((1 + o) * 1000000 * (2 - jx)) + i * i
                for o, t in enumerate(r.TIMES)
            }
            for jx, m in enumerate(r.SYSTEMS)
        }
        xs.append(
            dict(
                collection=k,
                view=v,
                first=r.SYSTEMS[(h + j) % 2],
                slot=h,
                article=j,
                page=(k, j, v),
                ns=ns,
                drift={"interval": dict(items=1, differences=0, maximum=0.0)},
                positions=16,
                same={"crop": True},
                fingerprints=dict(reference="a", lift="a"),
            )
        )
    return xs


def test_integer_recount_and_damaged_record():
    rows = fixture()
    data = dict(
        **r.summary(rows),
        unit="article",
        seed=20270129,
        replicates=10000,
        strata=r.STRATA,
    )
    report = recount.verify(data, rows)
    assert (
        report["decision"]["passed"]
        and report["calls"] == 128
        and report["images"] == 32
    )
    rows[-1]["ns"]["reference"]["export"] += 100
    with pytest.raises(AssertionError):
        recount.verify(data, rows)


def test_no_tradeoff_for_wrong_pixels():
    rows = fixture()
    rows[0]["same"]["crop"] = False
    assert r.summary(rows)["decision"] == dict(
        equivalent=False, faster=True, passed=False
    )
