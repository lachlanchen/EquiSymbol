from copy import deepcopy
import pytest
from research.repeated_quotation import replay as r, recount as q


def sample():
    rows = []
    for j in range(32):
        calls = {}
        for k, factor in zip(r.ROUTES, [2, 3, 1]):
            cache = 0 if k == "rescaled" else j + 1
            times = [
                dict(selection=3 + factor * j, export=9 + factor * (j + t))
                for t in (0, 1)
            ]
            calls[k] = dict(
                prints=["one", "two"],
                same_files=[True] * 2,
                same_output=[True] * 2,
                queries_ns=times,
                open_ns=cache,
                optical_bytes=2 * cache,
                ns=r.totals(cache, times),
            )
        rows.append(
            dict(
                collection=r.prior.STRATA[j // 8],
                article=(j % 8) // 2,
                view=r.prior.VIEWS[j % 2],
                baseline=[dict(reference=s, lift=s) for s in ("one", "two")],
                order=[r.ROUTES[(i + j) % 3] for i in range(3)],
                runs=calls,
            )
        )
    return rows


def test_count_cost_once_and_count_every_request():
    rows = sample()
    result = r.statistics(rows)
    assert result["passed"] and q.audit(rows, result)["passed"]
    rows[3]["baseline"][1]["reference"] = "changed"
    a = r.statistics(rows)
    assert a["faster"] and not a["exact"] and not q.audit(rows, a)["passed"]
    bad = deepcopy(a)
    bad["comparisons"]["cached"]["pair"]["interval"][0] += 0.0001
    with pytest.raises(AssertionError):
        q.audit(rows, bad)
    rows[2]["runs"]["reduced"]["open_ns"] += 1
    with pytest.raises(AssertionError):
        q.audit(rows, a)


def test_article_rank_is_local_to_each_collection():
    rows = sample()
    assert len({(r["article"], r["view"]) for r in rows}) == 8
    assert r.statistics(rows)["images"] == 32
    rows[8]["collection"] = rows[0]["collection"]
    with pytest.raises(AssertionError):
        r.statistics(rows)


def test_faster_repeat_is_not_sufficient():
    rows = sample()
    for row in rows:
        a = row["runs"]["reduced"]
        a["open_ns"] += 500
        a["ns"] = r.totals(a["open_ns"], a["queries_ns"])
    result = r.statistics(rows)
    assert result["comparisons"]["cached"]["later"]["ratio"] > 1
    assert result["exact"] and not result["faster"]
    assert not q.audit(rows, result)["passed"]
