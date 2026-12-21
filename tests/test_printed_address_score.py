import numpy as np
from PIL import Image
from research.printed_address import result, recount, study as s, emit
from equisymbol.visual_dialogue import print_location as m


def test_bounds_and_area():
    rng = np.random.default_rng(5)
    hw = (4, 8)
    w, h = 163, 152
    src = dict(grid=hw, size=[w, h], box=[8, 3, 124, 89])
    for _ in range(40):
        z = rng.normal(size=(32, 5)).astype(np.float32)
        pick = m.locate(z, hw, src["size"])
        raw = emit.cache.hexdata(z, "<f4")
        data = {
            "logits": dict(distribution=raw, absolute=raw),
            "maps": {
                a: dict(box=b)
                for a, b in zip(
                    ["distribution", "absolute", "peak", "absolute_peak"],
                    [pick.box, pick.box, pick.peak, pick.peak],
                    strict=True,
                )
            },
        }
        recount.verify_address(data, src)
        record = result.certificate(data, src, "absolute")
        assert record["slack"] >= -1.0e-10
        mask = emit.patch(Image.new("RGB", src["size"]), rng.normal(size=hw))
        for region in (mask, dict(box=pick.box)):
            expected = recount.score(recount.raw(region, src), src, True)
            assert expected == result.evaluate(region, src, True)


def test_cluster_draws():
    ids = [str(j // 2) for j in range(31)]
    rows = []
    for i in range(31):
        v = {}
        for j, k in enumerate(s.VIEWS):
            exact = i % 3 == 0
            readings = {}
            for q, model in enumerate(s.MODELS):
                hit = (j + q + i) % 3 == 0
                score = {f: i / 31.0 for f in result.FIELDS}
                score.update(hit=hit, joint=hit and exact)
                readings[model] = score
            v[k] = dict(
                credit=float(exact),
                exact=exact,
                finished=True,
                spatial=readings,
                diagnostics={k: dict(loss=0.01) for k in m.RULES},
            )
        rows.append(dict(views=v, image=ids[i]))
    cols = result.bootstrap(ids, [result.shifts(r) for r in rows], draws=315)
    checks = dict(views=result.summary(rows), n=31, photos=16, comparisons=cols)
    assert recount.rebuild(rows, checks, 315) < 1e-12
    assert not result.decision(cols)["passed"]
