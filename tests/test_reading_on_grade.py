from itertools import product
from io import BytesIO
from zipfile import ZipFile

from research.reading_on import grade as g, recount as a, release as r, origin
from research.reading_on.study import c


def test_myers_original_pictures():
    ink = a.marks(origin.paint("一二"))
    sequences = [x for i in range(5) for x in product(ink, repeat=i)]
    for x in sequences:
        for y in sequences:
            if x or y:
                assert a.similarity(x, y) == 1 - g.distance(x, y) / max(len(x), len(y))
            assert a.in_run(x, y) == g.part(x, y)
    assert a.similarity(ink * 160, ink * 120) == 0.75
    assert g.category(ink[::-1], ink, ()) == "dispersed"
    assert g.category(ink, ink[:1], ()) == "new"


def test_independent_recount():
    tiles = a.marks(origin.paint("水山林"))
    p = tiles[:2]
    q = tiles[1:2]
    cases = []
    for j in range(14):
        arms = {}
        group = (tiles[1:], p, p[::-1])[j % 3]
        for k, arm in enumerate(
            [*r.OUTPUTS, *(f + "/" + mode for f in r.o.FITS for mode in r.o.MODES[1:])]
        ):
            out = (p, p[:1], tiles, tiles[2:], ())[(j * 3 + k) % 5]
            rec = dict(
                stop="cap" if j % 4 == 3 else "eos",
                display=a.key(out),
                trace=[[0, i % 3] for i in range(len(out) + 1)],
            )
            refs = [group, tiles]
            arms[arm] = g.matches(out, rec, p, q, set(p), group, refs)
            assert arms[arm] == a.scoring(out, group, refs, p, q, set(p), rec)
        cases.append(
            dict(
                i=j,
                panel="historic",
                arms=arms,
                category=g.category(group, p, q),
                group="a",
                clean=j % 2 == 0,
            )
        )
    s = g.aggregate(cases + [d | dict(panel="additional") for d in cases])
    assert a.resample(cases, s["historic"])[0] == 60
    for out in (tiles, (), tiles * 21):
        payload, png, boxes = r.emit(b"".join(out))
        stream = BytesIO()
        rec = dict(display=a.key(out), boxes=boxes)
        with ZipFile(stream, "w") as z:
            for ext, data in (("png", png), ("eqg", payload)):
                rec[ext] = c.digest(data)
                z.writestr(rec[ext] + "." + ext, data)
        with ZipFile(stream) as z:
            assert a.display(z, rec) == out


def test_release_decision():
    values = {"draw": 58, "full": 83}
    sizes = {"follow": values, "fold": {"draw": 5, "full": 30}}
    raw = dict(
        n=512,
        paired={
            a + "_" + b: {
                "exact": {"interval": [0.01, 0.03]},
                "best_edit": {"interval": [-0.019, 0.08]},
            }
            for a, b in g.PAIRS
        },
        groups={
            "group/" + h: dict(summary={a: dict(exact=0) for a in r.o.FITS})
            for h in ["distributed_ink", "absent_content_ink"]
        },
    )
    results = {k: raw for k in r.o.PANELS}
    assert g.decision(results, sizes)["replace"]
    raw["paired"]["fold_follow"]["best_edit"]["interval"][0] = -0.02
    assert not g.decision(results, sizes)["replace"]
    raw["paired"]["follow_follow/other_q"]["exact"]["interval"][0] = 0.0
    assert not g.decision(results, sizes)["primary"]
