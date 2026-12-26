"""Only the authenticated, complete joint answer record can reach the keys."""

from collections import Counter
from itertools import product
import sys
import numpy as np

from research.visual_dialogue import common as c
from research.parallel_pages.grade import marks
from research.spacing_transfer import grade as earlier, seal as historic, study as older
from research.twin_print import draw, grade as twin
from . import study as s, seal, project


DRAWS = 10000
GRADES = s.W / "grades.jsonl.gz"


def restore(pin):
    closed = s.read("sealed", pin)
    reading, data = seal.read(closed["write"])
    assert reading["inputs"] == closed["inputs"] and closed["cases"] == data["cases"]
    table = s.read("selection", data["selection"])
    assert table["available"] and table["n"] == data["questions"]
    with project.Cache(data) as cache:
        raw = list(seal.walk(cache, reading["report"], pixels=False))
        assert len(raw) == closed["cases"]
        assert Counter(r["record"]["stop"] for r in raw) == closed["stops"]
        poses = {(r["row"], r["view"]): r for r in raw}
        assert len(poses) == sum(len(t["variants"]) for t in cache.turns)
        return closed, table, poses, cache.turns


def grades(table, poses, turns):
    keys = {k["id"]: k for k in c.consume(s.KEYS, table["keys"])}
    for i, r in enumerate(c.consume(s.PLANS, table["plans"])):
        k = keys[r["id"]]
        assert k["id"] == c.digest(f"rhythm/{s.SEED}/{r['subject']}/{r['index']}")
        assert k["subject"] == r["subject"] and k["index"] == r["index"]
        gold = "ABCD".index(k["answer"])
        for j in range(2):
            idx = 2 * i + j
            t = turns[idx]
            assert t["row"] == idx and t["source"] == k["id"] and t["reverse"] == j
            replies = {}
            for mode, v in t["variants"].items():
                p = poses[idx, mode]
                assert p["id"] == t["id"] and p["n"] == len(v["ids"])
                assert p["images"] == [q["rgb"] for q in v["planes"]]
                replies[mode] = dict(
                    **marks(p["record"], gold, j), packet=p["packet"], positions=p["n"]
                )
            yield dict(
                subject=r["subject"],
                ordinal=r["ordinal"],
                question=r["id"],
                reverse=j,
                answers=replies,
                views=t["views"],
            )


def question_scores(rows):
    scores = {}
    statistics = {}
    detector = {}
    for face in (*s.FACES, "text"):
        keys = s.VARIANTS if face != "text" else ("raw",)
        for how in keys:
            key = face + "/" + how
            source = [
                r["answers"][
                    r["views"][face]["paths"][how] if face != "text" else "text"
                ]
                for r in rows
            ]
            both = np.array([z["correct"] for z in source], dtype=int).reshape(-1, 2)
            scores[key] = both.prod(1)
            statistics[key] = dict(
                pairs=int(scores[key].sum()),
                questions=int(len(both)),
                answers=len(source),
                forward=int(both[:, 0].sum()),
                reverse=int(both[:, 1].sum()),
                **{
                    k: sum(z[k] for z in source)
                    for k in ("correct", "positions", "closed", "cap", "valid")
                },
            )
        if face == "text":
            continue
        views = [r["views"][face] for r in rows]
        label = 1 if face != "proportional" else -1
        residual = (
            np.array([(v["decision"]["margin"] - label) ** 2 for v in views])
            .reshape(-1, 2)
            .sum(1)
        )
        base = scores[face + "/raw"]
        pred = scores[face + "/automatic"]
        perfect = scores[face + ("/raw" if label < 0 else "/forced")]
        assert np.all(perfect - pred <= residual + 1e-12)
        detector[face] = dict(
            n=len(views),
            positive=sum(v["decision"]["positive"] for v in views),
            shifted=sum(v["paths"]["raw"] != v["paths"]["automatic"] for v in views),
            rotated=sum(v["rotated"] > 0 for v in views),
            views=Counter(v["decision"]["view"] for v in views),
            before=sum(v["source_area"] for v in views),
            after=sum(np.prod(v["decision"]["size"]).item() for v in views),
            always=sum(v["force_area"] for v in views),
            gains=int((pred > base).sum()),
            losses=int((pred < base).sum()),
            layout_minus_detector=int((perfect - pred).sum()),
            bound=float(residual.sum()),
        )
    for key in s.VARIANTS:
        scores["grids/" + key] = (scores["square/" + key] + scores["jpeg/" + key]) / 2
    return scores, statistics, detector


def paired(scores, groups):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    parts = {sub: np.flatnonzero(groups == sub) for sub in s.SUBJECTS}
    assert all(24 <= len(ids) <= 32 for ids in parts.values())
    draws = {sub: rng.choice(ids, size=(DRAWS, len(ids))) for sub, ids in parts.items()}
    report = {}
    for face, (u, v) in product(
        (*s.FACES, "grids"),
        (("automatic", "raw"), ("forced", "raw"), ("automatic", "forced")),
    ):
        delta = scores[face + "/" + u] - scores[face + "/" + v]
        values = np.mean([delta[x].mean(1) for x in draws.values()], axis=0)
        report[face + "/" + u + "-" + v] = dict(
            delta=float(np.mean([delta[q].mean() for q in parts.values()])),
            ci=np.quantile(values, [0.025, 0.975]).tolist(),
        )
    return report


def compare(old_pin, grade_pin, detector):
    meta, rows = historic.restore(old_pin)
    result = older.read("result", grade_pin)
    assert result["sealed"] == old_pin
    _, _, targets, *_ = twin.inputs(meta["twin"])
    assert list(c.consume(earlier.LEDGER, result["ledger"])) == list(
        earlier.assess({(r["arm"], r["version"], r["row"]): r for r in rows}, targets)
    )
    flags = {
        (r["article"], r["q"], r["face"], r["view"]): r
        for r in c.consume(earlier.LEDGER, result["ledger"])
        if r["arm"] == "original"
    }
    maps = {(r["row"], r["version"]): r for r in rows if r["arm"] == "original"}
    counts = {k: Counter() for k in draw.LAYOUTS}
    allfour = []
    for i, (src, _) in enumerate(targets):
        hits = []
        for j, (q, face) in enumerate(product(range(2), draw.LAYOUTS)):
            page = draw.page(src["passage"], src["examples"][q]["question"], face)
            view, _, d = detector.read(page)
            code = "raw" if twin.draw_hash(page) == twin.draw_hash(view) else "flow"
            assert maps[4 * i + j, code]["source"] == twin.draw_hash(view)
            chosen = flags[i, q, face, code]
            a = flags[i, q, face, "raw"]
            tally = counts[face]
            tally.update(
                n=1,
                positive=int(d["positive"]),
                shifted=int(code == "flow"),
                before=int(a["exact"]),
                after=int(chosen["exact"]),
                gain=int(chosen["exact"] > a["exact"]),
                loss=int(chosen["exact"] < a["exact"]),
                reply_changed=int(chosen["packet"] != a["packet"]),
            )
            hits.append(chosen["exact"])
        allfour.append(all(hits))
    return dict(
        earlier=old_pin,
        grades=grade_pin,
        counts=counts,
        allfour=sum(allfour),
        articles=len(targets),
    )


def main(pin, prior, score):
    t = s.begin("result")
    closed, table, cells, turns = restore(pin)
    rows = list(grades(table, cells, turns))
    assert len(rows) == table["n"] * 2
    votes, totals, views = question_scores(rows)
    topics = np.array([r["subject"] for r in rows[::2]])
    sub = {
        k: question_scores([r for r in rows if r["subject"] == k])[1]
        for k in s.SUBJECTS
    }
    intervals = paired(votes, topics)
    tests = dict(
        grids=intervals["grids/automatic-raw"]["ci"][0] > 0,
        proportional=intervals["proportional/automatic-raw"]["ci"][0] > -0.03,
        detects=all(
            views[k]["positive"] >= 0.9 * views[k]["n"] for k in ("square", "jpeg")
        ),
        protects=views["proportional"]["positive"] <= 0.05 * len(rows),
        transposed=sum(v["rotated"] for v in views.values()) <= 0.05 * 3 * len(rows),
    )
    historic_result = compare(prior, score, project.model(table))
    bound = closed["bindings"] | s.bind(
        s.path("sealed"),
        s.R / "grade.py",
        "research/parallel_pages/grade.py",
        older.R / "grade.py",
        older.R / "seal.py",
        older.path("sealed"),
        older.path("result"),
    )
    s.publish(
        "result",
        t,
        bound,
        sealed=pin,
        subjects=sub,
        views=views,
        totals=totals,
        intervals=intervals,
        tests=tests,
        recommend=all(tests.values()),
        transfer=historic_result,
        seed=s.SEED,
        draws=DRAWS,
        ledger=c.rows(GRADES, rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
