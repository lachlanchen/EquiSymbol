"""Independent optical and table regrouping check, with a histogram bootstrap."""

import sys
import unicodedata
import numpy as np
from equisymbol import language
from equisymbol.visual_dialogue import reading_edition
from . import study as s
from .study import c


def norm(txt):
    return " ".join(unicodedata.normalize("NFKC", txt).casefold().split())


def main(pin):
    t = s.begin("recount")
    report = s.read("result", pin)
    sealed = s.read("sealed", report["sealed"])
    data = s.read("data", sealed["data"])
    bound = s.bind(
        s.R / "recount.py", s.path("result"), s.path("sealed"), s.path("data")
    )
    ids = {}
    for row in c.consume(s.PANEL, data["files"]["panel"]):
        for j, q in enumerate(row["questions"]):
            ids[q["id"]] = (row["ordinal"], j)
    labels = {r["id"]: r for r in c.consume(s.KEY, data["files"]["key"])}
    assert ids.keys() == labels.keys() and report["arms"] == list(s.ARMS)
    n = report["tables"]
    scores = np.full((n, 2, 4), -1, dtype=np.int64)
    subset = np.full((n, 2), -1)
    flags = {arm: dict(complete=0, cap=0) for arm in s.ARMS}
    ledger = list(c.consume(s.MARKS, report["marks"]))
    assert len(ledger) == 8 * n
    for i, r in enumerate(c.consume(s.REPLIES, sealed["trace"])):
        x, y = ids[r["id"]]
        z = s.ARMS.index(r["arm"])
        item = labels[r["id"]]
        subset[x, y] = int(item["cell"])
        assert scores[x, y, z] == -1
        dest = s.OUTPUT / str(i)
        answer = language._receive(
            c.check(dest / "answer.eqg", r["files"]["answer.eqg"]).read_bytes()
        )
        displayed, _ = reading_edition.printed(answer)
        assert c.digest(displayed) == r["files"]["answer.png"]
        done = r["stopped"] in ("stop", "close") and not answer.unidentified
        if done:
            assert r["text"] == "".join(answer.characters)
        assert r["complete"] == done
        correct = done and norm("".join(answer.characters)) == norm(item["answer"])
        assert correct == ledger[i]["hit"] and ledger[i]["id"] == r["id"]
        flags[r["arm"]]["complete"] += int(done)
        flags[r["arm"]]["cap"] += int(r["stopped"] == "cap")
        scores[x, y, z] = int(correct)
    assert (
        scores.min() >= 0
        and (scores == np.array([a["scores"] for a in report["vectors"]])).all()
    )
    assert subset.tolist() == [a["found"] for a in report["vectors"]]
    assert flags == report["stops"]
    for cat, choose in (("cell", 1), ("other", 0)):
        mask = subset == choose
        item = report["groups"][cat]
        assert item["n"] == int(mask.sum())
        for j, arm in enumerate(s.ARMS):
            assert item["correct"][arm] == int(scores[:, :, j][mask].sum())
    assert report["draws"] == 10000 and report["seed"] == 1200491
    rng = np.random.default_rng(1200491)
    frequencies = np.array(
        [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(10000)],
        dtype=np.int32,
    )
    intervals = 0
    for kind, v in (("answer", scores), ("pair", scores.prod(axis=1, keepdims=True))):
        result = report["results"][kind]
        size = n * v.shape[1]
        assert size == result["n"]
        for j, arm in enumerate(s.ARMS):
            assert result["correct"][arm] == v[:, :, j].sum()
            if j == 2:
                continue
            d = v[:, :, 2] - v[:, :, j]
            check = result["paired"][arm]
            assert check["gains"] == (d > 0).sum() and check["losses"] == (d < 0).sum()
            assert check["difference"] == d.sum() / size
            a = np.sort((frequencies @ d.sum(1)) / size)
            borders = (
                0.025 * a[249] + 0.975 * a[250],
                0.975 * a[9749] + 0.025 * a[9750],
            )
            np.testing.assert_allclose(borders, check["interval"], atol=2e-14, rtol=0)
            intervals += 1
    success = all(
        p["interval"][0] > 0 for p in report["results"]["answer"]["paired"].values()
    )
    assert success == report["results"]["improved"]
    s.publish(
        "recount",
        t,
        bound,
        passed=True,
        result=pin,
        packets=scores.size,
        tables=n,
        intervals=intervals,
        improved=success,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
