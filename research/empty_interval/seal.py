"""Check both complete output streams on original pixels before the dev join."""

import sys
from collections import Counter
import math
import zipfile
from research.ink_span.seal import recover
from . import write, study as n
from .study import c, s


def issued(row, k, thresholds):
    answer = row["answer"]
    if answer["status"] != "complete":
        return answer["status"]
    if k in ("always", "original"):
        return "complete"
    threshold = 0.0 if k == "zero" else thresholds[k]
    score = row["scores"]["empty" if k == "zero" else k]
    return "complete" if score > threshold else "empty"


def check(record):
    cal = record["split"] == "calibration"
    assert not record["annotations_joined"]
    ledger, storage = write.artifacts(record["stage"])
    meta = n.read("roster", record["roster"])
    data = write.book(record["split"], meta)
    assert len(data) == record["requests"]
    outputs = c.consume(ledger, record["ledger"])
    actors = ("new",) if cal else ("original", "new")
    members = set()
    tally = Counter()
    with zipfile.ZipFile(c.check(storage, record["pixels"])) as z:
        for actor in actors:
            methods = ("always",) if cal else write.policies(actor)
            for identity, page, _ in write.photos(data):
                r = next(outputs)
                assert r["model"] == actor and all(
                    r[k] == v for k, v in identity.items()
                )
                assert r["actions"] == {
                    k: issued(r, k, record["thresholds"]) for k in methods
                }
                a = r["answer"]
                status = a["status"]
                tally[actor + "_calls"] += 1
                if status == "unprintable":
                    assert page is None and not r["scores"] and len(a) == 1
                    continue
                assert page is not None
                if status == "window_limit":
                    assert len(a["passage"]) + len(a["question"]) > 509
                    assert (
                        all(
                            a[k] is None
                            for k in ("eqg", "png", "places", "score", "span")
                        )
                        and not r["scores"]
                    )
                    continue
                tiles = recover(page, a, z)
                if not tiles:
                    assert not r["scores"] and status != "complete"
                    continue
                tally[actor + "_tiles"] += tiles
                m = r["scores"]
                assert (
                    a["score"] == m["energy"]
                    and a["span"] == m["span"]
                    and m["confidence"] <= 0.0
                )
                assert all(math.isfinite(x) for k, x in m.items() if k != "span")
                assert m["empty"] == m["energy"] - m["background"]
                members.update(a[k] + "." + k for k in ("eqg", "png"))
        assert next(outputs, None) is None and sorted(members) == sorted(z.namelist())
    assert all(tally[k + "_calls"] == 2 * len(data) for k in actors)
    return dict(tally)


def trusted(h):
    d = n.read("closed", h)
    assert d["closed"] and not d["joined"]
    r = n.read("vision", d["vision"])
    assert r["policy"] == d["policy"]
    q = n.read("thresholds", r["policy"])
    assert q["thresholds"] == r["thresholds"] and q["fit"] == r["fit"]
    assert q["qualified"]
    ledger, storage = write.artifacts("vision")
    c.check(ledger, r["ledger"])
    c.check(storage, r["pixels"])
    return r


def paths():
    return [
        n.R / "seal.py",
        n.R / "write.py",
        s.R / "seal.py",
        "equisymbol/visual_dialogue/reading.py",
        "equisymbol/visual_dialogue/print_run.py",
        "radial/stream_folio.py",
    ]


def main(pin):
    t, b = n.begin("closed", *paths(), n.path("vision"), n.path("thresholds"))
    d = n.read("vision", pin)
    q = n.read("thresholds", d["policy"])
    assert (
        d["split"] == "dev"
        and q["thresholds"] == d["thresholds"]
        and q["fit"] == d["fit"]
    )
    counts = check(d)
    print("verified", counts, flush=True)
    n.emit(
        "closed",
        t,
        b,
        vision=pin,
        policy=d["policy"],
        counts=counts,
        closed=True,
        joined=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
