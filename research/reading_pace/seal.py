"""Byte and address checks on every pass without a reference join."""

from collections import Counter
import math
import sys
from zipfile import ZipFile

from research.reading_refocus import seal as pixels
from . import study as s, write
from .study import c


KEYS = (
    "source",
    "question_boxes",
    "status",
    "boxes",
    "hashes",
    "answer_boxes",
    "interval",
    "stop",
    "complete",
    "auto",
    "text",
    "error",
)


def identity(call):
    return call["arm"], call["form"], call["id"], call["question"]


def compare(stats, original, trial):
    assert identity(original) == identity(trial)
    stats["compared"] += 1
    changed = False
    for k in KEYS:
        if original.get(k) != trial.get(k):
            stats[k] += 1
            changed = True
    if changed:
        stats["changed"] += 1
    x, y = original["score"], trial["score"]
    if x is not None and y is not None:
        assert math.isfinite(x) and math.isfinite(y)
        stats["max_score_delta"] = max(stats["max_score_delta"], abs(x - y))
    elif x != y:
        stats["missing_score"] += 1


def responses(run):
    return c.consume(s.W / "replies.gz", run["files"]["replies.gz"])


def main(pin):
    t, b = s.begin(
        "seal",
        s.R / "seal.py",
        s.path("write"),
        s.refocus.R / "seal.py",
        s.cmrc.s.R / "seal.py",
    )
    run = s.read("write", pin)
    meta = run["meta"]
    assert s.admit(meta["review"], meta["focus"]) == meta
    by = {}
    used = set()
    stats = {
        f"{arm}/{form}": Counter(changed=0, max_score_delta=0.0, completed=0)
        for arm in meta["weights"]
        for form in s.FORMS
    }
    with s.cmrc.edition() as q, ZipFile(s.asset(run, "answers.zip")) as archive:
        d, rows = q.inputs(s.PRIOR)
        with q.archive(d, "media.zip") as pictures:
            for step, r in zip(
                write.queue(meta["weights"]), responses(run), strict=True
            ):
                lap, i, j, form, arm, method = step
                row = rows[i]
                req = row["questions"][j]
                expected = dict(
                    write.stock.address(row, req, arm, form), lap=lap, method=method
                )
                assert all(r[k] == v for k, v in expected.items())
                stat = stats[arm + "/" + form]
                if method == "standard":
                    assert not r["accelerated"]
                stat["calls"] += 1
                stat["accelerated"] += int(r["accelerated"])
                stat["completed"] += int(r["complete"])
                img = pixels.old.open_image(q.take(pictures, r["media"]))
                assert r["files"] == r["hashes"]
                used.update(r["files"].values())
                files = {k: q.take(archive, v) for k, v in r["files"].items()}
                stat["marks"] += pixels.valid(img, r, files)
                k = identity(r)
                if k in by:
                    compare(stat, by[k], r)
                else:
                    by[k] = r
        assert (
            used == set(archive.namelist())
            and len(used) == len(archive.namelist()) == run["entries"]
        )
    assert len(by) * 2 * s.REPEAT == run["calls"]
    assert all(
        x["calls"] == 192 * s.REPEAT * 2 and x["compared"] == 192 * (2 * s.REPEAT - 1)
        for x in stats.values()
    )
    s.publish(
        "seal",
        t,
        b,
        write=pin,
        verified=True,
        replies=run["calls"],
        checks=stats,
        files=run["files"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
