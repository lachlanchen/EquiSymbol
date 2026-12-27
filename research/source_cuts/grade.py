"""One matched comparison and an independent source-mask tally."""

from zipfile import ZipFile
import sys
import numpy as np
from research.screen_glass import panels, seal, grade, recount, glass
from . import study as a
from .study import c, g

SEED = 20270107


def summary(events):
    rows = sorted(
        [x for x in events if x["view"] != "reference"],
        key=lambda x: (x["i"], x["j"], x["view"]),
    )
    assert len(rows) == 256
    intervals = {}
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(64, size=(10000, 64))
    for key in ("possible", "correct"):

        def get(arm):
            return np.array([v["verdict"][arm][key] for v in rows], dtype=int)

        original, current = get("basic"), get("adapted")
        different = current - original

        def first(meaning):
            return next(
                (x["doc"] for x, v in zip(rows, different) if v == meaning), None
            )

        means = different.reshape(64, 4).mean(1)
        intervals[key] = dict(
            previous=int(original.sum()),
            source=int(current.sum()),
            gain=int(sum(different > 0)),
            loss=int(sum(different < 0)),
            n=256,
            mean=float(means.mean()),
            interval=np.quantile(means[draws].mean(1), [0.025, 0.975]).tolist(),
            first_gain=first(1),
            first_loss=first(-1),
        )
    return intervals


def translated(record):
    keys = {
        "basic": "previous",
        "basic_erased": "previous_erased",
        "adapted": "source",
        "adapted_erased": "source_erased",
        "plane": "plane",
    }
    for k in ("totals", "difference"):
        record[k] = {keys[a]: v for a, v in record[k].items()}
    return record


def grade_all(pin):
    t, b = a.begin("result")
    out = a.read("outputs", a.read("seal", pin)["outputs"])
    old, prior, source = a.previous()
    hand = grade.outputs(prior)
    hand["basic"] = hand["adapted"]
    hand["adapted"] = {(r["i"], r["j"], r["view"], r["mode"]): r for r in a.rows(out)}
    entries = list(grade.evaluate(source, hand))
    result = translated(grade.aggregate(entries, 64))
    for k, p in (
        ("previous", "adapted"),
        ("previous_erased", "adapted_erased"),
        ("plane", "plane"),
    ):
        assert result["totals"][k] == old["totals"][p]
    ledger = c.rows(a.W / "grades.gz", entries)
    changes = summary(entries)
    print(changes, flush=True)
    a.emit(
        "result",
        t,
        b,
        seal=pin,
        previous=a.PREVIOUS,
        rows=ledger,
        draws=10000,
        seed=SEED,
        paired=changes,
        option=bool(changes["possible"]["interval"][0] > 0),
        **result,
    )


def possible(pixel, photo, rec):
    # Independent two-colour prefix sums over the ORIGINAL pixels.
    # Every mark inside the output must be an answer mark.
    if rec["status"] != "complete":
        return False
    used = np.zeros(pixel.shape, dtype=bool)
    ink = (photo != 255).any(2)
    need = int(pixel.sum())
    paid = 0
    trail = [0]
    for i, (x, y, w, h) in enumerate(rec["passage"]):
        old = used[y:h, x:w]
        assert not (ink[y:h, x:w] & old).any()
        old[:] = 1
        mask = pixel[y:h, x:w]
        trail.append(trail[-1] + int(mask.sum()))
        if (ink[y:h, x:w] & ~mask).any():
            paid = i + 1
        if trail[-1] - trail[max(paid, len(trail) - 129)] == need:
            return True
    return False


def check(pin):
    t, b = a.begin("recount")
    report = a.read("result", pin)
    out = a.read("outputs", a.read("seal", report["seal"])["outputs"])
    _, prior, source = a.previous()
    meta = g.read("reservation", source["reservation"])
    cases = list(c.consume(g.W / "addresses.gz", meta["files"]["addresses.gz"]))
    answers = {(r["i"], r["j"], r["view"], r["mode"]): r for r in a.rows(out)}
    count = 0
    audit = []
    with ZipFile(
        c.check(panels.ROOT / "photos.zip", source["files"]["photos.zip"])
    ) as photos, ZipFile(
        c.check(a.W / "outputs.zip", out["files"]["outputs.zip"])
    ) as returned, glass.browser() as (renderer, info):
        assert info == source["renderer"]
        for r in c.consume(a.W / "grades.gz", report["rows"]):
            i, j, v = r["i"], r["j"], r["view"]
            text = cases[i]["p"]
            q = cases[i]["questions"][j]
            raw = photos.read(r["source"]["source"] + ".png")
            target, _ = recount.paints(v, renderer, text, q, raw)
            visible = None
            if v != "reference":
                erased = renderer.erase((q["left"], q["right"]))
                visible = (
                    np.asarray(glass.read(erased)) != np.asarray(glass.read(raw))
                ).any(2)
            for mode in ("source", "erased"):
                if v == "reference" and mode == "erased":
                    continue
                ans = answers.pop((i, j, v, mode))
                photo = seal.image(photos, ans["source"])
                exact = recount.recover(returned, photo, ans) == target
                entry = r["verdict"][
                    "adapted" if mode == "source" else "adapted_erased"
                ]
                assert exact == entry["correct"]
                if visible is not None:
                    assert (
                        possible(visible, np.asarray(photo), ans["response"])
                        == entry["possible"]
                    )
                count += 1
            audit.append(r)
    assert count == 640 and not answers
    previous = list(c.consume(g.W / "grades.gz", a.previous()[0]["rows"]))
    for x, y in zip(previous, audit, strict=True):
        assert all(x[k] == y[k] for k in ("i", "j", "doc", "view", "mask"))
        assert x["verdict"]["adapted"] == y["verdict"]["basic"]
    records = summary(audit)
    # Draw whole documents and count successes by summing integers first.
    rng = np.random.Generator(np.random.PCG64(SEED))
    sets = rng.choice(np.arange(64), size=(10000, 64))
    for k, detail in records.items():
        vec = np.zeros(64, dtype=np.int64)
        for x in audit:
            if x["view"] != "reference":
                vec[x["i"]] += int(x["verdict"]["adapted"][k]) - int(
                    x["verdict"]["basic"][k]
                )
        assert (
            np.percentile(vec[sets].sum(1) / 256, [2.5, 97.5]).tolist()
            == detail["interval"]
        )
    assert records == report["paired"]
    a.emit(
        "recount",
        t,
        b,
        result=pin,
        previous=a.PREVIOUS,
        responses=count,
        availability=512,
        matched=True,
        seed=SEED,
        paired=records,
    )


if __name__ == "__main__":
    (grade_all if sys.argv[1] == "grade" else check)(sys.argv[2])
