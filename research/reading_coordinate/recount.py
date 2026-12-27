"""Second tally from deposited glyphs, rather than endpoint comparisons."""

from io import BytesIO
from zipfile import ZipFile
from collections import Counter
import sys

from PIL import Image
import numpy as np
from equisymbol.visual_dialogue.print_run import recover
from research.united_reading import study as u
from . import study as a, release as r
from .study import c


def address(t):
    return (t["corpus"], t["i"], t["j"], t["face"], t["view"], t["mode"])


def draw(page, out, z):
    answer = out["png"]
    if answer is None:
        return None
    b = z.read(answer + ".png")
    assert c.digest(b) == answer
    with Image.open(BytesIO(b)) as ink:
        units = recover(ink, out["places"]).cells
    y = Image.new("RGB", page.size, "white")
    first, last = out["span"]
    for rectangle, tile in zip(out["passage"][first:last], units, strict=True):
        x = Image.fromarray(tile.pixels()[:, :, :3])
        assert x.tobytes() == page.crop(rectangle).convert("RGB").tobytes()
        y.paste(x, rectangle)
    return c.digest(y.tobytes())


def recalc(truth):
    labels = {}
    for key, h in truth.items():
        if key[0] == "screen":
            g = key[4]
            if key[5] == "erased":
                pool = ["erased"]
            elif g == "reference":
                pool = [g]
            else:
                pool = ["browser", g]
        else:
            pool = [key[0] + "_" + key[4]]
        for category in pool:
            row = labels.setdefault(category, {})
            row.setdefault(key[1], []).append(h)
    return labels


def check_arrays(group, reported, seed):
    deltas = []
    for part, rows in group.items():
        stats = reported[part]
        n = len(rows)
        assert n == stats["documents"] and sum(map(len, rows.values())) == stats["n"]
        counts = {
            k: np.array([[bool(x[k]) for x in rows[i]] for i in sorted(rows)])
            for k in a.ARMS
        }
        for k, yes in counts.items():
            assert int(yes.sum()) == stats["counts"][k]["exact"]
            assert int(yes.all(-1).sum()) == stats["counts"][k]["all_exact"]
        draw = np.random.default_rng(seed).integers(low=0, high=n, size=(10000, n))
        for name, d in stats["paired"].items():
            one, two = name.split("_")
            correct, other = counts[one], counts[two]
            assert (
                np.sum(correct & ~other) == d["gains"]
                and np.sum(other & ~correct) == d["losses"]
            )
            margins = correct.sum(-1) - other.sum(-1)
            assert abs(float(np.mean(margins) / correct.shape[1]) - d["delta"]) < 1e-12
            intervals = np.percentile(margins[draw].sum(1) / correct.size, [2.5, 97.5])
            deltas.extend(np.abs(intervals - d["interval"]).tolist())
    assert set(group) == set(reported) and max(deltas) < 1e-12
    return max(deltas), len(deltas) // 2


def main(pin):
    t, b = a.begin(
        "recount", a.R / "recount.py", a.path("result"), u.path("write"), *r.code()
    )
    data = a.load("result", pin)
    out = a.load("write", a.load("seal", data["seal"])["write"])
    rows = {address(x): x for x in c.consume(a.W / "grades.gz", data["rows"])}
    assert len(rows) == 2840
    values = {}
    packets = Counter()
    old = u.read(
        "write", "e49aa534234b63173d031008872857f6962bbf726eeda751b624d46e9238cac4"
    )
    historical = {
        x["source"]: x["arms"]["transfer"]
        for x in c.consume(u.W / "interval.gz", old["files"]["interval.gz"])
        if x["view"] == "normal"
    }
    changes = Counter()
    grid_n = 0
    with ZipFile(c.check(a.W / "images.zip", out["images"])) as archive:
        for (request, page), reply in zip(r.inputs(), r.saved(out), strict=True):
            key = address(request)
            assert address(reply) == key and key not in values
            target = rows.pop(key)
            assert target["source"] == request["source"] and target["masks"]
            if request["view"] == "grid":
                grid_n += 1
                before = historical[request["source"]]
                for arm, item in reply["arms"].items():
                    changes[arm] += int(
                        any(
                            before.get(field) != item.get(field)
                            for field in (
                                "passage",
                                "question",
                                "status",
                                "span",
                                "png",
                                "eqg",
                            )
                        )
                    )
            scores = {}
            for k in a.ARMS:
                d = reply["arms"][k]
                digest = draw(page, d, archive)
                if digest is not None:
                    packets[k] += 1
                scores[k] = digest in target["masks"]
                assert scores[k] == target["arms"][k]["correct"]
                assert d["status"] == target["arms"][k]["status"]
            values[key] = scores
    assert not rows and grid_n == 1100
    grouped = recalc(values)
    gap, m = check_arrays(grouped, data["summary"], a.SEED)
    assert m == 54 and sum(packets.values()) == a.load("seal", data["seal"])["packets"]
    # The gridded Basic control and the prior release use the very same weights.
    original = u.read("transfer", a.START)
    assert original["state"] == out["context"]
    approved = data["summary"]["browser"]["paired"]
    wins = {k for k, x in approved.items() if min(x["interval"]) > 0}
    eligible = []
    for label in ("count", "point"):
        if {label + "_glass", label + "_basic"} <= wins and all(
            np.mean(
                [
                    [r[label] * 1.0 - r["basic"] for r in row]
                    for row in grouped[doc + "_zoom"].values()
                ]
            )
            >= -0.03
            for doc in ("novels", "exams")
        ):
            eligible.append(label)
    assert bool({"count_point", "count_glass"} <= wins) == data["decision"]["count"]
    assert set(eligible) == {k for k, v in data["decision"]["eligible"].items() if v}
    assert (eligible[0] if eligible else None) == data["decision"]["photographs"]
    a.save(
        "recount",
        t,
        b,
        matched=True,
        result=pin,
        n=len(values) * len(a.ARMS),
        packets=packets,
        grid_previous=grid_n,
        grid_changed=changes,
        intervals=m,
        largest_error=gap,
        decision=data["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
