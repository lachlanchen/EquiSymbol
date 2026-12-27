"""Paired clocks and a fresh grade of the public calls after both complete releases."""

from io import BytesIO
import sys
import zipfile
import numpy as np
from PIL import Image
from equisymbol.visual_dialogue import reading, print_run
from . import study as s, panels, grade, clock, seal
from .study import c


def verify(arm, pin):
    d = s.load("clock-" + arm, pin)
    assert d["arm"] == arm and d["labels_opened"] is False
    rows = list(c.consume(clock.row_path(arm), d["files"]["ledger"]))
    assert len(rows) == 128
    with zipfile.ZipFile(c.check(clock.zip_path(arm), d["files"]["archive"])) as z:
        for i, r in enumerate(rows):
            if r["eqg"] is not None:
                phot = z.read(f"{i}.png")
                eqg = z.read(f"{i}.eqg")
                assert c.digest(phot) == r["png"] and c.digest(eqg) == r["eqg"]
                with Image.open(BytesIO(phot)) as f:
                    assert reading.opaque(eqg) == print_run.recover(f, r["places"])
            else:
                assert arm == "compact" and r["stop"] != "complete"
    return d, rows


def previous():
    before = {}
    for key, holder, file in (
        ("novels", grade.source_pin(s.BIPAR, s.BOOKS), grade.books.LEDGER),
        ("exams", grade.source_pin(s.EXAMS, s.TEST), grade.exams.LEDGER),
    ):
        for obj in c.consume(file, holder["ledger"]):
            if obj["arm"] == "plane" and obj.get("mode", obj.get("view")) == "normal":
                i = obj.get("i", obj.get("index"))
                j = obj["question"] if key == "novels" else obj["q"]
                face = obj.get("face", obj.get("layout"))
                before[key, i, j, face] = (obj["answer"], obj["stop"])
    assert len(before) == 1100
    return before


def summarize(rows, samples):
    def bounds(n, d):
        ratio = n.sum() / d.sum()
        boot = n[samples].sum(1) / d[samples].sum(1)
        return dict(
            estimate=float(ratio), interval=np.quantile(boot, [0.025, 0.975]).tolist()
        )

    t = np.asarray([[r["plane_s"], r["compact_s"]] for r in rows])
    result = bounds(*t.reshape(-1, 4, 2).sum(1).T)
    result.update(
        median=np.median(t, 0).tolist(),
        seconds=t.sum(0).tolist(),
        per_second=(len(t) / t.sum(0)).tolist(),
        reads=len(rows),
        correct={arm: sum(r[arm] for r in rows) for arm in ("plane", "compact")},
        matches={
            arm: sum(r[arm + "_match"] for r in rows) for arm in ("plane", "compact")
        },
    )
    return result


def main(result, plane, compact):
    t, b = s.begin(
        "cost",
        s.R / "clock.py",
        s.R / "clock_check.py",
        s.R / "grade.py",
        s.file("recount"),
        s.file("clock-plane"),
        s.file("clock-compact"),
        s.A / "clock.md",
    )
    report = s.load("recount", result)
    d, full = verify("plane", plane)
    e, small = verify("compact", compact)
    assert d["vision"] == e["vision"] and d["warming_image"] == e["warming_image"]
    gradebook = s.load("result", report["result"])
    closed = s.load("closed", gradebook["closed"])
    assert closed["vision"] == e["vision"]
    data, archive, plain = seal.closure(closed["plain"])
    selected, warm = clock.sample(data)
    assert warm == d["warming_image"]
    pages, answers, _, _ = grade.alternatives(closed, closed["plain"])
    first = {
        (r["corpus"], r["i"], r["j"], r["face"]): r["outputs"]["predict_normal"]
        for r in c.consume(grade.FLAGS, gradebook["observations"])
    }
    old = previous()
    out = []
    with zipfile.ZipFile(panels.PHOTOS) as source, zipfile.ZipFile(
        clock.zip_path("compact")
    ) as z:

        class Store:
            def read(self, path):
                return z.read(f"{index}." + path.split(".")[-1])

        for index, (row, a, f) in enumerate(zip(selected, full, small, strict=True)):
            assert all(a[k] == f[k] == v for k, v in row.items())
            key = tuple(row[k] for k in ("corpus", "i", "j", "face"))
            prior = first[key]
            same = (
                f["eqg"] == prior["sequence"]
                and f["png"] == prior["png"]
                and f["stop"] == prior["stop"]
            )
            assert same
            seal.recover(panels.photo(source, row["source"]), f["extra"], Store())
            correct = bool(
                a["extra"]["known"]
                and a["stop"] in c.STOP
                and grade.strip(a["text"]) in answers[key[:3]]
            )
            out.append(
                row
                | dict(
                    plane=correct,
                    compact=prior["exact"],
                    plane_match=(a["text"], a["stop"]) == old[key],
                    compact_match=same,
                    plane_s=a["seconds"],
                    compact_s=f["seconds"],
                    plane_stop=a["stop"],
                    compact_stop=f["stop"],
                    compact_png=f["png"],
                    plane_png=a["png"],
                )
            )
    rng = np.random.Generator(np.random.PCG64(20270102))
    samples = rng.integers(0, 16, (2, 10000, 16))
    both = np.concatenate((samples[0], samples[1] + 16), 1)
    stats = {
        key: summarize([r for r in out if r["corpus"] == key], samples[i])
        for i, key in enumerate(panels.SIZES)
    }
    stats["all"] = summarize(out, both)
    boards = [
        k["hot"]["boundary"][0].get("boards", [{}])[0].get("uuid") for k in (d, e)
    ]
    same_device = bool(boards[0] and boards[0] == boards[1])
    joules = [x["hot"]["joules"] for x in (d, e)]
    ratio = joules[0] / joules[1] if same_device and all(joules) else None
    eligible = bool(
        report["qualified"]
        and same_device
        and all(stats[k]["interval"][0] > 100 for k in panels.SIZES)
    )
    print("paired clocks", stats, "board", joules, flush=True)
    s.publish(
        "cost",
        t,
        b,
        recount=result,
        plane=plane,
        compact=compact,
        items=c.rows(s.A / "calls.jsonl.gz", out),
        seed=20270102,
        replicates=10000,
        order=["plane", "compact"],
        same_board=same_device,
        board_j=joules,
        interval_ratio=ratio,
        clocks=stats,
        speed_100=eligible,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
