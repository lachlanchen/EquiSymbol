"""Exact returned ink on the original screens and two sizes of each label sheet."""

from collections import Counter, defaultdict
import sys
import numpy as np
from PIL import Image
from equisymbol.visual_dialogue.ink import visual_hash
from research.screen_glass import grade as old
from research.source_cuts import study as cut
from research.ink_span import sheets, grade
from research.whole_intervals import grade as whole
from research.united_reading import study as united
from . import study as a, release as r
from .study import g, c, s


def screen(report):
    groups = {k: {} for k in a.ARMS}
    for row in r.saved(report):
        if row["corpus"] != "screen":
            continue
        for key, value in row["arms"].items():
            item = {k: v for k, v in row.items() if k != "arms"}
            ident = row["i"], row["j"], row["view"], row["mode"]
            assert ident not in groups[key]
            groups[key][ident] = item | dict(
                response=value, eqg=value["eqg"], seconds=value["seconds"]
            )
    data = g.read("panels", r.PANEL)
    initial = cut.read("result", a.CUTS)
    previous = c.consume(cut.W / "grades.gz", initial["rows"])
    for entry, was in zip(old.evaluate(data, groups), previous, strict=True):
        assert all(
            entry[k] == was[k] for k in ("doc", "view", "i", "j", "source", "mask")
        )
        for mode, suffix in (("source", ""), ("erased", "_erased")):
            if not entry["source"][mode]:
                continue
            yield dict(
                corpus="screen",
                face=entry["view"],
                view=entry["view"],
                i=entry["i"],
                j=entry["j"],
                mode=mode,
                source=entry["source"][mode],
                masks=[entry["mask"]],
                arms={k: entry["verdict"][k + suffix] for k in a.ARMS},
            )


def masks(page, marks, locations, large):
    seen = set()
    for start, stop in locations:
        gold = Image.new("RGB", page.size, "white")
        for mark in marks[start:stop]:
            gold.paste(page.crop(mark.box), mark.box)
        if large:
            gold = r.zoom(gold)
        raw = np.asarray(gold)
        h = c.digest(raw.tobytes())
        if h not in seen:
            seen.add(h)
            yield h, raw


def books(report):
    historic = united.w.read("result", united.ORIGINALS[0])
    pages, labels, *_ = whole.join(historic["closed"])
    obs = (x for x in r.saved(report) if x["corpus"] != "screen")
    for doc, page in enumerate(pages):
        key, i = page["corpus"], page["i"]
        for j in range(2):
            for face in s.STYLES:
                image, layout = sheets.form(page["passage"], page["queries"][j], face)
                assert visual_hash(image) == page["hashes"][j][face]["normal"]
                marks = [q for q in layout if q.role == 1]
                accepted = grade.targets(marks, labels[key, i, j])
                truth = [len(marks), sum(m.role == 3 for m in layout)]
                for view in ("grid", "zoom"):
                    event = next(obs)
                    assert (key, i, j, face, view) == tuple(
                        event[k] for k in ("corpus", "i", "j", "face", "view")
                    )
                    shown = image if view == "grid" else r.zoom(image)
                    assert event["pixels"] == visual_hash(shown)
                    photo = np.asarray(shown.convert("RGB"))
                    target = list(masks(image, marks, accepted, view == "zoom"))
                    assert target
                    answers = {}
                    for arm, out in event["arms"].items():
                        checks = [old.exact(mask, photo, out) for _, mask in target]
                        answers[arm] = dict(
                            correct=any(x[0] for x in checks),
                            possible=any(x[1] for x in checks),
                            eqg=out["eqg"],
                            status=out["status"],
                            seconds=out["seconds"],
                            counts=[len(out["passage"]), len(out["question"])],
                        )
                    yield {k: v for k, v in event.items() if k != "arms"} | dict(
                        masks=[h for h, _ in target], counts=truth, arms=answers
                    )
        if (doc + 1) % 20 == 0:
            print(doc + 1, "documents", flush=True)
    assert next(obs, None) is None


def part(row):
    if row["corpus"] == "screen":
        if row["view"] == "reference":
            return "reference"
        return "browser" if row["mode"] == "source" else "erased"
    return row["corpus"] + "_" + row["view"]


def group(items):
    result = {}
    for key, rows in items.items():
        rows = sorted(rows, key=lambda x: (x["i"], x["j"], x["face"]))
        n = len(set(x["i"] for x in rows))
        w = len(rows) // n
        assert all(v == w for v in Counter(x["i"] for x in rows).values())
        assert n in (64, 182, 93) and w in (2, 4)
        matrix = {}
        summary = {}
        ranks = np.random.Generator(np.random.PCG64(a.SEED)).integers(
            n, size=(10000, n)
        )
        for k in a.ARMS:
            results = [x["arms"][k] for x in rows]
            values = np.array([int(x["correct"]) for x in results])
            matrix[k] = values
            extra = {}
            if "counts" in rows[0]:
                delta = np.array([r["counts"] for r in results]) - np.array(
                    [x["counts"] for x in rows]
                )
                extra = dict(
                    same_lengths=int((delta == 0).all(1).sum()),
                    total_absolute_length_error=np.abs(delta).sum(0).tolist(),
                )
            summary[k] = dict(
                exact=int(values.sum()),
                possible=sum(int(x["possible"]) for x in results),
                completed=sum(x["status"] == "complete" for x in results),
                all_exact=int(values.reshape(n, w).all(1).sum()),
                **extra,
            )
        comparisons = {}
        for first, second in (
            ("count", "point"),
            ("count", "glass"),
            ("count", "basic"),
            ("point", "glass"),
            ("point", "basic"),
            ("glass", "basic"),
        ):
            d = matrix[first] - matrix[second]

            def example(sign):
                for j in np.flatnonzero(d == sign):
                    return {
                        f: rows[j][f] for f in ("corpus", "i", "j", "face", "source")
                    }

            diff = d.reshape(n, w).mean(1)
            comparisons[first + "_" + second] = dict(
                delta=float(diff.mean()),
                gains=int((d > 0).sum()),
                losses=int((d < 0).sum()),
                interval=np.quantile(diff[ranks].mean(1), [0.025, 0.975]).tolist(),
                first_gain=example(1),
                first_loss=example(-1),
            )
        result[key] = dict(documents=n, n=len(rows), counts=summary, paired=comparisons)
    return result


def decisions(t):
    d = t["browser"]["paired"]

    def win(k):
        return d[k]["interval"][0] > 0

    count = win("count_point") and win("count_glass")
    eligible = {}
    for arm in ("count", "point"):
        eligible[arm] = (
            win(arm + "_glass")
            and win(arm + "_basic")
            and all(
                t[k + "_zoom"]["paired"][arm + "_basic"]["delta"] >= -0.03
                for k in ("novels", "exams")
            )
        )
    return dict(
        count=count,
        eligible=eligible,
        photographs=next((z for z in ("count", "point") if eligible[z]), None),
        known="basic",
    )


def main(pin):
    t, b = a.begin(
        "result",
        a.R / "grade.py",
        a.path("seal"),
        *r.code(),
        s.R / "sheets.py",
        s.R / "grade.py",
        g.R / "grade.py",
        united.w.R / "grade.py",
        cut.path("result"),
    )
    fixed = a.load("seal", pin)
    assert fixed["passed"]
    report = a.load("write", fixed["write"])
    ledger = list(screen(report))
    ledger.extend(books(report))
    assert len(ledger) == 2840
    groups = defaultdict(list)
    for x in ledger:
        groups[part(x)].append(x)
        if part(x) == "browser":
            groups[x["view"]].append(x)
    summary = group(groups)
    h = c.rows(a.W / "grades.gz", ledger)
    decision = decisions(summary)
    print(
        "results",
        [(k, [v["counts"][z]["exact"] for z in a.ARMS]) for k, v in summary.items()],
        decision,
        flush=True,
    )
    a.save(
        "result",
        t,
        b,
        seal=pin,
        screen_reference=a.CUTS,
        rows=h,
        summary=summary,
        decision=decision,
        seed=a.SEED,
        draws=10000,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
