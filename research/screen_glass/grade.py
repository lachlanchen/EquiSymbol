"""Scoring by all source coordinates and observed ink. No calls to a model."""

from zipfile import ZipFile
from itertools import product
from collections import Counter
import sys
import numpy as np
from . import study as g, seal, collect, panels, glass
from .study import c

OUT = g.W / "grades.gz"


def exact(mask, photo, d):
    target = (mask != 255).any(2)
    need = int(target.sum())
    assert need > 0 and np.array_equal(photo[target], mask[target])
    if d["status"] != "complete":
        return False, False
    n = 0
    boxes = d["passage"]
    lo, hi = d["span"]
    selected = np.full_like(mask, 255)
    taken = np.zeros_like(target)
    hits = []
    bad = []
    for i, (x, y, w, h) in enumerate(boxes):
        p = photo[y:h, x:w]
        tx = target[y:h, x:w]
        ink = (p != 255).any(2)
        n += int(ink.sum())
        found = int(tx.sum())
        bad.append(int(ink.sum()) != found)
        hits.append(found)
        if lo <= i < hi:
            selected[y:h, x:w] = p
            taken[y:h, x:w] |= ink
    success = np.array_equal(selected, mask)
    # Adjacent per-line boxes must be disjoint, including after undoing zoom.
    # For an overlap, use counted support so duplicated marks earn no credit.
    whole = np.zeros_like(target)
    for x, y, w, h in boxes:
        whole[y:h, x:w] = True
    duplicates = int((whole & (photo != 255).any(2)).sum()) != n
    if duplicates:

        def possible(i, j):
            cover = np.zeros_like(target)
            for x, y, w, h in boxes[i:j]:
                cover[y:h, x:w] = True
            return (cover & target).sum() == need

        feasible = False
        for i, q in enumerate(hits):
            if q == 0 or bad[i]:
                continue
            j = i + 1
            while j < len(boxes) and j < i + 128 and not bad[j]:
                j += 1
            if possible(i, j):
                feasible = True
                break
    else:
        count = np.cumsum([0, *hits], dtype=np.int64)
        start = 0
        feasible = False
        for j, extra in enumerate(bad):
            if extra:
                start = j + 1
            if count[j + 1] - count[max(start, j + 1 - 128)] == need:
                feasible = True
                break
    assert np.array_equal(taken, target) == success and (feasible or not success)
    return bool(success), bool(feasible)


def answer(p, q, nom, view, source, renderer):
    span = (q["left"], q["right"])
    if view == "reference":
        assert glass.physical(p, q["text"]) == source
        return glass.target(p, q["text"], span)
    assert source == renderer.open(view, p, q["text"])
    assert c.digest(renderer.erase()) == nom["erased"]
    # The browser can leave neighbouring ink at a shared edge. The target
    # preserves the original colour, including that pixel (see shading.md).
    x = np.asarray(glass.read(source))
    h = np.asarray(glass.read(renderer.erase(span)))
    mask = np.any(h != x, axis=-1)
    assert mask.any()
    return np.where(mask[..., None], x, np.uint8(255))


def judge(arm, r, gold, photo, expected):
    d = r["response"]
    if arm == "plane":

        def clean(x):
            return "".join((x or "").split())

        ok = bool(
            r["eqg"]
            and d["valid"]
            and not d["unknown"]
            and clean(d["text"]) == clean(expected)
        )
        possible = None
    else:
        ok, possible = exact(gold, photo, d)
    return dict(
        correct=ok,
        possible=possible,
        eqg=r["eqg"],
        status=d["status"],
        seconds=r["seconds"],
    )


def outputs(spec):
    groups = {}
    for arm, h in spec["outputs"].items():
        release = g.read(arm, h)
        rows = list(seal.rows(arm, release))
        z = {(r["i"], r["j"], r["view"], r["mode"]): r for r in rows}
        assert len(z) == len(rows)
        groups[arm] = z
    return groups


def evaluate(data, groups):
    plan = g.read("reservation", data["reservation"])
    base = list(c.consume(g.W / "addresses.gz", plan["files"]["addresses.gz"]))
    rows = c.consume(panels.ROOT / "index.gz", data["files"]["index.gz"])
    with ZipFile(
        c.check(panels.ROOT / "photos.zip", data["files"]["photos.zip"])
    ) as images, glass.browser() as (renderer, details):
        assert details == data["renderer"]
        for k, row in enumerate(rows):
            i, j = row["i"], row["j"]
            assert k == 2 * i + j
            sample = base[i]
            case = plan["cases"][i]
            p = sample["p"]
            q = sample["questions"][j]
            assert (
                sample["i"] == i
                and c.digest(p) == case["passage"]
                and c.digest(q["text"]) == case["questions"][j]
            )
            for view in g.VIEWS:
                source = row["views"][view]
                raw = images.read(source["source"] + ".png")
                assert c.digest(raw) == source["source"]
                gold = answer(p, q, source, view, raw, renderer)
                verdict = {}
                for mode in ("source", "erased"):
                    h = source[mode]
                    if not h:
                        continue
                    photo = np.asarray(seal.image(images, h))
                    for arm, archive in groups.items():
                        if mode == "erased" and arm == "plane":
                            continue
                        rec = archive.pop((i, j, view, mode))
                        assert rec["source"] == h
                        verdict[arm + ("_erased" if mode == "erased" else "")] = judge(
                            arm, rec, gold, photo, p[q["left"] : q["right"]]
                        )
                yield dict(
                    i=i,
                    j=j,
                    doc=case["rank"],
                    view=view,
                    source=source,
                    mask=c.digest(gold.tobytes()),
                    verdict=verdict,
                )
            if (k + 1) % 16 == 0:
                print(k + 1, "questions graded", flush=True)
    assert all(not d for d in groups.values())


def comparison(x, y, ranks):
    delta = x.astype(int) - y.astype(int)
    ci = np.quantile(delta[ranks].mean(1), [0.025, 0.975])
    return dict(
        gain=int(sum(delta > 0)),
        loss=int(sum(delta < 0)),
        mean=float(delta.mean()),
        interval=ci.tolist(),
    )


def aggregate(items, n):
    order = list(product(range(n), (0, 1), g.VIEWS))
    assert [(r["i"], r["j"], r["view"]) for r in items] == order
    matrix = {}
    totals = {}
    for arm in (*collect.ARMS, "basic_erased", "adapted_erased"):
        m = n * 2
        views = {}
        pairs = {}
        vectors = []
        for view in g.VIEWS:
            if view == "reference" and arm.endswith("erased"):
                continue
            z = [r["verdict"][arm] for r in items if r["view"] == view]
            flags = np.array([q["correct"] for q in z], dtype=bool).reshape(n, 2)
            v = flags.all(1)
            pairs[view] = v
            vectors.append(flags)
            views[view] = dict(
                correct=int(flags.sum()),
                questions=m,
                pairs=int(v.sum()),
                possible=sum(q["possible"] for q in z) if arm != "plane" else None,
                stops=Counter(q["status"] for q in z),
            )
        both = pairs["sans"] & pairs["ming"]
        v = np.stack(vectors[-2:], axis=-1)
        totals[arm] = dict(
            views=views,
            success=int(both.sum()),
            documents=n,
            correct=int(v.sum()),
            questions=v.size,
        )
        matrix[arm] = dict(**pairs, screens=both)
    ranks = np.random.Generator(np.random.PCG64(g.BOOT)).integers(n, size=(10000, n))
    differences = {}
    for k in ("basic", "plane"):
        differences[k] = {
            v: comparison(m, matrix[k][v], ranks) for v, m in matrix["adapted"].items()
        }
    active = matrix["adapted"]["screens"]
    old = matrix["basic"]["screens"]

    def first(a):
        return next((r["doc"] for r in items if a[r["i"]]), None)

    condition = dict(
        minimum=4 * int(active.sum()) >= n,
        positive=differences["basic"]["screens"]["interval"][0] > 0,
        erased=totals["adapted_erased"]["correct"]
        <= 0.05 * totals["adapted_erased"]["questions"],
        print=differences["basic"]["reference"]["mean"] >= -0.05,
    )
    supported = all(condition.values())
    return dict(
        totals=totals,
        difference=differences,
        first=dict(
            gain=first(active & ~old), loss=first(~active & old), failure=first(~active)
        ),
        gates=condition,
        supported=supported,
        parity=supported and differences["plane"]["screens"]["interval"][0] > -0.05,
    )


def main(pin, audit):
    t, b = g.begin(
        "result",
        g.R / "grade.py",
        g.R / "seal.py",
        g.R / "collect.py",
        g.R / "panels.py",
        g.R / "glass.py",
        g.receipt("seal"),
        g.receipt("shading"),
        g.A / "shading.md",
    )
    spec = g.read("seal", pin)
    evidence = g.read("shading", audit)
    assert evidence["seal"] == pin
    exceptions = [q for q in evidence["failures"] if q["changed"]]
    assert len(exceptions) == 4 and sum(q["changed"] for q in exceptions) == 6
    assert all(q["delta"] == 0.0 and q["extra"] == q["missed"] == 0 for q in exceptions)
    source = g.read("panels", spec["panel"])
    rows = list(evaluate(source, outputs(spec)))
    ledger = c.rows(OUT, rows)
    result = aggregate(list(c.consume(OUT, ledger)), spec["documents"])
    print(
        "screens",
        [(k, v["success"], v["correct"]) for k, v in result["totals"].items()],
        result["gates"],
        flush=True,
    )
    g.publish(
        "result",
        t,
        b,
        seal=pin,
        shading=audit,
        rows=ledger,
        documents=spec["documents"],
        seed=g.BOOT,
        draws=10000,
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
