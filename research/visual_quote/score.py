"""Area of the original answer under a model-selected window. Unit of resampling is an article."""

from itertools import zip_longest
import math
import sys
import numpy as np

from equisymbol.visual_dialogue import visual_quote as v
from research.follow_ink import project, paper
from .study import (
    R,
    E,
    W,
    ARMS,
    PANELS,
    VIEWS,
    SEED,
    previous,
    receipt,
    publish,
    start,
    c,
)
from . import closure, read


def area(box):
    x, y, r, b = box
    if min(x, y) < 0 or r <= x or b <= y:
        raise ValueError("Invalid area")
    return (r - x) * (b - y)


def capture(boxes, window):
    """Exact sum of clipped character areas. Deduplicate shared grapheme rectangles."""
    x, y, r, b = window
    chars = set(boxes)
    size = sum(map(area, chars))
    total = sum(
        max(0, min(x2, r) - max(x1, x)) * max(0, min(y2, b) - max(y1, y))
        for x1, y1, x2, y2 in chars
    )
    if not size or not 0 <= total <= size:
        raise ValueError("Empty target")
    return total, size


def axis(size, n, width, a, b):
    count = n - width + 1
    x = np.arange(count, dtype=np.int64)
    p = x * size // n
    q = ((x + width) * size + n - 1) // n
    return int(np.maximum(0, np.minimum(b, q) - np.maximum(a, p)).sum())


def random_expectation(boxes, size, grid):
    # Cartesian product of admissible corner positions. E[horizontal * vertical]
    # factors for a fixed character, including outward pixel rounding at the edges.
    h, w = grid
    xsteps = min(w, 7)
    ysteps = min(h, 3)
    count = (h - ysteps + 1) * (w - xsteps + 1)
    total = sum(
        axis(size[0], w, xsteps, x, r) * axis(size[1], h, ysteps, y, b)
        for x, y, r, b in set(boxes)
    )
    return total / (count * sum(map(area, set(boxes))))


def regions(sheet, doc, ref, grid, codec):
    if doc["key"] != ref["key"] or len(ref["sites"]) != 2:
        raise ValueError("Missing answer addresses")
    h, w = grid
    result = []
    for sites in ref["sites"]:
        a, b = sites[0]
        boxes = tuple(sorted(set(sheet.boxes[a:b])))
        _, pieces = paper.targets(sheet, (1, 2 * h, 2 * w), doc["page"], [a, b], codec)
        full = capture(boxes, (0, 0, *sheet.image.size))
        if not full[0] or full[0] != full[1] or not pieces:
            raise ValueError("Unmeasured answer")
        result.append((boxes, {i for i, p in pieces[0] if p > 0}))
    return result


def proposal(weights, size):
    pos, mass = v.window(weights)
    return dict(
        box=list(v.bounds(size, weights.shape, pos)),
        mass=mass,
        peak=int(np.argmax(weights)),
    )


def compare(answers, guesses, size):
    boxes = [p["box"] for p in guesses]
    scores = []
    for j, (chars, indices) in enumerate(answers):
        own, n = capture(chars, boxes[j])
        other, m = capture(chars, boxes[1 - j])
        if n != m:
            raise ValueError("Changed target area")
        scores.append(
            dict(
                **guesses[j],
                covered=own,
                partner=other,
                area=n,
                own_fraction=own / n,
                crop_fraction=area(boxes[j]) / math.prod(size),
                first=guesses[j]["peak"] in indices,
                half=2 * own >= n,
                all=own == n,
                better=own > other,
                ok=(2 * own >= n and own > other),
            )
        )
    return dict(
        ok=all(p["ok"] for p in scores), moved=boxes[0] != boxes[1], questions=scores
    )


def decoded(fd, r, a):
    p = r["arms"][a]
    h, w = r["grid"]
    fd.seek(p["offset"])
    img = fd.read(4 * h * w)
    if c.digest(img) != p["weights"]:
        raise ValueError("Changed region map")
    x = proposal(np.frombuffer(img, "<f4").reshape(h, w), r["size"])
    if x["box"] != p["box"] or x["mass"] != p["mass"]:
        raise ArithmeticError("Stale window")
    return dict(**x, png=p["png"])


def labels(name, source):
    if name == "earlier":
        return project.material(
            previous.receipt("sources", source["earlier"]), "references"
        )
    if name != "further":
        raise ValueError(name)
    return list(c.consume(W / "references.jsonl.gz", source["private"]["references"]))


def measure(panel, arms, docs, gold, info, first):
    codec = project.partner_bytes()
    row = {
        (r["row"], r["view"]): r for r in closure.records(info) if r["panel"] == panel
    }
    if len(row) != len(docs) * 4:
        raise ValueError("Missing request")
    with (read.ROOT / read.FILES[1]).open("rb") as fd:
        for i, (doc, ref) in enumerate(zip_longest(docs, gold)):
            sheet = project.picture_page(doc, False)
            grid = row[2 * i, VIEWS[0]]["grid"]
            answers = regions(sheet, doc, ref, grid, codec)
            size = sheet.image.size
            base = dict(
                lang=doc["lang"],
                key=doc["key"],
                grid=grid,
                size=list(size),
                random=[random_expectation(x, size, grid) for x, _ in answers],
            )
            for view in VIEWS:
                pair = [row[2 * i + j, view] for j in range(2)]
                if any(
                    r["grid"] != grid
                    or r["size"] != list(size)
                    or r["key"] != doc["key"]
                    or r["id"] != q["id"]
                    for r, q in zip(pair, doc["questions"], strict=True)
                ):
                    raise ValueError("Reference joined to wrong source")
                out = {}
                for a in arms:
                    proposals = [
                        decoded(fd, r, a)
                        if a in ARMS
                        else proposal(first[r["row"], view, a].reshape(grid), size)
                        for r in pair
                    ]
                    out[a] = compare(answers, proposals, size)
                yield dict(**base, index=i, view=view, methods=out)


def describe(group, a):
    r = [x["methods"][a] for x in group]
    q = [v for p in r for v in p["questions"]]
    return dict(
        articles=len(r),
        questions=len(q),
        success=sum(v["ok"] for v in r),
        different=sum(v["moved"] for v in r),
        first_cell=sum(v["first"] for v in q),
        half=sum(v["half"] for v in q),
        complete=sum(v["all"] for v in q),
        exceeds_other=sum(v["better"] for v in q),
        individual=sum(v["ok"] for v in q),
        mean_capture=math.fsum(v["own_fraction"] for v in q) / len(q),
        mean_page_fraction=math.fsum(v["crop_fraction"] for v in q) / len(q),
    )


def intervals(means, draw, arms):
    out = {}

    def entry(p, d):
        lo, hi = np.percentile(d, [2.5, 97.5])
        return dict(point=float(p), low=float(lo), high=float(hi))

    for i, a in enumerate(arms):
        record = {
            b: entry(means[i] - means[j], draw[:, i] - draw[:, j])
            for j, b in enumerate(arms)
            if j != i
        }
        out[a] = dict(success=entry(means[i], draw[:, i]), minus=record)
    return out


def results(lines, arms, panels, panel):
    rng = np.random.Generator(np.random.PCG64(SEED))
    report = {}
    core = {view: [] for view in VIEWS}
    for name, langs in PANELS:
        for lang in langs:
            docs = [d for d in panels[name] if d["lang"] == lang]
            n = len(docs)
            if not n or len(set(x["title"] for x in docs)) != n:
                raise ValueError("Missing independent articles")
            js = rng.integers(0, n, size=(10000, n))
            if name != panel:
                continue
            report[lang] = {}
            for view in VIEWS:
                group = [r for r in lines if r["lang"] == lang and r["view"] == view]
                if [x["key"] for x in group] != [d["key"] for d in docs]:
                    raise ValueError("Invalid resampling units")
                samples = np.asarray(
                    [[r["methods"][a]["ok"] for a in arms] for r in group], np.uint8
                )
                avg = samples.mean(0)
                draws = samples[js].mean(1)
                if lang in ("en", "zh"):
                    core[view].append((avg, draws))
                report[lang][view] = dict(
                    page_pixels=float(np.mean([math.prod(x["size"]) for x in group])),
                    merged_cells=float(np.mean([math.prod(x["grid"]) for x in group])),
                    expected_random_capture=float(
                        np.mean([r["random"] for r in group])
                    ),
                    full_image_capture=1.0,
                    methods={a: describe(group, a) for a in arms},
                    paired=intervals(avg, draws, arms),
                )
        if name == panel:
            break
    aggregate = {
        view: intervals(
            np.mean([x[0] for x in order], axis=0),
            np.mean([x[1] for x in order], axis=0),
            arms,
        )
        for view, order in core.items()
    }
    return report, aggregate


def majority(report, language, a):
    m = report[language]["photo"]["methods"][a]
    return 2 * m["success"] > m["articles"]


def choose(report, summary):
    p = summary["photo"]
    a = next(
        (x for x in ("predict", "both") if p[x]["minus"]["place"]["low"] > 0), "place"
    )
    good = {lang: majority(report, lang, a) for lang in ("en", "zh")}
    better = p[a]["minus"]["write"]["low"] > 0
    return dict(
        selected=a,
        over_half=good,
        above_writer=better,
        eligible=all(good.values()) and better,
    )


def run(panel, pin):
    if panel not in ("earlier", "further"):
        raise ValueError(panel)
    tick = start(panel)
    if panel == "earlier":
        closed = pin
        prior = None
    else:
        prior = receipt("earlier", pin)
        c.check(E / "earlier.jsonl.gz", prior["rows"])
        if prior["decision"] != choose(prior["by_language"], prior["combined"]):
            raise ValueError("Development decision changed")
        closed = prior["closure"]
    locked = receipt("closure", closed)
    info = receipt("read", locked["read"])
    fit = closure.bind(info)
    src = receipt("sources", fit["sources"])
    panels = read.roster(fit)
    arms = ARMS
    first = {}
    if prior is None:
        arms = (*ARMS, *previous.FITS)
        seal = previous.receipt("freeze", locked["original"])
        first = closure.prior(seal, project.Bank(seal["projection"], "panel"))
    # No new reference access in development, no reference at all before joint closure.
    lines = list(measure(panel, arms, panels[panel], labels(panel, src), info, first))
    report, summary = results(lines, arms, panels, panel)
    if prior is None:
        decision = choose(report, summary)
    else:
        dev = prior["decision"]
        a = dev["selected"]
        better = a != "place" and summary["photo"][a]["minus"]["place"]["low"] > 0
        higher = majority(report, "en", a)
        decision = dict(
            selected=a,
            development=pin,
            eligible=src["confirm"],
            over_half=higher,
            predictive_advantage=bool(src["confirm"] and better),
            qualifies_for_product_check=bool(
                src["confirm"] and dev["eligible"] and higher
            ),
        )
    print(panel, decision, flush=True)
    for lang, views in report.items():
        print(
            lang,
            {v: [t["methods"][a]["success"] for a in arms] for v, t in views.items()},
            flush=True,
        )
    publish(
        panel,
        dict(
            closure=closed,
            methods=arms,
            decision=decision,
            by_language=report,
            combined=summary,
            rows=c.rows(E / (panel + ".jsonl.gz"), lines),
        ),
        tick,
        [
            R / "score.py",
            R / "closure.py",
            previous.R / "paper.py",
            E / "closure.json",
            "radial/ilm/tokens.py",
        ],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
