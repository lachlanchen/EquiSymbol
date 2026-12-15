"""Run the texture decision on genuine full page bitmaps and preserve exact crops."""

from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import perf_counter
import fitz
import numpy as np

from radial.ilm import texture, ink
from research import ilm_pair_pages as pages
from research.ilm_biography_data import check, sha, read, write, pack, unpack
from research import grade_ilm_pairs as grade, recount_ilm_pairs as recount

opt = pages.optics
ROOT = pages.source.ROOT_FOLDER / "texture"
HOME = pages.source.HOME / "texture"
PLAN = HOME / "protocol.md"
TRAIN = HOME / "fit.json"
READY = HOME / "pages.json"
TEST = ("dev", "test")


def paths(split):
    check(split in ("fit", *TEST), "roster")
    return ROOT / split / "measurements.jsonl.gz"


def asset(split, n):
    check(split in ("fit", *TEST) and isinstance(n, int) and 1 <= n <= 2146, "page")
    return ROOT / split / f"{n}.npz"


def configuration(streams, plan):
    check(plan and sha(PLAN) == plan and sha(pages.READY) == streams, "protocol")
    common = read(pages.READY)["config"]
    check(
        common["camera"] == "adjusted-phase"
        and common
        == pages.configuration(
            **{k: common[k] for k in ("data", "plan", "method", "geometry", "proof")}
        ),
        "prior filter",
    )
    js, wasm, net = texture.paper.assets()
    files = (
        Path(__file__),
        *(Path(m.__file__) for m in (texture, texture.spacing, texture.paper, ink, recount)),
        texture.HOOK,
        texture.spacing.HOOK,
    )
    return dict(
        streams=streams,
        plan=plan,
        code={p.name: sha(p) for p in files},
        program=opt.digest(texture.source().encode()),
        wasm=opt.digest(wasm),
        optical=opt.digest(net),
        original=opt.digest(js.encode()),
        fit=common["geometry"],
        rectangles=common["display_geometry"],
    )


def prepare(page, original, split, timing, check_control=False):
    tick = perf_counter()
    image = opt.original(page).convert("RGBA")
    n = page.number + 1
    check(
        n == original["page"] and opt.digest(image.tobytes()) == original["photo"],
        "identical photograph",
    )
    old = pages.file(n)
    check(sha(old) == original["file"], "old array")
    with np.load(old, allow_pickle=False) as f:
        old_boxes, old_lines = f["boxes"], f["lines"]
    timing["original"] += perf_counter() - tick
    tick = perf_counter()
    learned = texture.analyze(image, only_changed=True)
    timing["measure"] += perf_counter() - tick
    diagnostic = learned.decision
    layout = learned.layout
    claim = dict(
        page=n,
        initial=original["file"],
        image=original["photo"],
        old=len(old_boxes),
        decision=diagnostic,
        rows=original["rows"],
        n=len(old_boxes),
        source=original["source"],
        changed=False,
        asset=None,
    )
    if layout is not None:
        if not any(b[0] for b in layout.bands):
            diagnostic.update(fallback=True, reason="empty")
            layout = None
        else:
            tick = perf_counter()
            tape = layout.stream()
            boxes = pages.learn.boxes(tape)
            x, lines = ink.ribbon(tape)
            timing["fields"] += perf_counter() - tick
            if np.array_equal(boxes, old_boxes) and np.array_equal(lines, old_lines):
                check(tape.visual.fingerprint == original["source"], "unaffected output")
            else:
                tick = perf_counter()
                validate(image, tape.visual.fingerprint, boxes, lines, x)
                f = asset(split, n)
                check(not f.exists(), "new only")
                np.savez_compressed(f, boxes=boxes, lines=lines, page=x)
                claim.update(
                    rows=int(lines[-1]) + 1,
                    n=len(x),
                    source=tape.visual.fingerprint,
                    changed=True,
                    asset=sha(f),
                )
                timing["verify_and_save"] += perf_counter() - tick
                return claim
    if check_control:
        tick = perf_counter()
        original_layout = texture.analyze(image).layout.stream()
        check(
            np.array_equal(pages.learn.boxes(original_layout), old_boxes)
            and np.array_equal(ink.ribbon(original_layout)[1], old_lines)
            and original_layout.visual.fingerprint == original["source"],
            "complete original control",
        )
        timing["camera_control"] += perf_counter() - tick
        claim["control"] = True
    return claim


def validate(image, identity, boxes, lines, x):
    check(len(boxes) == len(lines) == len(x) > 0, "pixel counts")
    check(not np.any(boxes[:, :2] < 0) and np.all(boxes[:, 2:] <= [image.width, image.height]), "bounds")
    expected, stamp = pages.field(image, boxes, lines)
    check(stamp == identity and np.array_equal(x, expected), "original crops")
    # Compare to the physical row-major stride independently, including alpha.
    raw = np.asarray(image)
    for a, b, c, d in boxes.tolist():
        check(raw[b:d, a:c].tobytes() == image.crop((a, b, c, d)).tobytes(), "source pixels")


def retrieve(split, claim, original):
    n = original["page"]
    check(
        claim["page"] == n
        and claim["image"] == original["photo"]
        and claim["initial"] == original["file"],
        "page key",
    )
    f = asset(split, n) if claim["changed"] else pages.file(n)
    check(sha(f) == (claim["asset"] if claim["changed"] else original["file"]), "stream")
    with np.load(f, allow_pickle=False) as v:
        a, b, c = v["page"], v["boxes"], v["lines"]
    check(len(a) == len(b) == len(c) == claim["n"], "physical dimensions")
    return a, b, c


def count(split, claims):
    measured = Counter()
    for q in claims:
        z = q["decision"]
        measured.update(
            total=1,
            asked=int(z["unreliable"]),
            adopted=int(z["changed"]),
            fallback=int(z["fallback"]),
            changed=int(q["changed"]),
            old=q["old"],
            cells=q["n"],
            control=int(bool(q.get("control"))),
        )
    path = paths(split)
    pack(path, claims)
    check(list(unpack(path)) == claims, "ledger")
    return dict(contour=measured, ledger=sha(path))


def roster(split, streams, doc, timing, start):
    _, rows = pages.load(streams, split)
    claims = []
    paths(split).parent.mkdir(exist_ok=False, parents=True)
    control = None
    for j, page in enumerate(rows, 1):
        claim = prepare(doc[page["page"] - 1], page, split, timing, control is None)
        if claim.get("control"):
            control = page["page"]
        claims.append(claim)
        if j % 40 == 0:
            print(split, j, round(perf_counter() - start, 2), flush=True)
    check(control is not None, "unchanged page")
    return claims, rows


def fit(streams, plan):
    t = opt.begin()
    cfg = configuration(streams, plan)
    check(not TRAIN.exists(), "new trial")
    pages.corrected.verified(cfg["rectangles"])
    timing = Counter()
    by_group = defaultdict(Counter)
    with fitz.open(pages.source.BOOK) as doc:
        claims, rows = roster("fit", streams, doc, timing, t)
    for claim, raw, refs, old in zip(
        claims, rows, unpack(pages.corrected.FIXED), unpack(pages.displayed.PLACES), strict=True
    ):
        check(raw["page"] == refs["page"] == old["page"] == claim["page"], "leaf")
        here = old["states"][old["cameras"]["adjusted-phase"]]
        check(here["cells"] == claim["old"], "legacy layout")
        if claim["changed"]:
            tick = perf_counter()
            _, boxes, lines = retrieve("fit", claim, raw)
            grid = opt.Grid(boxes, lines)
            locations = [opt.teacher(grid, e, e["extra"]) for e in refs["entries"]]
            for z, e in zip(locations, refs["entries"], strict=True):
                for field in ("date", "heading"):
                    earlier = recount.available(boxes.tolist(), lines.tolist(), e, field)[0]
                    check(earlier == bool(z[field]["hit"]), "independent admission")
            timing["geometry"] += perf_counter() - tick
            claim["locations"] = locations
        else:
            locations = here["locations"]
        for a, b in zip(here["locations"], locations, strict=True):
            check(a["id"] == b["id"], "individual")
            prior = bool(a["date"]["hit"] and a["heading"]["hit"])
            new = bool(b["date"]["hit"] and b["heading"]["hit"])
            for index in [
                "total",
                "changed" if claim["changed"] else "same",
                "old_" + ("tiny" if claim["old"] < 10 else "larger"),
            ]:
                by_group[index].update(
                    n=1,
                    before=int(prior),
                    after=int(new),
                    gains=int(new and not prior),
                    losses=int(prior and not new),
                    before_digits=int(a["date"]["covered"] == 4 and not a["date"]["other"]),
                    after_digits=int(b["date"]["covered"] == 4 and not b["date"]["other"]),
                )
    z = by_group["total"]
    check(z["n"] == 1385 and z["before"] == 1211 and len(rows) == 673, "base count")
    passed = z["after"] - z["before"] >= 50 and 100 * z["losses"] <= z["before"]
    summary = count("fit", claims)
    check(cfg == configuration(streams, plan), "pins")
    result = dict(
        config=cfg, timing=timing, counts=by_group, **summary, qualified=passed, cost=opt.cost(t)
    )
    write(TRAIN, result)
    print(sha(TRAIN), z, passed, result["cost"])


def authorized(fit, result, proof):
    check(
        sha(TRAIN) == fit and sha(grade.FINAL) == result and sha(recount.OUT) == proof,
        "original receipts",
    )
    r = read(TRAIN)
    check(
        r["config"] == configuration(r["config"]["streams"], r["config"]["plan"])
        and sha(paths("fit")) == r["ledger"]
        and r["qualified"],
        "fit criterion",
    )
    original = read(grade.FINAL)
    a = read(recount.OUT)
    check(
        a["result"] == result
        and a["decision"] == original["decision"]
        and sha(Path(recount.__file__)) == a["code"],
        "recount",
    )
    baseline = grade.audit.verified(original["freeze"], original["proof"])
    streams = r["config"]["streams"]
    check(baseline["config"]["streams"] == streams, "untouched baseline")
    selected = original["decision"]["preferred"] or "independent/independent"
    check(selected in ("grouped/grouped", "independent/independent"), "released reader")
    return dict(
        fit=fit,
        result=result,
        proof=proof,
        selected=selected,
        streams=streams,
        original=original["freeze"],
    )


def held(fit, result, proof):
    t = opt.begin()
    cfg = authorized(fit, result, proof)
    check(not READY.exists(), "new only")
    timing = Counter()
    counts = {}
    with fitz.open(pages.source.BOOK) as doc:
        for split in TEST:
            claims, _ = roster(split, cfg["streams"], doc, timing, t)
            counts[split] = count(split, claims)
    check(cfg == authorized(fit, result, proof), "pins")
    receipt = dict(config=cfg, timing=timing, counts=counts, cost=opt.cost(t))
    write(READY, receipt)
    print(sha(READY), counts, receipt["cost"])


def sealed(pin):
    check(pin and sha(READY) == pin, "held pages")
    r = read(READY)
    z = r["config"]
    check(z == authorized(z["fit"], z["result"], z["proof"]), "release")
    for split in TEST:
        check(sha(paths(split)) == r["counts"][split]["ledger"], "layouts")
    return z


if __name__ == "__main__":
    op, *args = sys.argv[1:]
    {"fit": fit, "held": held}[op](*args)
