"""Verify original ink, all previous decisions and independent pictures in one pass."""

from __future__ import annotations
from time import perf_counter
import sys
import numpy as np
from radial.stream_ink_crossings import Capture
from radial.stream_folio import Glyph
from radial.stream_one_sign import original
from radial.glyph_input import CAMERA, GlyphInput
from research import emit_stream_ink_crossings as run
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

panel = run.panel
last = panel.last
first = last.first
OUT = panel.PUB / "result.json"
DATA = panel.HERE / "returns.jsonl.gz"
SCRIPT = "research/grade_stream_ink_crossings.py"


def grade(rows):
    assert len(rows) == 11614
    older = first.grade(rows[:4202])
    required = dict(older["checks"])
    further, matched = last.new_check(rows[:8230])
    required.update(further)
    counts, first_fail = last.stats(rows)
    camera = [r["matched"] for r in rows if "matched" in r]
    returned = [r["returned"] for r in rows if r.get("returned")]
    books = [r for r in rows if r["kind"] == "book"]
    required.update(
        pages_exact=len(camera) >= 10 and all(camera),
        all_pixels=len(returned) == sum(r["gates"]["current"] for r in rows),
        all_books=len(books) == 956 and not any(r["gates"]["current"] for r in books),
    )
    survival = {}
    for group in panel.sign.HISTORY:
        items = [r for r in rows if r["kind"] == "independent" and r["group"] == group]
        assert len(items) == 1024 and len({(r["index"], r["view"]) for r in items}) == 1024

        def hits(method, *labels):
            return sum(r["gates"][method] for r in items if r["view"] in labels)

        n = hits("current", "first", "second")
        previous = hits("former", "first", "second")
        survival[group] = dict(kept=n, previous=previous, n=256, lost=previous - n)
        prefix = "unseen_" + group + "_"
        required[prefix + "available"] = sum(r["view"] in ("first", "second") for r in items) == 256
        required[prefix + "intact"] = n >= 0.85 * 256
        required[prefix + "sensitivity"] = previous - n <= 0.02 * 256
        for orientation in ("horizontal", "vertical"):
            required[prefix + orientation] = hits("current", orientation) < 0.05 * 128
        required[prefix + "squeezed"] = hits("current", "square", "steep") < 0.15 * 256
    page = {}
    for view in ("original", "reduced"):
        items = [r for r in rows if r["kind"] == "facsimile" and r["view"] == view]
        assert len(items) == len({(r["group"], r["index"]) for r in items}) == 156
        direct = sum(r["gates"]["current"] for r in items)
        page[view] = dict(n=len(items), direct=direct, previous=sum(r["gates"]["former"] for r in items))
        required["books_" + view] = direct == 0
    assert all(isinstance(v, bool) for v in required.values())
    return dict(
        checks=required,
        eligible=all(required.values()),
        ledger_groups=counts,
        matched=matched,
        comparison=older,
        survival=survival,
        books=page,
        first_failures=first_fail,
        return_check=dict(
            reopened=len(returned),
            transparent=sum(k["transparent"] for k in returned),
            hidden_nonzero=sum(k["rgb_under_transparent"] for k in returned),
            median_seconds=float(np.median([k["elapsed"] for k in returned])) if returned else None,
            prior_pages=len(camera),
            matched=sum(camera),
        ),
    )


def evidence(eye, limit, proposals, prior):
    last_result = read(last.OUT)
    assert last_result["camera"] == CAMERA
    old = list(load_rows(last.DATA, last_result["ledger"]))
    new = read(panel.HERE / "new.json")
    assert len(old) == 8230 and len(new) == 3384
    camera = GlyphInput(release=CAMERA)
    engine = Capture(eye, limit, release=CAMERA)
    assert engine.route == camera.route
    first_loss = False
    rows = []
    for j, ((where, i, raw), p) in enumerate(zip(run.images(), proposals, strict=True)):
        meta = old[i] if where == "layout" else new[i]
        assert panel.sign.h(raw) == p["png"] == meta["png"]
        assert where == p["cohort"] and p["index"] == i and p["id"] == j
        if where == "layout":
            assert meta["gates"]["current"] == p["proposed"]
        if p["proposed"]:
            assert p["crossings"] is not None and p["kept"] == (p["crossings"] <= limit)
        else:
            assert not p["kept"] and p["crossings"] is None
        # Comparing to the initial sensor on the first two cohorts keeps
        # the original reference for the prospective paired interval.
        gates = dict(
            current=p["kept"],
            former=meta["gates"]["former"] if where == "layout" else p["proposed"],
            layout=p["proposed"],
        )
        row = dict(
            id=j,
            kind=meta["kind"],
            ordinal=i,
            png=p["png"],
            gates=gates,
            **{k: meta[k] for k in ("group", "index", "view", "single")},
        )
        if j < 4202:
            row["decisions"] = dict(first.decisions(prior[j]), calibrated=p["kept"])
        if p["kept"]:
            expected = Glyph.from_image(original(raw)).digest
            back = first.preserved(engine, raw, expected)
            assert p["score"] == back["score"]
            row["returned"] = back
        if meta["group"] == "paragraph" and (meta["index"] < 10 or (p["proposed"] and not first_loss)):
            if p["proposed"]:
                first_loss = True
            previously = first.page_response(camera, raw, None)
            now = first.page_response(engine, raw, None)
            assert "error" not in previously
            row["matched"] = previously["visual"] == now.get("visual")
            row["before"], row["after"] = previously, now
        rows.append(row)
    assert first_loss
    return rows


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert not OUT.exists() and not DATA.exists()
    code = {k: sha(k) for k in (SCRIPT, *last.FILES)}
    cfg, eye, rows, prior = run.restore(pin)
    returns = evidence(eye, cfg["limit"], rows, prior)
    digest = save_rows(DATA, returns)
    replay = list(load_rows(DATA, digest))
    assert replay == returns
    result = grade(replay)
    assert sha(run.OUT) == pin and code == {k: sha(k) for k in code}
    cost = receipt(cg, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    limit = cfg["limit"]
    old = read(last.OUT)
    write(
        OUT,
        dict(
            **result,
            programs=code,
            release=pin,
            selection=cfg["calibration"],
            fit=panel.FIT,
            layout=panel.LAST,
            camera=CAMERA,
            weights=cfg["weights"],
            threshold=eye.threshold,
            limit=limit,
            model=dict(**old["model"], parameters=68889, scalar_cut=limit),
            ledger=digest,
            cost=cost,
        ),
    )
    print(sha(OUT), result["checks"], result["survival"], result["books"], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
