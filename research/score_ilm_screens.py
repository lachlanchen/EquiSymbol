"""Join the two image arms only after the complete camera ledger has closed."""

from collections import Counter
from time import perf_counter
import sys
import numpy as np

from radial.ilm.paper import photo, BookInput
from radial.stream_folio import Folio, Glyph
from radial.stream_scroll import Address
from equisymbol.optics import press
from research import read_ilm_screens as emit, locate_ilm_library as prior
from research import grade_stream_dialogue as old
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt
from hashlib import sha256

data = emit.data
OLD = "a46a1d506aa3790f8ef2262ad5745b3c8163ecf7db7cd528c31fc7393eec05d9"
RESULT = data.PUBLIC / "result.json"
GRADES = data.PRIVATE / "scores.jsonl.gz"
SEED = 8125238


def classify(ref, orig, ink, boxes, answer, gt, page, typed):
    out = dict(
        found=False,
        correct=False,
        right_title=False,
        visible=False,
        status="no_layout",
        full=False,
        same_title=False,
    )
    if not orig or "status" not in ref:
        out["status"] = ref.get("status", "no_layout")
        return out
    out["full"] = Folio(ink).fingerprint == typed["question"]
    out["visible"] = answer in ink
    out["status"] = ref["status"]
    if len(orig) > emit.LIMIT:
        assert ref["status"] == "too_long"
        return out
    r = ref["reference"]
    a = bytes.fromhex(r["address"])
    loc, errors = Address.receive(a)
    i, j = loc.left, loc.right
    assert not any(errors) and a == loc.pack() and (i, j) == (r["left"], r["right"])
    assert orig and 0 <= i < j <= len(orig) and boxes[i:j] == [tuple(b) for b in ref["boxes"]]
    assert Folio(orig[i:j]).fingerprint == ref["original"]
    assert Folio(ink).fingerprint == r["question"] and Folio(ink[i:j]).fingerprint == r["title"]
    out.update(
        found=ref["entry"] is not None,
        correct=ref["entry"] == gt,
        right_title=ink[i:j] == (answer,),
        same_title=r["title"] == typed["reference"]["title"],
    )
    if out["correct"]:
        assert ref["page"] == page or page is None
    return out


def grades(pin):
    # Authenticate the complete output file before the first source-key lookup.
    rows = emit.authenticated(pin)
    first = next(rows)
    from itertools import chain

    base = old.sources()
    queries = data.panel.inputs(data.PANEL)
    _, _, hist = prior.verified(OLD)
    chars = press()
    src = read(emit.SEAL)["bindings"]["source"]

    printer = BookInput("trained")
    assert len(chars) == 28533
    n = hits = 0
    for r, (meta, face, d, png) in zip(chain([first], rows), data.sources(src), strict=True):
        i = n // 2
        q = queries[i]
        assert all(r[k] == v == q[k] for k, v in meta.items())
        assert (i, face, d) == (r["example"], r["face"], r["src"])
        n += 1
        label = base[r["index"]][0]
        head = label["head"]
        assert len(head) == 1 and head in q["question"]
        unique = printer.stream(head).cells[0]
        gt = label["record"]
        typed = hist[i]
        assert typed["question"] == printer.stream(q["question"]).visual.fingerprint
        hit = typed["visit"]["record"] == gt
        hits += hit
        page = typed["visit"]["source"] if hit else None
        out = dict(**meta, face=face, typed=hit, src=d)
        result = r["page"]
        source = photo(png)
        if result["status"] == "ok":
            assert sha256(source.tobytes()).hexdigest() == result["pixels"]
        for m in emit.MODES:
            datum = result.get(m, {})
            boxes = [tuple(b) for x in datum.get("index", []) for b in x["boxes"]]
            orig = tuple(Glyph.from_image(source.crop(b)) for b in boxes)
            decisions = datum.get("decisions", [])
            assert len(boxes) == len(decisions) == datum.get("count", 0)
            work = tuple(
                chars.cells[x["position"]] if x is not None and x["gap"] > 0 else g
                for x, g in zip(decisions, orig, strict=True)
            )
            out[m] = {
                k: classify(
                    datum.get(k, {"status": datum.get("status", "no_layout")}),
                    orig,
                    v,
                    boxes,
                    unique,
                    gt,
                    page,
                    typed,
                )
                for k, v in (("raw", orig), ("working", work))
            }
            out[m]["count"] = len(orig)
        yield out
    assert (n, hits) == (2048, 1868)


def measure(rows, mode):
    assert len(rows) == 512 and all(x["index"] == i // 2 for i, x in enumerate(rows))
    a, b = emit.ARMS

    def totals(k):
        obs = [r[mode][k] for r in rows]
        return dict(
            **{
                f: sum(v[f] for v in obs)
                for f in ("found", "correct", "right_title", "visible", "same_title", "full")
            },
            status=Counter(v["status"] for v in obs),
        )

    x = np.array([[int(r[mode][arm]["correct"]) for arm in (a, b)] for r in rows])
    delta = x[:, 1] - x[:, 0]
    families = delta.reshape((256, 2)).mean(axis=1)
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, 256, size=(10000, 256))
    interval = np.quantile(families[draws].mean(axis=1), [0.025, 0.975]).tolist()
    return dict(
        n=len(rows),
        typed=sum(r["typed"] for r in rows),
        raw=totals(a),
        working=totals(b),
        gain=int(sum(delta > 0)),
        loss=int(sum(delta < 0)),
        both=int(x.prod(axis=1).sum()),
        delta=float(delta.mean()),
        ci=interval,
        passed=bool(interval[0] > 0 and x[:, 1].sum() >= 384),
    )


def main(pin):
    t = perf_counter()
    root = cpu()
    assert not GRADES.exists() and not RESULT.exists()
    sig = save_rows(GRADES, grades(pin))
    rows = list(load_rows(GRADES, sig))
    summary = {
        m: {
            f: {
                lang: measure([x for x in rows if x["face"] == f and x["language"] == i], m)
                for i, lang in enumerate(("en", "zh"))
            }
            for f in data.FONTS
        }
        for m in emit.MODES
    }
    passed = all(y["passed"] for z in summary["phase"].values() for y in z.values())
    write(
        RESULT,
        dict(
            freeze=pin,
            script=sha(__file__),
            baseline=OLD,
            grades=sig,
            by_view=summary,
            eligible=passed,
            cost=receipt(root, t),
        ),
    )
    print("result", sha(RESULT), passed, read(RESULT)["cost"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
