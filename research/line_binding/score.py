"""Score physically exact intervals and pair faces within the original question."""

from collections import Counter
from hashlib import sha256
from time import perf_counter
import sys

import numpy as np
from . import measure as forward, photograph
from .questions import PUBLIC, PRIVATE
from research.stream_legend import sha, write
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt
from research.line_eye.align import placement

from radial.ilm.paper import BookInput, photo
from radial.stream_folio import Folio, Glyph
from equisymbol.optics import press

RESULT = PUBLIC / "fresh.json"
PER_ROW = PRIVATE / "fresh-grades.jsonl.gz"
DRAWS = 10000
SEED = 8125320
METHODS = forward.ALL


def pack(cells):
    return sha256(b"folio/1" + b"".join(bytes.fromhex(g) for g in cells)).hexdigest()


def windows(y, target):
    return [i for i in range(len(y) - len(target) + 1) if y[i : i + len(target)] == target]


def metrics(x, y, i, j, answers):
    target = x[i:j]
    assert 0 <= i < j <= len(x)
    visible = windows(y, target)
    n = len(y)
    valid = 0 < n <= forward.LIMIT
    assert set(answers) == (set(METHODS) if valid else set())
    found = {}
    for m in METHODS:
        v = answers.get(m)
        if v:
            a, b = v["begin"], v["end"]
            assert v["field"] == "question" and 0 <= a < b <= n and b - a <= 96
            assert (
                pack(y[a:b]) == v["pixels"] and 0 <= v["next_probability"] <= v["probability"] <= 1.00001
            )
            p = y[a:b]
        else:
            a = b = 0
            p = []
        exact = p == target
        flags = dict(
            calls=1,
            valid=int(valid),
            visible=int(bool(visible)),
            matched=int(exact),
            full=int(x == y),
            short=int(valid and len(p) < len(target)),
            over=int(len(p) > len(target)),
            equal_length=int(len(p) == len(target)),
            repeats=int(len(visible) > 1),
            covers=int(any(a <= u and u + len(target) <= b for u in visible)),
        )
        if len(target) == 1:
            z = placement(x, y, i, (a, b) if valid else None)
            if z["case"] == "unique" and z["joint"] in ("chosen_correct", "missed_correct"):
                flags.update(placed=1, includes=int(a <= z["position"] < b))
        found[m] = flags
    return found


def summaries(counters):
    result = {}
    for m, t in counters.items():
        r = dict(t)
        assert t["short"] + t["over"] + t["equal_length"] == t["valid"]
        assert t["matched"] <= t["visible"]
        r["conditional"] = t["matched"] / t["visible"] if t["visible"] else None
        result[m] = r
    return result


def interval(by_title):
    # A list by stratum of [title, method] arrays. No face is resampled in isolation.
    rng = np.random.Generator(np.random.PCG64(SEED))
    expected = []
    pieces = []
    for u in by_title:
        a = np.array(u, dtype=np.float64)
        assert len(a.shape) == 2 and a.shape[1] == len(METHODS) and len(a)
        expected.append(a)
        pieces.append(a[rng.integers(0, len(a), size=(DRAWS, len(a)))].mean(1))
    estimates = np.stack(pieces).mean(0)
    data = np.vstack(expected)
    results = {}
    for k, w in dict(
        transport_parent=[-1, 0, 0, 0, 1],
        damage_clean=[0, -1, 0, 1, 0],
        guide_clean=[0, -1, 1, 0, 0],
        transport_damage=[0, 0, 0, -1, 1],
        interaction=[0, 1, -1, -1, 1],
    ).items():
        z = data @ w
        beta = estimates @ w
        results[k] = dict(
            delta=float(z.mean()),
            ci=np.quantile(beta, [0.025, 0.975]).tolist(),
            positive=int((z > 0).sum()),
            negative=int((z < 0).sum()),
            equal=int((z == 0).sum()),
        )
    return results


GROUPS = ("han", "compound", "english")
SETTINGS = ("typed", *photograph.FACES)
VIEWS = (("typed", "typed"), *((eye, f) for eye in forward.STYLES for f in photograph.FACES))


def register():
    return BookInput("trained").stream(" ").blind().cells + press().cells


def rebuild(obs, png, alphabet):
    im = photo(png)
    if "error" in obs:
        assert obs["error"] in ("No lines detected", "No glyphs detected", "Image band exceeds limit")
        return Folio(())
    cells = []
    for b, slot, h in zip(obs["boxes"], obs["slots"], obs["raw"], strict=True):
        x, y, u, v = b
        assert 0 <= x < u <= im.width and 0 <= y < v <= im.height
        glyph = Glyph.from_image(im.crop(b))
        assert glyph.digest == h
        assert slot is None or 0 <= slot < len(alphabet)
        cells.append(glyph if slot is None else alphabet[slot])
    return Folio(tuple(cells)).strip_labels()


def collect(pin):
    rows = {}
    for v in forward.rows(pin):
        key = (v["rank"], v["eye"], v["face"])
        assert key not in rows
        rows[key] = v
    assert len(rows) == 1920
    claims = photograph.originals(forward.train.TITLES)
    labels = {s["record"]["rank"]: s for s in claims}
    assert Counter(s["record"]["group"] for s in labels.values()) == {k: 128 for k in GROUPS}
    typed = dict(forward.print_titles())
    alphabet = register()

    def grade(key, folio, digest):
        r, eye, face = key
        a = rows.pop(key)
        ref = labels[r]
        assert a["source"] == digest
        x = [s.digest for s in typed[r].cells]
        y = [s.digest for s in folio.cells]
        assert y == a["cells"] and a["state"] == ("ok" if 0 < len(y) <= forward.LIMIT else "outside")
        i, j = ref["left"], ref["right"]
        assert pack(x[i:j]) == ref["record"]["answer"]
        return dict(
            rank=r,
            eye=eye,
            face=face,
            group=ref["record"]["group"],
            width=j - i,
            input_width=len(x),
            output_width=len(y),
            source=digest,
            scores=metrics(x, y, i, j, a["replies"]),
        )

    for r, foil in sorted(typed.items()):
        yield grade((r, "typed", "typed"), foil, foil.fingerprint)
    for e, png in photograph.pages(forward.train.IMAGES):
        for eye in forward.STYLES:
            k = (e["rank"], eye, e["face"])
            yield grade(k, rebuild(rows[k]["observation"], png, alphabet), e["png"])
    assert not rows


def total(rows):
    sums = {k: Counter() for k in METHODS}
    for a in rows:
        for k, v in a["scores"].items():
            sums[k].update(v)
    return summaries(sums)


def amounts(stats):
    return {m: stats[m]["matched"] for m in METHODS}


def drop_ok(s):
    return 50 * (s["parent"]["matched"] - s["transport"]["matched"]) <= s["parent"]["calls"]


def summarize(data):
    results = {}
    intervals = {}
    names = sorted(set(v["rank"] for v in data))
    assert len(data) == 1920 and len(names) == 384
    for eye in ("typed", *forward.STYLES):
        by_grp = {}
        draws = []
        views = ["typed"] if eye == "typed" else list(photograph.FACES)
        n = len(views)
        for group in (*GROUPS, "all"):
            items = [v for v in data if v["eye"] == eye and (group == "all" or v["group"] == group)]
            all_views = {k: total(v for v in items if v["face"] == k) for k in views}
            all_views["both"] = total(items)
            titles = sorted(set(v["rank"] for v in items))
            assert len(titles) == (384 if group == "all" else 128)
            assert set((v["rank"], v["face"]) for v in items) == {(k, h) for k in titles for h in views}
            if group != "all":
                z = []
                for k in titles:
                    col = total(v for v in items if v["rank"] == k)
                    z.append([col[m]["matched"] / n for m in METHODS])
                draws.append(z)
            by_grp[group] = all_views
        results[eye] = by_grp
        intervals[eye] = {
            "all": interval(draws),
            **{g: interval([z]) for g, z in zip(GROUPS, draws, strict=True)},
        }
    primary = intervals["predict"]["all"]
    tests = dict(
        parent=primary["transport_parent"]["ci"][0] > 0,
        distillation=primary["transport_damage"]["ci"][0] > 0,
        interaction=primary["interaction"]["ci"][0] > 0,
        strata=all(drop_ok(results["predict"][g]["both"]) for g in GROUPS),
        typed=all(drop_ok(results["typed"][g]["both"]) for g in (*GROUPS, "all")),
    )
    tests["general"] = all(tests[k] for k in ("parent", "typed", "strata"))
    return dict(
        methods=list(METHODS),
        counts=results,
        intervals=intervals,
        tests=tests,
        seed=SEED,
        draws=DRAWS,
        strata=list(GROUPS),
        definition="Both denotes all settings within a view, including a single typed control.",
    )


def main(pin):
    start = perf_counter()
    root = cpu()
    if PER_ROW.exists() or RESULT.exists():
        raise FileExistsError("Retain original grades")
    rows = list(collect(pin))
    summary = summarize(rows)
    for k, z in summary["counts"].items():
        print(k, [amounts(z[g]["both"]) for g in GROUPS], flush=True)
    code = {
        k: sha(v)
        for k, v in dict(grading=__file__, placement=sys.modules[placement.__module__].__file__).items()
    }
    digest = save_rows(PER_ROW, iter(rows))
    assert sha(PER_ROW) == digest and sha(forward.FRESH) == pin
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] <= 2700
    write(RESULT, dict(freeze=pin, implementation=code, grades=digest, **summary, cost=cost))
    print("terminal", sha(RESULT), summary["tests"], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
