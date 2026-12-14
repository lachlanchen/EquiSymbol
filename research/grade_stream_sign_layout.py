"""Matched single-sign decisions, including new vertical contacts and intact books."""

from __future__ import annotations
from collections import defaultdict, Counter
from time import perf_counter
import sys
import numpy as np

from radial.stream_folio import Glyph
from radial.stream_one_sign import original, AutoInput
from research import emit_stream_sign_layout as fired, grade_stream_one_sign as first
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt

data = fired.source
sign = data.sign
OUT = data.PUB / "result.json"
DATA = data.HOME / "checks.jsonl.gz"
FILES = (*first.FILES, "research/grade_stream_sign_layout.py")
ARMS = ("current", "former", "half", "eight")
DRAWS = 10000


def names(raw):
    return dict(
        current=raw["direct"], former=raw["parent_direct"], half=raw["p"] > 0.5, eight=raw["p"] > 0.8
    )


def stats(scores):
    counts = defaultdict(lambda: defaultdict(Counter))
    locations = {}
    for rec in scores:
        b = rec["kind"]
        group = b + "/" + rec["group"] + "/" + rec["view"]
        for method, d in rec["gates"].items():
            v = counts[group][method]
            v["n"] += 1
            v["direct"] += int(d)
            v["miss"] += int(d != rec["single"])
            if d != rec["single"]:
                locations.setdefault(group + "/" + method, rec["id"])
        w = counts[group]["paired"]
        v = rec["single"]
        a, b = rec["gates"]["current"] == v, rec["gates"]["former"] == v
        w["gain"] += int(a and not b)
        w["loss"] += int(b and not a)
    return {k: dict(v) for k, v in counts.items()}, locations


def comparison(families, seed=data.SEED):
    rng = np.random.Generator(np.random.PCG64(seed))
    means = np.empty((len(families), DRAWS))
    for i, k in enumerate(families):
        q = np.asarray(families[k], dtype=np.float64)
        assert q.ndim == 2 and q.shape[1] == 2 and len(q)
        delta = q.mean(axis=1)
        means[i] = delta[rng.integers(len(q), size=(DRAWS, len(q)))].mean(axis=1)
    return dict(
        mean=float(np.mean([np.mean(x) for x in families.values()])),
        lower_upper=np.quantile(means.mean(0), [0.025, 0.975]).tolist(),
        seed=seed,
        draws=DRAWS,
    )


def new_check(records):
    checks = {}
    diff = {}
    for group in sign.HISTORY:
        rows = [r for r in records if r["kind"] == "additional" and r["group"] == group]
        pair = defaultdict(dict)
        for r in rows:
            bucket = pair[r["index"]]
            assert r["view"] not in bucket
            bucket[r["view"]] = r["gates"]
        assert sorted(pair) == list(range(len(pair)))
        assert all(
            set(q)
            == {"first", "second", "horizontal", "vertical", "square", "steep", "changed0", "changed1"}
            for q in pair.values()
        )

        def hits(*names):
            return sum(q[k]["current"] for q in pair.values() for k in names)

        n = len(pair)
        checks[group + "_available"] = n == 128
        checks[group + "_intact"] = hits("first", "second") >= 0.85 * 2 * n
        checks[group + "_horizontal"] = hits("horizontal") < 0.05 * n
        checks[group + "_vertical"] = hits("vertical") < 0.05 * n
        checks[group + "_squeezed"] = hits("square", "steep") < 0.15 * 2 * n
        diff[group] = [
            [int(pair[i][v]["former"]) - int(pair[i][v]["current"]) for v in ["horizontal", "vertical"]]
            for i in sorted(pair)
        ]
    baseline = comparison(diff)
    checks["reduction"] = baseline["lower_upper"][0] > 0
    return checks, baseline


def evidence(scores, eye, camera):
    former, pixel, storage = first.trace(scores[:4202], camera, eye)
    original_grade = first.grade(former)
    new = read(data.MATERIAL / "new.json")
    reader = AutoInput(eye, release=camera)
    records = []
    for i, ((cohort, j, raw), p) in enumerate(zip(fired.inputs(), scores, strict=True)):
        assert p["kind"] == cohort and p["ordinal"] == j and p["png"] == sign.h(raw)
        back = None
        if cohort == "former":
            meta = former[j]
            back = meta.get("returned")
            if meta["group"] != "paragraph":
                assert bool(back) == p["direct"]
                assert p["direct"] == meta["decisions"]["calibrated"]
        else:
            if cohort == "additional":
                meta = new[j]
                assert meta["png"] == p["png"]
                im = original(raw)
                assert sign.h(data.project(im)[0]) == meta["plane"]
                assert Glyph.from_image(im).digest == meta["rgba"]
            else:
                meta = dict(index=j, view="full", single=False, group="books")
            if p["direct"]:
                expected = Glyph.from_image(original(raw)).digest
                back = first.preserved(reader, raw, expected)
                assert p["p"] == back["score"]
        if cohort == "former" and meta["group"] == "paragraph" and p["direct"]:
            back = first.preserved(reader, raw, Glyph.from_image(original(raw)).digest)
        records.append(
            dict(
                id=i,
                kind=cohort,
                png=p["png"],
                gates=names(p),
                returned=back,
                **{key: meta[key] for key in ["group", "view", "index", "single"]},
            )
        )
    direct = [r["returned"] for r in records if r["returned"]]
    current = sum(p["direct"] for p in scores)
    checks = {
        **original_grade["checks"],
        "pages_exact": pixel["pages_equal"] == 10,
        "all_pixels": len(direct) == current,
        "all_books": sum(r["kind"] == "book" for r in records) == 956
        and not any(r["gates"]["current"] for r in records if r["kind"] == "book"),
    }
    extra, interval = new_check(records)
    checks.update(extra)
    pixel["entire_study"] = dict(
        direct=current,
        reopened=len(direct),
        hidden_nonzero=sum(r["rgb_under_transparent"] for r in direct),
        transparent=sum(r["transparent"] for r in direct),
        median_seconds=float(np.median([r["elapsed"] for r in direct])) if direct else None,
    )
    counts, errors = stats(records)
    storage["increment_bytes"] = fired.training.FROZEN.stat().st_size
    storage["with_gate"] = storage["original_bytes"] + storage["increment_bytes"]
    return records, dict(
        checks=checks,
        eligible=all(checks.values()),
        pixels=pixel,
        model=storage,
        cohort=original_grade,
        matched=interval,
        arms=counts,
        first_failure=errors,
    )


def main(pin, camera, earlier):
    t = perf_counter()
    cg = cpu()
    assert __debug__ and camera == sha(first.page_test.RESULT) and earlier == sha(first.OUT)
    assert not OUT.exists() and not DATA.exists()
    review = read(first.OUT)
    assert review["predictions"] == data.PLAIN and review["camera"] == camera
    code = {p: sha(p) for p in FILES}
    release, eye, scores = fired.restore(pin)
    outcomes, stats = evidence(scores, eye, camera)
    ledger = save_rows(DATA, outcomes)
    assert len(list(load_rows(DATA, ledger))) == len(scores)
    assert sha(fired.OUT) == pin and code == {p: sha(p) for p in FILES}
    cost = receipt(cg, t)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        OUT,
        dict(
            **stats,
            code=code,
            camera=camera,
            earlier=earlier,
            predictions=pin,
            ledger=ledger,
            fit=release["fit"],
            threshold=eye.threshold,
            weights=eye.weight_sha,
            reader_seconds=release["decision_seconds"],
            cost=cost,
        ),
    )
    print(sha(OUT), stats["checks"], stats["matched"], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
