"""Paired end-to-end answer scores and a separate test on original receipts."""

from collections import Counter, defaultdict
from math import atan2, degrees
import sys
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein

from research.open_reading import reserve as r, emit as prior, grade as ink
from research.receipt_transfer import study as natural
from . import study as s, emit, verify
from .study import c, old

SCORES = "scores.jsonl.gz"
DRAWS = 10_000
CONDITIONS = (*emit.ARMS, "companion")


def inputs(pin):
    """Both modalities must be sealed. Recheck previous provenance and all outputs."""
    proof = s.read("verification", pin)
    report = s.read("outputs", proof["outputs"])
    roster = s.read("reservation", proof["reservation"])
    assert report["reservation"] == proof["reservation"]
    assert report["original"] == s.OLD_OUTPUT
    assert roster["parent"] == s.PAGES and roster["original_folds"] == s.RECEIPTS
    archive = s.file(report, emit.PACKETS)
    for k in (emit.PROBES, emit.RESULTS):
        s.file(report, k)
    with ZipFile(archive) as packs:
        sizes = {x.filename.removesuffix(".eqr"): x.file_size for x in packs.infolist()}
    tilted, extra, scans = verify.merged(report, list(s.rows(report, emit.RESULTS)))
    assert len(tilted) == proof["tilted"] and len(scans) == proof["scans"] == 102
    assert len(extra) + proof["upright"].get("reused", 0) == 512
    previous, base = verify.legacy(report)
    old.file(previous, prior.INK)
    panel = old.read("reservation", s.PAGES)
    old.file(panel, r.PAGES)
    assert len(base) == 2 * len(panel["cases"]) == 512
    assert natural.read("result", s.CONFIRM)["seal"] == s.SEALED
    receipt = natural.read("seal", s.SEALED)
    assert (
        receipt["split"] == s.RECEIPTS and receipt["verified"] and receipt["n"] == 347
    )
    return panel, roster, tilted, extra, scans, base, sizes


def watch(value):
    return dict(
        abstain=value["status"] != "chosen",
        stage=value.get("stage"),
        packet=value.get("packet"),
        ms=value["ms"],
        cached=value.get("cached"),
        readback_ms=value.get("reopen_ms"),
    )


def alignment(side, record):
    original = record["angle"]
    if not side:
        return dict(angle=original, observed=False)
    curve = side.get("tilt", {})
    d = curve.get("d", 0)
    deg = degrees(atan2(d, record["width"] - 1))
    return dict(
        angle=original,
        observed=True,
        shift=d,
        residual=deg - original,
        ms=curve.get("ms", 0),
        tried=curve.get("tried", 0),
    )


def text_rows(panel, roster, tilted, extra, base):
    cases = {r["pid"]: r for r in roster["cases"]}
    for p, ref in zip(
        old.rows(panel, r.PANEL), old.rows(panel, r.REFERENCES), strict=True
    ):
        assert all(p[k] == ref[k] for k in ("pid", "group", "lang", "donor"))
        pid, lang = p["pid"], p["lang"]
        info = cases.pop(pid, None)
        for i, (ask, value) in enumerate(zip(p["items"], ref["values"], strict=True)):
            assert ask["id"] == value["id"] and value["locs"]
            tag = dict(lang=lang, group=p["group"], pid=pid, query=ask["id"], side=i)

            def point(row):
                return {
                    **ink.judge(row.get("answer"), value["gold"], lang),
                    **watch(row),
                }

            key = pid, i
            auto = extra.get(key, base[key])
            yield dict(
                kind="upright",
                **tag,
                arms=dict(plain=point(base[key]), auto=point(auto)),
                rerun=key in extra,
                changed=auto.get("changed_coordinates", False),
            )
            if info is None:
                continue
            assert lang == info["lang"] and info["group"] == p["group"]
            results = {}
            for arm in emit.ARMS:
                v = tilted[pid, i, arm]
                results[arm] = dict(
                    **point(v),
                    page=ink.distance(v["p"], p["passage"]),
                    question=ink.distance(v["q"], ask["text"]),
                    p=alignment(v["p"], info["inputs"][0]),
                    q=alignment(v["q"], info["inputs"][1 + i]),
                )
            results["companion"] = point(tilted[pid, 1 - i, "auto"])
            yield dict(kind="tilted", **tag, arms=results)
    assert not cases


def normalized_letters(raw):
    return "".join(x for x in raw.lower() if x.isalnum())


def scan_rows(roster, scans):
    meta = {d["ordinal"]: d for d in roster["vendors"]}
    file = pq.ParquetFile(natural.download.corpus("train"))
    idx = 0
    for batch in file.iter_batches(
        batch_size=4, columns=["words", "image"], use_threads=False
    ):
        for item in batch.to_pylist():
            k = idx
            idx += 1
            if k not in meta:
                continue
            doc = meta.pop(k)
            assert c.digest(item["image"]["bytes"]) == doc["source"]
            raw = "".join(item["words"])
            gold = normalized_letters(raw)
            assert gold
            results = {}
            for arm in emit.NATURAL:
                v = scans[k, arm]
                pred = normalized_letters(v.get("answer", ""))
                shift = (((v.get("p") or {}).get("tilt")) or {}).get("d", 0)
                results[arm] = dict(
                    **watch(v),
                    edits=Levenshtein.distance(pred, gold),
                    characters=len(pred),
                    shift=shift,
                )
            yield dict(
                kind="scan",
                group=doc["vendor"],
                ordinal=k,
                expected=len(gold),
                arms=results,
            )
    assert not meta and idx == file.metadata.num_rows


def interval(rows, values):
    """Draw whole groups. Keep every question in each draw and weight by question."""
    sums = defaultdict(list)
    for row, v in zip(rows, values, strict=True):
        sums[row["group"]].append(v)
    sorted_rows = [sums[k] for k in sorted(sums)]
    nums = np.array([sum(g) for g in sorted_rows])
    dens = np.array([len(g) for g in sorted_rows])
    n = len(dens)
    draw = np.random.Generator(np.random.PCG64(s.SEED)).integers(n, size=(DRAWS, n))
    stats = nums[draw].sum(1) / dens[draw].sum(1)
    return dict(
        mean=float(nums.sum() / dens.sum()),
        ci=np.percentile(stats, [2.5, 97.5]).tolist(),
    )


def paired(rows, against):
    d = [
        item["arms"]["auto"]["exact"] - item["arms"][against]["exact"] for item in rows
    ]
    return dict(**interval(rows, d), won=d.count(1), lost=d.count(-1))


def distribution(data):
    return np.percentile(data, [50, 95]).tolist() if data else None


def speed(data, sizes):
    requests = [v["ms"] for v in data]
    read = [v["readback_ms"] for v in data if v["readback_ms"] is not None]
    layer = [sizes[v["packet"]] for v in data if v["packet"]]
    return dict(
        ms=distribution(requests),
        unshared_ms=distribution([v["ms"] for v in data if not v["cached"]]),
        warm_ms=distribution([v["ms"] for v in data if v["cached"]]),
        saved_packets=len(layer),
        layer_bytes=distribution(layer),
        reload_ms=distribution(read),
        total_s=sum(requests) * 0.001,
    )


def angles(samples):
    good = [r for r in samples if r["observed"]]
    shifts = [abs(r["residual"]) for r in good]
    return dict(
        images=len(samples),
        available=len(good),
        moved=sum(r["shift"] != 0 for r in good),
        absolute_deg=distribution(shifts),
        within_half_degree=sum(x <= 0.5 for x in shifts),
        search_lift_ms=distribution([r["ms"] for r in good]),
        tried=max((r["tried"] for r in good), default=None),
    )


def optical(values, k):
    measures = [v[k] for v in values]
    summary = {
        key: sum(v[key] for v in measures)
        for key in ("chars", "edits", "compact_chars", "compact_edits", "readable")
    }
    return dict(
        **summary,
        cer=summary["edits"] / summary["chars"],
        no_space_cer=summary["compact_edits"] / summary["compact_chars"],
    )


def report(rows, tilted, sizes):
    count = Counter(r["pid"] for r in rows)
    n = len(rows)
    assert set(count.values()) == {2} and n > 0
    groups = len({r["group"] for r in rows})
    if tilted:
        assert groups == len(count)
    arms = {}
    for k in CONDITIONS if tilted else emit.NATURAL:
        values = [r["arms"][k] for r in rows]
        correct = [v["exact"] for v in values]
        both = Counter(d["pid"] for d, hit in zip(rows, correct, strict=True) if hit)
        z = dict(
            exact=sum(correct),
            f1=sum(v["f1"] for v in values) / n,
            both=sum(x == 2 for x in both.values()),
            unavailable=sum(v["abstain"] for v in values),
            stages=dict(Counter(v["stage"] for v in values if v["abstain"])),
        )
        if tilted and k != "companion":
            first = [v for v, d in zip(values, rows, strict=True) if d["side"] == 0]
            z.update(
                page=optical(first, "page"),
                question=optical(values, "question"),
                page_slope=angles([v["p"] for v in first]),
                question_slope=angles([v["q"] for v in values]),
                time=speed(values, sizes),
            )
        arms[k] = z
    comparisons = {key: paired(rows, key) for key in arms if key != "auto"}
    return dict(
        n=n, articles=groups, paragraphs=len(count), arms=arms, paired=comparisons
    )


def receipts(rows, sizes):
    assert len(rows) == len(set(x["group"] for x in rows)) == 51
    system = {}
    total = sum(x["expected"] for x in rows)
    for k in emit.NATURAL:
        vals = [x["arms"][k] for x in rows]
        errors = sum(v["edits"] for v in vals)
        mean = sum(
            v["edits"] / x["expected"] for x, v in zip(rows, vals, strict=True)
        ) / len(vals)
        system[k] = dict(
            edits=errors,
            cer=errors / total,
            equal=mean,
            unavailable=sum(v["abstain"] for v in vals),
            moved=sum(v["shift"] != 0 for v in vals),
            time=speed(vals, sizes),
        )
    d = [
        (x["arms"]["plain"]["edits"] - x["arms"]["auto"]["edits"]) / x["expected"]
        for x in rows
    ]
    return dict(
        n=len(rows),
        characters=total,
        arms=system,
        **interval(rows, d),
        better=sum(x > 0 for x in d),
        worse=sum(x < 0 for x in d),
    )


def main(pin):
    t, b = s.begin(
        "score",
        s.R / "grade.py",
        s.R / "verify.py",
        old.R / "corpus.py",
        natural.R / "study.py",
        c.check(s.path("verification"), pin),
        c.check(natural.path("seal"), s.SEALED),
    )
    panel, roster, tilted, extra, scans, base, sizes = inputs(pin)
    lines = list(text_rows(panel, roster, tilted, extra, base))
    control = old.read("score", s.CONTROL)
    assert control["outputs"] == s.OLD_OUTPUT
    answer = {}
    for lang in s.ORIGINS:

        def block(kind):
            return report(
                [x for x in lines if x["lang"] == lang and x["kind"] == kind],
                kind == "tilted",
                sizes,
            )

        a = block("tilted")
        h = block("upright")
        baseline = control["estimates"][lang]["arms"]["print"]
        assert all(h["arms"]["plain"][k] == baseline[k] for k in ("exact", "both"))
        conditions = dict(
            coverage=a["articles"] >= 40,
            usable=a["arms"]["auto"]["exact"] >= 0.30 * a["n"],
            improvement=a["paired"]["plain"]["ci"][0] > 0,
            question=a["paired"]["companion"]["ci"][0] > 0,
            retention=h["paired"]["plain"]["ci"][0] > -0.03,
        )
        answer[lang] = dict(tilted=a, upright=h, criteria=conditions)
        print(
            lang, {k: v["exact"] for k, v in a["arms"].items()}, conditions, flush=True
        )
    shop = list(scan_rows(roster, scans))
    stress = receipts(shop, sizes)
    print("scans", stress["ci"], flush=True)
    s.finish(
        "score",
        t,
        b,
        verification=pin,
        draws=DRAWS,
        seed=s.SEED,
        panels=answer,
        receipts=stress,
        decision=dict(
            optional=all(all(z["criteria"].values()) for z in answer.values()),
            natural_gain=stress["ci"][0] > 0,
        ),
        files={SCORES: c.rows(s.W / SCORES, lines + shop)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
