"""Exact stopped pictures by held identity. Pair the reused writer tests separately."""

from __future__ import annotations
import time
import resource
import sys
from collections import defaultdict
import numpy as np
from radial.stream_folio import Folio
from research import emit_stream_practice as run
from research import grade_stream_interleaved as previous
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows
from research.stream_mixed_material import language
from research.stream_practice_panel import KEY

PUBLIC = run.OUTPUT / "result.json"
OLD = run.LOCAL / "regression.jsonl.gz"
NEW = run.LOCAL / "held.jsonl.gz"
SEED = 724024


def pairs(records, a, b):
    buckets = defaultdict(list)
    for r in records:
        buckets[r["cluster"]].append(int(r[a]) - int(r[b]))
    if len(buckets) != 227 or set(map(len, buckets.values())) != {10}:
        raise ValueError("Incomplete identity trials")
    sums = np.array([sum(v) for _, v in sorted(buckets.items())])
    rng = np.random.Generator(np.random.PCG64(SEED))
    boot = sums[rng.integers(0, len(sums), (10000, len(sums)))].mean(1) / 10
    return dict(
        n=len(records),
        clusters=len(sums),
        delta=float(sums.sum() / len(records)),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        gains=sum(r[a] and not r[b] for r in records),
        losses=sum(r[b] and not r[a] for r in records),
    )


def verdict(records, chosen):
    contrast = {
        "free": pairs(records, "free", "old"),
        "cosine": pairs(records, chosen, "original"),
        "extra_rehearsal": pairs(records, "rehearsal", "original"),
        "new_data": pairs(records, "cursive", "rehearsal"),
        "teacher": pairs(records, "transfer", "cursive"),
        "vs_positions": pairs(records, "free", chosen),
    }
    keys = (*run.ARMS, "original", "old", "free", "free_stop", "old_stop")

    def hits(part):
        return dict(total=len(part), **{name: sum(r[name] for r in part) for name in keys})

    return dict(
        registered=all(contrast[k]["interval"][0] > 0 for k in ("free", "cosine")),
        teacher=contrast["teacher"]["interval"][0] > 0,
        scores=hits(records),
        by_language={lang: hits([r for r in records if r["lang"] == lang]) for lang in ("en", "zh")},
        contrasts=contrast,
    )


def reconstruct(saved, tag, items, glyphs, joint):
    stream = load_rows(run.output(tag), saved["files"][tag])
    decoded = []
    for i, (q, r) in enumerate(zip(items, stream, strict=True)):
        if i != q["id"] or i != r["id"]:
            raise ValueError("Input change")
        bank = Folio(tuple(glyphs[key] for key in q["objects"]))
        d = previous.recover(joint, bank, q, r, "visual")
        if d["basis"]["mode_changes"]:
            raise ValueError("field mismatch")
        decoded.append(d)
    return decoded


def hit(record, expected):
    return record["bytes_ok"] and record["stop"] == "eos" and record["surface"] == expected


def hand(saved, panel, glyphs, items, joint):
    before = reconstruct(saved, "original", items, glyphs, joint)
    after = reconstruct(saved, "practice", items, glyphs, joint)
    gold = load_rows(KEY, panel["key"])
    cosine = load_rows(run.output("cosine"), saved["files"]["cosine"])
    checked = []
    for r, t, m, a, b in zip(items, gold, cosine, before, after, strict=True):
        k = t["answer"]
        if (
            t["id"] != r["id"]
            or t["id"] != m["id"]
            or r["objects"][t["key"] * 2 + 1] != k
            or Folio((glyphs[k],)).fingerprint != t["expected"]
        ):
            raise ValueError("unmatched targets")
        row = dict(
            id=t["id"],
            cluster=t["cluster"],
            lang=t["lang"],
            old=hit(a, t["expected"]),
            free=hit(b, t["expected"]),
            old_stop=a["stop"] == "eos",
            free_stop=b["stop"] == "eos",
            before=a,
            after=b,
        )
        for tag in ("original", *run.ARMS):
            value = m["scores"][tag]
            if (
                value["id"] != r["id"]
                or len(value["similar"]) != 8
                or int(np.argmax(value["similar"])) != value["row"]
                or r["objects"][2 * value["row"] + 1] != value["object"]
            ):
                raise ValueError("invalid direct score")
            row[tag] = value["row"] == t["key"]
        if row["old"] != (a["stop"] == "eos" and a["cells"] == 1 and a["images"] == [k]) or row[
            "free"
        ] != (b["stop"] == "eos" and b["cells"] == 1 and b["images"] == [k]):
            raise ValueError("wrong word at visual boundary")
        checked.append(row)
    return checked


def compare(saved, orig, panel, joint):
    if not orig or sha(previous.RESULT) != orig:
        raise ValueError("original score hash")
    hist = read(previous.RESULT)
    if hist["roster"] != saved["test"] or previous.keyed(hist["predictions"])[1] != panel:
        raise ValueError("incorrect control")
    pictures = previous.images(panel)
    queries = previous.requests(panel, pictures)
    decoded = reconstruct(saved, "regression", queries, pictures, joint)
    old = load_rows(previous.ROWS, hist["rows"])
    near = {
        r["id"]: r
        for r in load_rows(run.output("regression_nearest"), saved["files"]["regression_nearest"])
    }
    groups = defaultdict(list)
    rows = []
    for r, d, q in zip(old, decoded, queries, strict=True):
        if q["id"] != r["id"] or r["input"] != q["surfaces"] or q["objects"] != r["objects"]:
            raise ValueError("different query")
        name = r["task"] + "." + (r["variant"][:-1] if r["task"] == "reading" else r["variant"])
        item = dict(
            id=r["id"],
            cluster=r["cluster"],
            condition=name,
            old=r["scores"]["visual"]["whole"],
            free=hit(d, r["target"]),
            new=d,
        )
        if r["id"] in near:
            z = near.pop(r["id"])
            if (
                len(z["similar"]) != 8
                or int(np.argmax(z["similar"])) != z["row"]
                or r["objects"][2 * z["row"] + 1] != z["object"]
            ):
                raise ValueError("bad matched positions")
            item.update(nearest=[z["object"]] == r["selected"], earlier=r["nearest"])
        groups[name].append(item)
        rows.append(item)
    if near:
        raise ValueError("unjoined cosine predictions")
    table = {}
    for name, tests in groups.items():

        def diff(new, old):
            before = sum(z[old] for z in tests)
            return dict(
                before=before,
                after=sum(z[new] for z in tests),
                **previous.contrast(
                    [z["cluster"] for z in tests], [int(z[new]) - int(z[old]) for z in tests]
                ),
            )

        table[name] = diff("free", "old")
        if table[name]["before"] != hist["scores"]["all"][name]["arms"]["visual"]["whole"]:
            raise ValueError("control changed")
        if "nearest" in tests[0]:
            table[name]["cosine"] = diff("nearest", "earlier")
    keep = (
        all(table[k]["interval"][0] > -0.02 for k in ("hand.different", "reading.whole", "reading.part"))
        and table["history.ordered"]["losses"] == 0
    )
    return rows, dict(retained=keep, panels=table)


def grade(pin, orig):
    if PUBLIC.exists():
        raise FileExistsError(PUBLIC)
    start = time.monotonic()
    if not pin or sha(run.FREEZE) != pin:
        raise ValueError("output hash")
    h = read(run.FREEZE)
    if sha(run.__file__) != h["source"] or h["bindings"] != run.model.sources():
        raise ValueError("changed implementation")
    if any(sha(run.output(k)) != v for k, v in h["files"].items()):
        raise ValueError("altered replies")
    fit, panel, glyphs, cases, b = run.verify(h["fit"], h["panel"], h["test"])
    if fit["selected"] != h["chosen"]:
        raise ValueError("incorrect fit")
    _, joint = language()
    raw = hand(h, panel, glyphs, cases, joint)
    scores = verdict(raw, h["chosen"])
    old, summary = compare(h, orig, b, joint)
    eligible = scores["registered"] and summary["retained"]
    write(
        PUBLIC,
        dict(
            freeze=pin,
            previous=orig,
            held=save_rows(NEW, raw),
            reused=save_rows(OLD, old),
            source=sha(__file__),
            selected=h["chosen"],
            new=scores,
            regression=summary,
            recommend=eligible,
            seconds=time.monotonic() - start,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print("verified", sha(PUBLIC), h["chosen"], scores, summary["retained"], eligible, flush=True)


if __name__ == "__main__":
    grade(*sys.argv[1:])
