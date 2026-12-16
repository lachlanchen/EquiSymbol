"""Recount every accelerated response from original images and terms of the prior experiment."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
import json
import sys
from time import perf_counter
from zipfile import ZipFile

from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from research.visual_reading import grade, replay, reserve as r
from . import measure, cache

OUT = cache.PUBLIC / "reuse.json"
LEDGER = cache.PRIVATE / "checked.gz"


def unchanged(a, b):
    return all(
        a.get(k) == b.get(k)
        for k in (
            "error",
            "length",
            "question",
            "left",
            "right",
            "visible",
            "observed",
            "spelling",
            "holes",
            "evidence",
            "visual",
        )
    )


def before(pin, original):
    if not __debug__ or sha(r.PUBLIC / "result.json") != pin:
        raise ValueError("Require original reading results")
    previous = read(r.PUBLIC / "result.json")
    assert previous["answers"] == original and previous["code"] == {c: sha(c) for c in grade.CODE}
    return previous


def relative(native, previous, table, check):
    speed = {}
    for name in measure.STUDY.names:
        latency = {}
        equal = check[name]["changed"] == 0 and check[name]["unmatched_timed"] == 0
        for view in measure.STUDY.views:
            label = name + "-" + view
            fast = table[label]
            ordinary = previous["timing"][label]
            ratio = ordinary["full"]["median_seconds"] / fast["full"]["median_seconds"]
            latency[view] = dict(
                full=ratio,
                physical=ordinary["physical"]["median_seconds"] / fast["physical"]["median_seconds"],
            )
            equal &= ordinary["unchanged"] == fast["unchanged"] == fast["calls"]
        speed[name] = dict(
            identity=equal,
            measured=latency,
            cold_load=previous["models"][name]["load"] / native["models"][name]["load"],
            accepted=equal and all(v["full"] > 1 for v in latency.values()),
        )
    return speed


def replay_page(d, t, photo, reader, before, other, archives, get, press, checks):
    @lru_cache(maxsize=None)
    def scan(original, key):
        if key is None:
            return None
        col = archives["old" if original else "crops"]
        value = json.loads(replay.verify.verified_bytes(col, key))
        value.pop("confidence", None)
        return value

    fresh = replay.assess(measure.STUDY, d, press, reader, t, photo, other, get)
    for x, y in zip(reader, before, strict=True):
        assert all(
            x[k] == y[k]
            for k in (
                "ordinal",
                "id",
                "key",
                "slot",
                "condition",
                "format",
                "clock",
                "camera",
                "question",
                "raster",
            )
        )
        a, b = x["reply"], y["reply"]
        group = checks[x["camera"]]
        group["n"] += 1
        same_boxes = scan(False, a.get("scan")) == scan(True, b.get("scan"))
        same_response = unchanged(a, b)
        group["changed"] += int(not (same_boxes and same_response))
        group["different_page"] += int(not same_boxes)
        group["different_reply"] += int(not same_response)
        group["score_change"] += int(a.get("score") != b.get("score"))
        if "score" in a and "score" in b:
            group["max_score_delta"] = max(group["max_score_delta"], abs(a["score"] - b["score"]))
        for actual, earlier in zip(x["timing"], y["timing"], strict=True):
            group["unmatched_timed"] += int(
                not (same_boxes and same_response and actual["verified"] and earlier["verified"])
            )
    return fresh


def main(freeze, pin):
    t = perf_counter()
    root = cpu()
    if OUT.exists() or LEDGER.exists():
        raise FileExistsError("Preserve the assessment")
    doc = measure.frozen(freeze)
    original = doc["bindings"]["original"]
    previous = before(pin, original)
    base = measure.base.closed(measure.ORIGINAL, original)
    press, docs, photos = measure.base.enrollment(measure.STUDY)
    old = replay.native_rows(measure.ORIGINAL, base, docs, photos)
    new = replay.native_rows(measure.STUDY, doc, docs, photos)
    assert set(new) == set(old)
    gen, meta = replay.comparisons(measure.STUDY, base, previous["control"])
    exposed = replay.exposure.verify(base["bindings"]["inputs"][2])
    raw = list(load_rows(r.PRIVATE / "grades.jsonl.gz", previous["ledger"]))
    assert sha(r.Y) == read(r.OUT)["targets"]
    answers = read(r.Y)
    checks = {name: Counter() for name in measure.STUDY.names}
    scored = []
    seen = {}
    with ExitStack() as stack:
        archives = {
            k: stack.enter_context(ZipFile(measure.STUDY.archive / (k + ".zip")))
            for k in ("answers", "crops", "pages")
        }
        archives["old"] = stack.enter_context(ZipFile(measure.ORIGINAL.archive / "crops.zip"))

        def get(kind, key):
            seen.setdefault(kind, set()).add(key)
            return replay.verify.verified_bytes(archives[kind], key)

        for n, (d, target, photo, record) in enumerate(zip(docs, answers, photos, raw, strict=True), 1):
            i = d["id"]
            next_record = replay_page(
                d, target, photo, new[i], old[i], gen[i], archives, get, press, checks
            )
            next_record["overlap"] = exposed[i]
            assert i == record["id"] and exposed[i] == record["overlap"]
            for label, items in next_record["scores"].items():
                if label.startswith("qwen-"):
                    assert items == record["scores"][label]
                else:
                    for x, y in zip(items, record["scores"][label], strict=True):
                        k = "local" if label.startswith("glyph") else label.split("-")[0]
                        checks[k]["different_grade"] += int(x["exact"] != y["exact"])
                        checks[k]["different_spelling_grade"] += int(x["spelling"] != y["spelling"])
            scored.append(next_record)
            if n % 128 == 0:
                print("recovered", n, flush=True)
        assert all(seen[k] == set(archives[k].namelist()) for k in ("answers", "pages", "crops"))
    for k, values in checks.items():
        assert values["n"] == doc["models"][k]["calls"]
        if not values["changed"]:
            assert values["different_grade"] == values["different_spelling_grade"] == 0
    h = save_rows(LEDGER, scored)
    assert scored == list(load_rows(LEDGER, h))
    clock = grade.timing(scored)
    performance = grade.summarize(scored, "new")
    prices = relative(doc, previous, clock, checks)
    device = grade.devices(doc, meta)
    old_device = previous["decision"]["hardware"]
    if not device or device != old_device:
        for v in prices.values():
            v["accepted"] = False
    gate = grade.decide("new", performance, doc, meta, clock)
    camera = "joint" if previous["decision"]["robustness"] else "local"
    delivery = dict(default_camera=camera, reuse={k: d["accepted"] for k, d in prices.items()})
    costs = receipt(root, t)
    assert costs["seconds"] < 1800 and not costs["swap_bytes"]
    result = dict(
        freeze=freeze,
        baseline=pin,
        code=sha(__file__),
        ledger=h,
        compared=checks,
        speed=prices,
        delivery=delivery,
        same_hardware=bool(device and device == old_device),
        all=performance,
        timing=clock,
        decision=gate,
        cost=costs,
    )
    write(OUT, result)
    print("verified", delivery, prices, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
