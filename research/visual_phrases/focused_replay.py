"""Compare complete visual traces before using a single earlier grade."""

from collections import defaultdict
from contextlib import ExitStack
import json
import sys
from time import perf_counter
from zipfile import ZipFile

from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.context_words import requests as q, reserve as r
from research.emit_stream_inline import receipt
from research.glyph_law.inputs import bounds
from research.visual_reading import replay

from . import focus, emit, grade, analysis, focused_readings as measured, prepare as p

OUT = p.PUBLIC / "focused-result.json"
DIFFERENCES = p.PRIVATE / "focused-identity.gz"
ARM = measured.ARM
SLOTS = ("visual", "evidence")


def scan_identity(first, second):
    if first is None or second is None:
        return first is second, 0.0
    a = dict(first)
    b = dict(second)
    x, y = a.pop("confidence"), b.pop("confidence")
    if a != b or len(x) != len(y) or len(x) != a["n"]:
        return False, 0.0
    if any(not 0 <= k <= 1 for k in x + y):
        raise ValueError("Invalid optical probability")
    d = max((abs(left - right) for left, right in zip(x, y, strict=True)), default=0.0)
    return d <= focus.TOLERANCE, d


def equivalent(u, v, lookup):
    a, b = dict(u), dict(v)
    x, y = [lookup(i, "crops", s.pop("scan", None)) for i, s in enumerate((a, b))]
    ok, d = scan_identity(json.loads(x) if x else None, json.loads(y) if y else None)
    fields = {}
    for f in SLOTS:
        left, right = [lookup(i, "answers", s.get(f)) for i, s in enumerate((a, b))]
        fields[f] = left == right
    same, gap = focus.compare(a, b)
    return dict(
        same=same and ok and all(fields.values()),
        fields=same,
        scan=ok,
        pictures=fields,
        confidence=d,
        probability=gap,
    )


def sweep(reader, stamp, docs, photos):
    def fetch(name):
        path = name + ".gz"
        return load_rows(reader.FOLDER / path, stamp["files"][path])

    items = list(fetch("calls"))
    times = list(fetch("clock"))
    methods = list(stamp["models"])
    assert methods[0] == ARM and len(items) == 3080 * len(methods) and len(times) == 768 * len(methods)
    calls = items[:3080]
    for meta, call in zip(emit.prior.work(docs, photos, ARM), calls, strict=True):
        assert call == meta | replay.price(call) | dict(reply=call["reply"])
        call["timing"] = []
    for (s, i), row in zip(q.sweeps(calls), times[:768], strict=True):
        assert row["index"] == i and row["sweep"] == s and row["camera"] == ARM
        replay.price(row)
        assert row["verified"] == (row["difference"] is None)
        calls[i]["timing"].append(row)
    return calls


def trace_pair(a, b):
    _, docs = q.inputs(p.REQUESTS)
    photos = read(q.LEDGER)
    old = sweep(emit, a, docs, photos)
    fresh = sweep(measured, b, docs, photos)
    logs = []
    with ExitStack() as stack:
        files = {
            (i, k): stack.enter_context(ZipFile(s.FOLDER / (k + ".zip")))
            for i, s in enumerate((emit, measured))
            for k in ("answers", "crops")
        }
        seen = defaultdict(set)

        def lookup(i, name, digest):
            if digest is None:
                return None
            seen[i, name].add(digest)
            return replay.verify.verified_bytes(files[i, name], digest)

        for j, (prior, now) in enumerate(zip(old, fresh, strict=True)):
            record = equivalent(prior["reply"], now["reply"], lookup)
            n = len(now["timing"])
            assert n == len(prior["timing"]) == (3 if now["clock"] else 0)
            # Repetitions in the new clock must be bit stable against its own first answer.
            stable = sum(t["verified"] for t in now["timing"])
            for t in now["timing"]:
                if not t["verified"]:
                    equivalent(prior["reply"], t["difference"], lookup)
            logs.append(
                dict(
                    index=j,
                    format=now["format"],
                    condition=now["condition"],
                    repeats=n,
                    stable=stable,
                    **record,
                )
            )
        for key, z in files.items():
            if key[0] == 1:
                assert len(seen[key]) == len(z.namelist()) and seen[key] == set(z.namelist())
    return logs, fresh


def summarize(logs):
    def count(items):
        return dict(
            rows=len(items),
            same=sum(int(z["same"]) for z in items),
            scans=sum(int(z["scan"]) for z in items),
            replies=sum(int(z["fields"]) for z in items),
            pictures={k: sum(int(z["pictures"][k]) for z in items) for k in SLOTS},
            repeated=sum(z["repeats"] for z in items),
            stable=sum(z["stable"] for z in items),
            max_confidence=max(z["confidence"] for z in items),
            max_probability=max(z["probability"] for z in items),
        )

    overall = count(logs)
    return dict(
        total=overall,
        complete=overall["rows"] == overall["same"] == 3080
        and overall["stable"] == overall["repeated"] == 768,
        by_condition={
            v + "-" + c: count([z for z in logs if z["format"] == v and z["condition"] == c])
            for v in r.VIEWS
            for c in emit.base.large.ASK
        },
    )


def apply_clock(records, fresh):
    """Only replace timing. Do not change a grade on the original panel."""
    for y in fresh:
        row = records[y["ordinal"]]
        assert (row["id"], row["key"]) == (y["id"], y["key"])
        key = replay.native(ARM, y["format"], y["condition"])
        x = row["scores"][key][y["slot"]]
        assert x["slot"] == y["slot"] and len(y["timing"]) == len(x["timing"])
        clock = []
        for t in y["timing"]:
            assert t["verified"]
            clock.append(
                dict(
                    sweep=t["sweep"],
                    identical=True,
                    **replay.price(t),
                    **{k: x[k] for k in ("exact", "spelling", "both_criteria")},
                )
            )
        x["timing"] = clock


def compare_times(timing, control):
    detail = {}
    for v in r.VIEWS:
        k = ARM + "-" + v
        x, y = [a[k]["full"] for a in (control, timing)]
        detail[v] = dict(
            before=x["median_seconds"],
            after=y["median_seconds"],
            saved=1.0 - y["median_seconds"] / x["median_seconds"],
            request_saved=1.0 - y["median_ms"] / x["median_ms"],
            p95_saved=1.0 - y["p95_ms"] / x["p95_ms"],
        )
    return detail


def transfer(x, fresh, a, b):
    total = x["stats"]
    records = list(load_rows(grade.LEDGER, x["ledger"]))
    assert len(records) == 385
    baseline = analysis.cost_per_hit(records, analysis.NAMES)
    assert baseline == x["timing"]
    apply_clock(records, fresh)
    times = analysis.cost_per_hit(records, analysis.NAMES)
    assert all(t == baseline[k] for k, t in times.items() if not k.startswith(ARM + "-"))
    old = read(grade.original.OUT)
    generator = read(grade.generator.OUT)
    assert sha(grade.original.OUT) == a["bindings"]["reference"]
    assert sha(grade.generator.OUT) == x["inputs"][1]
    assert x["decision"] == analysis.decision(total, a, old, generator, baseline)
    summary = b | dict(models=a["models"] | b["models"])
    decision = analysis.decision(total, summary, old, generator, times)
    delta = compare_times(times, baseline)
    eligible = x["decision"]["recommend"] and decision["recommend"]
    matched = decision["same_device"] and decision["device"] == x["decision"]["device"]
    faster = all(y["saved"] >= 0.1 for y in delta.values())
    eligible_fast = bool(eligible and matched and faster)
    return dict(
        timing=times,
        comparison=delta,
        clock=decision,
        same_machine=matched,
        clears_ten_percent=faster,
        reader_eligible=eligible,
        recommend=eligible_fast,
        hundred_pass=eligible_fast and decision["matched_100x_pass"],
        hundred_request=eligible_fast and decision["matched_single_100x"],
    )


def main(pin):
    start = perf_counter()
    owner = bounds(10, False)
    if not __debug__ or OUT.exists() or DIFFERENCES.exists():
        raise ValueError("Keep initial results")
    b = measured.closed(pin)
    bind = b["bindings"]
    a = emit.closed(bind["original"])
    assert a["models"][ARM]["inventory"] == b["models"][ARM]["inventory"]
    assert a["models"][ARM]["register"] == b["models"][ARM]["register"]
    logs, calls = trace_pair(a, b)
    comparison = summarize(logs)
    result = None
    if comparison["complete"]:
        assert sha(grade.OUT) == bind["inputs"][1]
        original = read(grade.OUT)
        assert original["inputs"][0] == bind["original"]
        assert all(sha(f) == h for f, h in original["code"].items())
        result = transfer(original, calls, a, b)
    ledger = save_rows(DIFFERENCES, logs)
    assert logs == list(load_rows(DIFFERENCES, ledger))
    cost = receipt(owner, start)
    assert cost["seconds"] < 5400 and cost["swap_bytes"] == 0
    write(
        OUT,
        dict(
            freeze=pin,
            control=bind["original"],
            grades=bind["inputs"][1],
            code=sha(__file__),
            identity=comparison,
            history=ledger,
            transfer=result,
            cost=cost,
        ),
    )
    print("verified", comparison["complete"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
