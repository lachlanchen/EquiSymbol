"""Locate each recorded subject relative to all minimum-edit paths, retaining ambiguous cases."""

from collections import Counter, defaultdict
import sys
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import struct

from research.line_context import audit, collect, compare, recount
from research.line_eye import align, measures, run
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

DEST = Path("evidence/stream-v1/page-encoder/writing/library/photographs/lines/context/placement/")
PRIVATE = Path(".local/stream-v1/page-encoder/writing/library/photographs/lines/context/placement/")
PIN = "7236371ca9fd4b75db41262bf3185acf02eda2555f0fa7deeae85e30699e7940"


def diagnose(x, y, subject, span, raw, space):
    n = x.count(subject)
    good = span is not None and y[slice(*span)] == [subject]
    support = set(x)
    info = Counter(
        n=1,
        typed_size=len(x),
        measured_size=len(y),
        typed_spaces=x.count(space),
        measured_spaces=y.count(space),
        foreign=sum(g not in support for g in y),
        selected=int(good),
        visible=int(subject in y),
        multi=int(n != 1),
        single_error=int(not good and span is not None and span[1] == span[0] + 1),
    )
    if n != 1:
        return info, None
    report = align.placement(x, y, x.index(subject), span)
    if report["case"] != "unique":
        info["ambiguous_or_deleted"] = 1
        return info, None
    info["unique"] = 1
    info[report["joint"]] = 1
    if report["joint"] != "missed_correct":
        return info, None
    if span is None:
        info["missing"] = 1
        return info, None
    a, b = span
    assert 0 <= a < b <= len(y)
    j = report["position"]
    info["before" if b <= j else "after" if a > j else "overlap"] = 1
    if b - a != 1:
        info["multiple"] = 1
    elif y[a] in support:
        info["present"] = 1
    else:
        info["absent"] = 1
        info["raw"] = int(raw[a])
        return info, y[a]
    return info, None


def pack(group, types):
    assert group["n"] == group["unique"] + group["multi"] + group["ambiguous_or_deleted"]
    assert group["unique"] == sum(
        group[k] for k in ("missed_correct", "missed_wrong", "chosen_correct", "chosen_wrong")
    )
    assert group["missed_correct"] == sum(group[k] for k in ("absent", "present", "multiple", "missing"))
    assert group["absent"] == sum(types.values())
    return dict(
        counts=dict(group), distinct_absent=len(types), max_absent=max(types.values(), default=0)
    )


def main(pin, checked):
    start = perf_counter()
    root = cpu()
    assert __debug__ and sha(DEST / "plan.md") == PIN
    assert sha(compare.REPORT) == pin and sha(recount.DEST) == checked
    report = read(compare.REPORT)
    assert read(recount.DEST)["input"] == pin
    out = DEST / "result.json"
    if out.exists():
        raise FileExistsError("Existing diagnosis")
    manifest, base, second, _ = audit.setups(report["freeze"], report["control"])
    rows = load_rows(compare.GRADES, report["grades"])
    stats = defaultdict(Counter)
    extra = defaultdict(Counter)
    private = sha256()
    scored = 0
    for j, (src, grades, *answers) in enumerate(
        zip(
            collect.roster("repeat"),
            rows,
            *(collect.records(manifest, k) for k in collect.METHODS),
            strict=True,
        )
    ):
        c, i, face, key, png = src
        if c == "paragraph":
            continue
        sig = run.signature(c, i, face, key)
        assert sha256(png).hexdigest() == key and all(
            all(r[k] == v for k, v in sig.items()) for r in (grades, *answers)
        )
        a = second if c == collect.MORE else base
        meta, t, title, _ = a.answer(c, i, face, key)
        image = run.photo(png)
        x = a.forms(t)
        space = a.forms(" ")[0]
        assert x.count(title) and space == a.symbols[0]
        for m, r in zip(collect.METHODS, answers, strict=True):
            grade = grades["answers"][m]["working"]
            y = []
            raw = []
            boxes = [box for _, cells in r.get("rectangles", []) for box in cells]
            for letter, box in zip(r.get("letters", []), boxes, strict=True):
                k = letter[10]
                raw.append(k is None)
                if k is None:
                    g = image.crop(box)
                    y.append(sha256(struct.pack("<II", *g.size) + g.tobytes()).digest())
                else:
                    y.append(a.symbols[k])
            decision = r.get("working", {})
            if y:
                assert measures.digest(y) == decision["ink"]
            span = measures.title(decision["reference"], y) if decision.get("status") == "ok" else None
            counts, absent = diagnose(x, y, title, span, raw, space)
            assert counts["selected"] == grade["title"]
            assert counts["visible"] == grade["visible"]
            assert (tuple(y) == x) == grade["full"]
            group = meta["language"] + "_" + face
            if c != "earlier":
                group = meta["split"] + "_" + group
            address = c + "/" + group + "/" + m
            stats[address].update(counts)
            if absent is not None:
                extra[address][absent] += 1
            private.update(repr((j, address, sorted(counts.items()), absent)).encode())
            scored += 1
        if (j + 1) % 1024 == 0:
            print("checked", j + 1, flush=True)
    assert scored == 6144 * 6
    table = {k: pack(g, extra[k]) for k, g in stats.items()}
    for key, values in table.items():
        c, name, m = key.split("/")
        measure = report[c][name]["summary"]
        rec = values["counts"]
        assert rec["n"] == measure["n"]
        assert all(
            rec[k] == measure["methods"][m]["working"][ref]
            for k, ref in (("selected", "title"), ("visible", "visible"))
        )
    focus = stats["second/test_zh_mono/context"]
    decision = 2 * focus["absent"] > focus["missed_correct"]
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 1800
    write(
        out,
        dict(
            input=pin,
            recount=checked,
            plan=PIN,
            code=sha(__file__),
            align=sha(align.__file__),
            control=report["control"],
            observations=scored,
            ledger_digest=private.hexdigest(),
            table=table,
            absent_majority=decision,
            cost=cost,
        ),
    )
    print(sha(out), decision, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
