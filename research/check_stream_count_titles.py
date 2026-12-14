"""Independent aggregate replay. No request generation, model or scorer calls."""

from __future__ import annotations
from collections import Counter, defaultdict
from contextlib import ExitStack
from time import perf_counter
import base64
import sys
import numpy as np

from research import grade_stream_count_titles as grade
from research import check_stream_question_transfer as old
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

DOC = grade.raw.fit.data.PUB / "audit.json"
METHODS = ("spell", "student", "disabled", "counts")


def direct(shelves, archive, out, manifest, key, lex):
    by = defaultdict(list)
    tallies = Counter()
    for answer, scored, item, title in zip(archive, out, manifest["cases"], key["words"], strict=True):
        task = item["route"]
        assert old.hashlib.sha256(title.encode()).hexdigest() == item["title"]
        assert title == scored["key"] and answer["tag"] == scored["tag"]
        assert all(item[k] == v for k, v in answer["tag"].items())
        view = shelves[item["index"]]
        target = view.lookup(title)
        vector = {}
        for arm in METHODS:
            r = answer["results"][arm]
            word = r["literal"]
            entry = view.lookup(word) if word else None
            assert r["found"] == (entry.head if entry else None)
            fields = dict(
                title=word == title,
                returned=entry is not None,
                entry=bool(entry and target and entry.head == target.head),
            )
            if task in old.ALTERNATIVE:
                src = answer["results"][r["reuse"]] if "reuse" in r else r
                assert src["entry"] == r["entry"] and src["found"] == r["found"]
                gold = key["art"][item["ordinal"]]
                assert (
                    gold["family"] == item["group"]
                    and gold["targets"] == manifest["art"][item["ordinal"]]["targets"]
                )
                fields.update(old.fields(src["reply"], lex, gold, title, target, fields["entry"]))
                tallies["illustrated"] += 1
                tallies["shared"] += int("reuse" in r)
            assert fields == scored["scores"][arm]
            vector[arm] = fields
            tallies["calls"] += 1
        by[task].append((item["ordinal"], vector))
        if task.startswith("direct-"):
            by[task + "/" + item["cohort"]].append((item["ordinal"], vector))
    return by, tallies


def replay(table, groups, additional):
    checked = 0
    max_gap = 0.0
    for section, columns in table.items():
        a, b = old.CROSS.get(section, (section, section))
        first, second = groups[a], groups[b]
        assert [q[0] for q in first] == [q[0] for q in second]
        n = len(first)
        size = (
            2
            if (
                section in old.PAIR
                or (additional and (section.startswith("direct-") or section == "both_languages"))
            )
            else 1
        )
        assert not n % size
        blocks = n // size
        random = np.random.Generator(np.random.PCG64(8123117)).integers(blocks, size=(10000, blocks))
        for metric, values in columns.items():
            assert values["n"] == n and values["units"] == blocks
            y = np.array(
                [
                    [p[method][metric] and q[method][metric] for method in METHODS]
                    for (_, p), (_, q) in zip(first, second, strict=True)
                ],
                dtype=np.int32,
            )
            assert values["hits"] == dict(zip(METHODS, y.sum(0).tolist(), strict=True))
            for j, key in enumerate(METHODS[:-1]):
                d = y[:, -1] - y[:, j]
                r = values["changes"][key]
                assert r["gains"] == int((d == 1).sum()) and r["losses"] == int((d == -1).sum())
                change = d.reshape(blocks, size).sum(1)[random].sum(1) / n
                endpoints = np.percentile(change, [2.5, 97.5])
                max_gap = max(
                    max_gap,
                    float(np.max(np.abs(endpoints - r["interval"]))),
                    abs(float(d.sum()) / n - r["delta"]),
                )
                checked += 1
    assert max_gap < 1e-14
    return dict(intervals=checked, max_gap=max_gap)


def main(pin):
    t = perf_counter()
    cq = cpu()
    assert __debug__ and sha(grade.DOC) == pin and not DOC.exists()
    result = read(grade.DOC)
    assert result["arithmetic"] == sha(grade.__file__) and result["condition"] == list(METHODS)
    assert sha(old.NATIVE) == old.NATIVE_HASH
    lex = [base64.b64decode(cell) for cell in read(old.NATIVE)["bytes"]]
    freeze, panels = grade.raw.complete(result["source"])
    summaries = {}
    with ExitStack() as context:
        shelves = {s: context.enter_context(old.reader(s, pictures=False)) for s in ("fit", "test")}
        assert {k: v.identity for k, v in shelves.items()} == freeze["bindings"]["setup"]["indices"]
        for name, (_, m) in zip(grade.raw.PANELS, panels, strict=True):
            source = grade.raw.fit.panel
            additional = name == "additional"
            keys = read(source.HOME / source.LOCAL[2] if additional else old.TRUTH)
            stats = result["panels"][name]
            by, margins = direct(
                shelves,
                load_rows(grade.raw.path(name), freeze["output"][name]["digest"]),
                load_rows(grade.ledger(name), stats["ledger"]),
                m,
                keys,
                lex,
            )
            assert margins["illustrated"] - margins["shared"] == stats["replies"]
            summaries[name] = {**margins, **replay(stats["metrics"], by, additional)}
            print(name, summaries[name], flush=True)
    bill = receipt(cq, t)
    assert not bill["swap_bytes"]
    write(
        DOC, dict(code=sha(__file__), decoder=sha(old.__file__), source=pin, panels=summaries, cost=bill)
    )
    print(sha(DOC), bill)


if __name__ == "__main__":
    main(*sys.argv[1:])
