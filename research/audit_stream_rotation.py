"""Recount all logits and answered pixels, then independently reconstruct the questions."""

from collections import Counter
from contextlib import ExitStack
from time import perf_counter
import sys
from zipfile import ZipFile
from research import emit_stream_rotation as emit
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha

data = emit.data
REPORT = data.PUBLIC / "audit.json"
CODE = (
    "research/audit_stream_rotation.py",
    "research/grade_stream_page_quotation.py",
    "research/grade_stream_glance.py",
    "radial/stream_edges.py",
)


def verify_ink(pin):
    info, records = emit.sealed(pin)
    tally = Counter()
    drift = ties = length = used_rows = 0
    used = set()
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(emit.PRIVATE / "answers.zip"))
        files = {a: stack.enter_context((emit.PRIVATE / (a + ".logits")).open("rb")) for a in emit.ARMS}
        for row, (index, q, p) in zip(records, data.inputs(emit.SOURCE), strict=True):
            assert row == index | dict(arms=row["arms"], scores=row["scores"])
            assert set(row["arms"]) == set(row["scores"]) == set(emit.ARMS)
            assert q == q.strip_labels() and p == p.strip_labels()
            for a, v in row["arms"].items():
                assert v["arm"] == a
                n, top, d = data.grade.check(archive, p, v, files, row)
                tally[a] += 1
                tally["legal"] += n
                ties += int(top > 1)
                length += v["length"]
                used.add(v["rgba"])
                drift = max(drift, d)
            used_rows += 1
            if used_rows % 512 == 0:
                print("verified", used_rows, flush=True)
        assert all(not f.read(1) for f in files.values())
        assert set(archive.namelist()) == used and len(archive.namelist()) == len(used) == info["unique"]
    assert tally == info["counts"] and used_rows == info["requests"]
    return dict(
        **tally,
        requests=used_rows,
        answers=len(emit.ARMS) * used_rows,
        returned_cells=length,
        ties=ties,
        probability_error=drift,
    )


def reform(trial, kind, turn, slot):
    """Walk source addresses once, keeping or dropping each original cell by role."""
    count = 4 if kind in {"four", "double"} else 2
    pairs = trial["spans"][:count]
    first = [a for a, b in pairs]
    assert len(set(first)) == len(first)
    stage = sorted(first)
    answer = []
    page = []
    for pos, original in enumerate(trial["source"]):
        owner = next((k for k, (left, right) in enumerate(pairs) if left <= pos < right), None)
        if owner == slot:
            answer.append(len(page))
        if pos in first:
            index = (stage.index(pos) + turn) % count
            page.append(trial["tiles"][index])
            if kind == "double":
                page.append(trial["tiles"][index + 4])
        elif owner is None or kind == "initial":
            page.append(original)
    left = answer[0]
    width = len(answer) if kind == "initial" else (2 if kind == "double" else 1)
    return page, left, left + width


def verify_trials():
    doc = data.verify(emit.SOURCE)
    folder = data.STORE

    def rows(file):
        return load_rows(folder / file, doc["files"][file])

    with ZipFile(folder / "plates.zip") as z:
        bank = data.run.extra.restore(z)
    original = data.run.previous.inputs()
    _, joint = data.run.lexicon()
    distinct = set()
    origins = set()
    reqs = iter(rows("inputs.gz"))
    labels = iter(rows("answers.gz"))
    no_clue = data.run.transfer.study.BLANK.anonymous()
    total = cells = 0
    columns = Counter()
    for i, case in enumerate(rows("trials.gz")):
        assert case["group"] == i and case["doc"] not in origins
        origins.add(case["doc"])
        q, u, p = data.mixed(case["doc"], original, joint)
        assert data.page(case["source"], bank) == p and [data.page(r, bank) for r in case["asks"]] == [
            q,
            u,
        ]
        marks = data.page(case["tiles"], bank)
        now = {g.digest for g in marks.cells}
        assert len(now) == 8 and now.isdisjoint(distinct)
        distinct.update(now)
        for mode, repeats in (("two", 2), ("four", 4), ("double", 4), ("initial", 2)):
            targets = [set(), set()]
            for turn in range(repeats):
                for slot in (0, 1):
                    revised, a, b = reform(case, mode, turn, slot)
                    target = revised[a:b]
                    assert target and target[0] in case["tiles"] and target[0] not in targets[slot]
                    targets[slot].add(target[0])
                    for erase in (0, 1):
                        addr, gold = next(reqs), next(labels)
                        assert addr["index"] == total and revised == addr["p"]
                        if erase:
                            assert all(bank[k] == no_clue for k in addr["q"])
                        else:
                            assert case["asks"][slot] == addr["q"]
                        assert len(addr["q"]) == len(case["asks"][slot])
                        cells += len(addr["q"]) + len(revised)
                        assert gold == dict(
                            index=total,
                            group=i,
                            lang=case["lang"],
                            slot=slot,
                            mode=mode,
                            turn=turn,
                            erased=erase,
                            start=a,
                            end=b,
                            target=target,
                        )
                        columns[mode] += 1
                        total += 1
    assert next(reqs, None) is next(labels, None) is None
    assert cells == doc["total_cells"] and len(origins) * 8 == len(distinct) == doc["plates"]
    assert total == doc["requests"]
    return dict(
        questions=total, modes=columns, articles=len(origins), distinct=len(distinct), cells=cells
    )


def bindings(pin):
    return dict(freeze=pin, sources=emit.SOURCE, code={k: sha(k) for k in CODE})


def main(pin):
    start = perf_counter()
    root = cpu()
    if not __debug__ or REPORT.exists():
        raise ValueError("Keep the complete output check")
    record = verify_ink(pin)
    source = verify_trials()
    assert source["questions"] == record["requests"] and sha(emit.FREEZE) == pin
    report = dict(**bindings(pin), trials=source, outputs=record, cost=receipt(root, start))
    assert not report["cost"]["swap_bytes"]
    write(REPORT, report)
    print(sha(REPORT), source, record, report["cost"], flush=True)


def checked(pin, review):
    if not review or sha(REPORT) != review:
        raise ValueError("Require both independent checks")
    r = read(REPORT)
    assert all(r[k] == v for k, v in bindings(pin).items())
    assert r["trials"]["questions"] == r["outputs"]["requests"] == 6144
    return emit.sealed(pin)[1]


if __name__ == "__main__":
    main(*sys.argv[1:])
