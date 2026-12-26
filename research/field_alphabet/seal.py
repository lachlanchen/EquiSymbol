"""Full byte replay, including the heading policy. No expected answer access."""

from collections import Counter
from zipfile import ZipFile
import sys
import cv2

from equisymbol.visual_dialogue import (
    field_reader,
    field_alphabet as m,
    columns,
    volume,
    library,
)
from research.inline_glyphs import choose, traces
from research.visual_library import ledger
from research.visual_dialogue import common as c, responses
from . import study as s, packets, write


def inspect(row, case, z, seen, counts, book, eye):
    given = traces.supplied(book, row)
    assert case["source"] == traces.identity(row) and len(case["turns"]) == 6
    for q, x in zip(row["questions"], case["turns"], strict=True):
        assert (
            q["question"] == x["question"] and x["title"]["limit"] == columns.MAX_TITLE
        )
        initial = responses.replay(z, x["title"], seen)
        base, status = library.read_page(book, initial)
        info, used = field_reader.check(eye, ledger.picture(q), initial)
        assert c.orjson.loads(c.orjson.dumps(info.record())) == x["point"]
        active, checked = library.read_page(book, used)
        assert status == x["status"] and checked == x["verified_status"]
        counts["requests"] += 1
        counts["points"] += info.evidence.route == "point"
        pages = dict(checked=active, ordinary=base, given=given)
        encoded, calls = {}, {}
        assert set(x["methods"]) == set(write.CHANNELS)
        rebuilt = {}
        for arm, (mode, view) in write.CHANNELS.items():
            page, rec = pages[view], x["methods"][arm]
            assert (rec is None) == (page is None)
            if rec is None:
                rebuilt[arm] = None
                continue
            sig = write.address(page)
            if sig not in encoded:
                bank = m.Bank.open(page)
                encoded[sig] = bank, ledger.summary(page)
                counts["encoded"] += 1
                counts["printed"] += bank.sources
                counts["available"] += sum(bank.available[m.N : m.END])
            bank, summary = encoded[sig]
            assert summary == rec["input"]
            key = (sig, mode, arm == "shift")
            if key in calls:
                other = calls[key]
                assert rec == x["methods"][other]
                rebuilt[arm] = rebuilt[other]
                continue
            calls[key] = arm
            report = rec["answer"]
            counts[arm] += 1
            counts["decisions"] += len(report["trace"])
            counts["fallback"] += report["fallback"]
            counts["cap"] += report["reason"] == "cap"
            rebuilt[arm] = dict(
                input=summary, answer=packets.replay(z, seen, bank, report)
            )
        x["claims"] = rebuilt


def validate(source, spec):
    cv2.setNumThreads(1)
    eye = field_reader.locator()
    assert len(source) == 128 and spec["requests"] == s.REQUESTS
    all_rows = []
    calls, rates = Counter(), Counter()
    with volume.library() as book:
        for i, rec in zip(range(0, 128, 8), spec["blocks"], strict=True):
            home = s.WRITTEN / f"{i:03d}"
            assert c.read(home / "block.json") == rec
            assert rec["offset"] == i and rec["stamp"] == spec["stamp"]
            rows = list(c.consume(home / "sequences.jsonl.gz", rec["rows"]))
            seen, counts = set(), Counter()
            with ZipFile(c.check(home / "ink.zip", rec["archive"])) as z:
                for r, x in zip(source[i : i + 8], rows, strict=True):
                    inspect(r, x, z, seen, counts, book, eye)
                assert len(seen) == rec["packets"] == len(z.namelist())
                assert set(z.namelist()) == {h + ".eqg" for h in seen}
            assert rec["calls"] == dict(counts)
            calls.update(counts)
            rates.update(rec["latency"])
            all_rows.extend(rows)
            print("decoded", i + 8, flush=True)
    assert spec["counts"] == dict(calls) and spec["latency"] == dict(rates)
    return all_rows


def reopen(pin):
    sealed = s.read("sealed", pin)
    spec = s.read("write", sealed["write"])
    assert spec["counts"] == sealed["counts"]
    source = choose.source(s.REQUESTS, "review")
    return source, validate(source, spec)


def main(pin):
    start = s.begin("sealed")
    spec = s.read("write", pin)
    fits, bound = write.pins(spec["replay"])
    assert bound == spec["bindings"]
    rows = validate(choose.source(s.REQUESTS, "review"), spec)
    assert len(rows) == 128
    s.publish(
        "sealed",
        start,
        bound | s.bind(s.path("write"), s.R / "seal.py"),
        write=pin,
        requests=s.REQUESTS,
        counts=spec["counts"],
        streams=sum(r["packets"] for r in spec["blocks"]),
        weights={k: v["weights"] for k, v in fits.items()},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
