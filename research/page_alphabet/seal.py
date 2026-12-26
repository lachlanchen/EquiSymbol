"""All real titles, addressed sheets, packets and feedback, without a reference read."""

from collections import Counter
import sys
from zipfile import ZipFile
from equisymbol.visual_dialogue import columns, volume, library, page_alphabet as p
from research.inline_glyphs import choose, traces
from research.visual_dialogue import common as c, responses
from research.visual_library import ledger
from . import study as s, write


def validate(source, spec):
    assert spec["requests"] == s.REQUESTS and len(source) == 128
    records = []
    totals = Counter()
    rates = Counter()
    for j, b in zip(range(0, 128, 8), spec["blocks"], strict=True):
        assert b["stamp"] == spec["stamp"] and b["offset"] == j
        home = s.W / "answers" / f"{j:03d}"
        assert c.read(home / "block.json") == b
        output = list(c.consume(home / "sequences.jsonl.gz", b["rows"]))
        seen = set()
        counts = Counter()
        with ZipFile(
            c.check(home / "ink.zip", b["archive"])
        ) as z, volume.library() as book:
            for row, actual in zip(source[j : j + 8], output, strict=True):
                given = traces.supplied(book, row)
                expected = ledger.summary(given)
                assert (
                    traces.identity(row) == actual["source"]
                    and len(actual["turns"]) == 6
                )
                for ask, x in zip(row["questions"], actual["turns"], strict=True):
                    assert (
                        x["question"] == ask["question"]
                        and x["title"]["limit"] == columns.MAX_TITLE
                    )
                    answer = responses.replay(z, x["title"], seen)
                    page, status = library.read_page(book, answer)
                    table = ledger.summary(page) if page else None
                    same = table == expected
                    assert x["shared"] == same and x["status"] == status
                    counts["requests"] += 1
                    counts["shared"] += same
                    counts["opened"] += page is not None

                    def inspect(k, claim, sheet, identity):
                        assert identity == claim["input"] and isinstance(
                            claim["fallback"], bool
                        )
                        if k.startswith("index"):
                            assert not claim["fallback"]
                        restored = traces.replay(z, seen, claim["answer"], sheet)
                        counts["fallback"] += claim["fallback"]
                        counts["decisions"] += len(restored.path)
                        counts[k] += 1

                    methods = x["methods"]
                    assert set(methods) == {"index", "page", "shift"}
                    for k in p.MODES:
                        a = methods[k]["actual"]
                        assert (a is None) == (page is None)
                        if a is not None:
                            inspect(k + "_actual", a, page, table)
                        if same:
                            assert methods[k]["supplied"] == a
                        else:
                            inspect(
                                k + "_extra", methods[k]["supplied"], given, expected
                            )
                    inspect("shift", methods["shift"]["supplied"], given, expected)
            assert len(z.namelist()) == len(seen) == b["packets"]
            assert (
                set(z.namelist()) == {x + ".eqg" for x in seen}
                and dict(counts) == b["calls"]
            )
        totals.update(counts)
        rates.update(b["latency"])
        records.extend(output)
        print("decoded", j + 8, flush=True)
    assert dict(totals) == spec["counts"] and dict(rates) == spec["latency"]
    return records


def reopen(pin):
    record = s.read("sealed", pin)
    spec = s.read("write", record["write"])
    source = choose.source(s.REQUESTS, "review")
    assert record["counts"] == spec["counts"]
    return source, validate(source, spec)


def main(pin):
    start = s.begin("sealed")
    spec = s.read("write", pin)
    fits, bindings = write.pins(spec["index"], spec["page"])
    assert bindings == spec["bindings"]
    source = choose.source(s.REQUESTS, "review")
    rows = validate(source, spec)
    assert len(rows) == 128
    s.publish(
        "sealed",
        start,
        bindings | s.bind(s.path("write"), s.R / "seal.py"),
        write=pin,
        requests=s.REQUESTS,
        counts=spec["counts"],
        weights={k: v["weights"] for k, v in fits.items()},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
