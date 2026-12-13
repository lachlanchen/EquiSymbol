"""Check all question and picture addresses on the actual input-only paths."""

import time

from radial.stream_local_words import prepare
from radial.stream_edition import bind_page, entry
from radial.stream_foreign_words import bind
from research import emit_stream_dialogue as driver
from research import stream_dialogue_inputs as sheets
from research.stream_legend import write, sha

RECORD = sheets.OUT / "source-replay.json"


def main():
    mark = time.perf_counter()
    root = sheets.cpu()
    if RECORD.exists():
        raise FileExistsError(RECORD)
    signed = driver.signatures()
    native, other = driver.compare.lexicons()
    _, questions, roster = sheets.projections(driver.lookup.ARTICLE)
    plan = list(range(len(roster)))
    index, cells = driver.recover(native, roster, plan)
    observed = []
    spans = {}
    for i, row in enumerate(roster):
        packet = row["packet"]
        q = driver.lookup.restore(native, sheets.FOLDER, packet)
        assert q.project() == questions[row["example"]]["question"]
        doc = driver.lookup.restore(native, sheets.FOLDER, row["article"])
        envelope = prepare(native, doc, q)
        assert [g.digest for g in envelope.images.cells] == row["bank"]
        for arm in ("native", "direct", "handles"):
            bound = (
                envelope.bind(native)
                if arm == "native"
                else bind(other.alphabet.encode, envelope.message, handles=arm == "handles")
            )
            assert tuple(row[arm]) == bound.prompt and not bound.target
        if not i % 512:
            print("readback", i, flush=True)
    for arm in driver.ARMS:
        p = driver.requests(roster, plan, index, arm)
        batches = list(driver.groups(p, 1024 if arm == "native" else 2048, 256))
        assert all(k == 256 for k, z in batches)
        assert sorted(n for k, z in batches for n in z) == plan
        for x, r in zip(p, roster, strict=True):
            assert [cells[k].digest for k in x.objects] == r["bank"]
        spans[arm] = dict(n=len(p), max=max(len(x.prompt) for x in p), batches=len(batches))
    plain = bind_page(native.alphabet.encode, "word?", entry(None, ()))
    assert not plain.objects
    extended, offsets = driver.tests()
    glyphs, repeated = driver.compare.raw_input(extended, offsets)
    for use_numbers in (False, True):
        bound = driver.compare.make_requests(native, other, repeated, use_numbers)
        batches = list(driver.groups(bound, 2048, 64))
        located = sorted(j for n, z in batches for j in z)
        assert located == [i for i, b in enumerate(bound) if b is not None]
        assert all(k == 64 for k, z in batches)
        observed.append(
            dict(
                handles=use_numbers,
                rows=len(repeated),
                capacity=len(bound) - len(located),
                pictures=len({k for r in repeated for k in r["objects"]}),
                glyphs=len(glyphs),
                max=max(len(b.prompt) for b in bound if b),
                batches=len(batches),
            )
        )
    assert signed == driver.signatures()
    out = dict(
        bindings=signed,
        verification=sha(__file__),
        articles=spans,
        transfer=observed,
        unique_pictures=len(index),
        cost=sheets.receipt(root, mark),
    )
    write(RECORD, out)
    print("checked", sha(RECORD), spans, observed, flush=True)


if __name__ == "__main__":
    main()
