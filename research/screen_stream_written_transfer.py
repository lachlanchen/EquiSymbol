"""Screen actual scalar streams in the retained dialogue and page archives."""

from __future__ import annotations

from collections import Counter
from time import perf_counter
from types import SimpleNamespace
import sys
import numpy as np
from numba import njit

from research import reserve_stream_double_transfer as extend
from research.reserve_stream_written_transfer import PUBLIC, PRIVATE, corpus as d, screen as scan, base
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from radial.stream_codec import START, END, LIMIT
from radial.stream_dialogue import ID_MASK

NOMINATED = "4a7a96316ca94024e14d9591fae16bafaf3eac49c8016d6d7d8159edd761b766"
INDEX = "db3259f6302e2dbdb9cd66b9ac571d126c8a271d9376d59ad8ff59a82b6dd203"
CODE = "research/screen_stream_written_transfer.py"
OUTPUT = PUBLIC / "corpus-check.json"
LOCAL = PRIVATE / "witnesses.json"


@njit
def split(tokens, offsets, lengths):
    """Detach flags, delimit each nonempty field, and ignore every unselected episode."""
    result = np.empty(2 * int(lengths.sum()), np.uint16)
    pos = 0
    n = 0
    markers = 0
    for i in range(len(offsets)):
        j = int(offsets[i])
        stop = j + int(lengths[i])
        if (
            j < 0
            or stop > len(tokens)
            or stop - j < 5
            or tokens[j] != START
            or tokens[stop - 1] & ID_MASK != END
        ):
            raise ValueError("Wrong record boundary")
        inside = False
        while j < stop:
            piece = tokens[j] & ID_MASK
            j += 1
            if piece < LIMIT:
                if not inside:
                    result[pos] = START
                    pos += 1
                    inside = True
                result[pos] = piece
                pos += 1
            else:
                markers += 1
                if inside:
                    result[pos] = END
                    pos += 1
                    n += 1
                    inside = False
        if inside:
            raise ValueError("Open record")
    return result[:pos], n, markers


def spans(book, rows):
    previous = 0
    for k, item in enumerate(book["sources"]):
        stop = int(np.searchsorted(rows["file"], k, side="right"))
        if stop > previous:
            assert np.all(rows["file"][previous:stop] == k)
            yield k, item, rows[previous:stop]
        previous = stop
    assert previous == len(rows)


def probe(rows, book, codec):
    for _, item, z in spans(book, rows):
        x = d.original.symbols(item)
        for episode in z[:1024]:
            a = int(episode["offset"])
            b = a + int(episode["n"])
            run = []
            for symbol in x[a:b]:
                key = int(symbol) & ID_MASK
                if key >= LIMIT:
                    if run:
                        text = codec.decode(run)
                        if len(base.retained(text)) >= scan.WIDTH:
                            return text
                        run = []
                else:
                    run.append(key)
    raise ValueError("Missing positive dialogue probe")


def dialogue(book, rows, codec, header, engine, texts):
    witness = {}
    totals = Counter()
    per = {}
    found = np.zeros(len(texts), bool)
    for k, item, items in spans(book, rows):
        name = item["task"].split("/")[0]
        by_source = per.setdefault(name, Counter())
        tokens = d.original.symbols(item)
        for j in range(0, len(items), 16384):
            sub = items[j : j + 16384]
            pack, num, markers = split(tokens, sub["offset"], sub["n"])
            metrics, hits = engine.run(SimpleNamespace(inputs=[pack], header=header), 0, [])
            assert metrics["records"] == num and len(pack) - 2 * num + markers == int(sub["n"].sum())
            metrics.update(controls=markers, episodes=len(sub), tokens=int(sub["n"].sum()))
            totals.update(metrics)
            by_source.update(metrics)
            touched = hits[:, 0] > 0
            if (touched & ~found).any():
                hits[found] = 0
                verify = engine.confirm(codec, pack, hits, texts)
                assert len(verify) == int((touched & ~found).sum())
                for key, value in verify.items():
                    assert key not in witness
                    witness[key] = dict(file=k, first=j, **value)
            found |= touched
    expected = book["partitions"]["fit"]["total"]
    assert totals["episodes"] == expected["rows"] and totals["tokens"] == expected["positions"]
    assert totals["glyphs"] + totals["controls"] == read(d.ROWS)["fit"]["cells"]
    assert found[-1] and len(witness) == int(found.sum())
    return (
        dict(positive_probe=True, sets={k: dict(v) for k, v in per.items()}, totals=dict(totals)),
        found,
        witness,
    )


def grouping(single, double, hits):
    return dict(
        original=scan.cohort(single, hits[: len(single)]),
        separate=scan.cohort(double, hits[len(single) :]),
    )


def sources():
    if not __debug__ or sha(d.ROWS) != INDEX:
        raise ValueError("Changed visual dialogue index")
    return extend.admission(NOMINATED)


def bindings():
    return dict(
        first=extend.PREVIOUS,
        additional=NOMINATED,
        screen=sha(CODE),
        source=d.SOURCE,
        episodes=INDEX,
        normalization=scan.authorize(scan.SIGNED),
    )


def screened(pin):
    if not __debug__ or sha(OUTPUT) != pin:
        raise ValueError("External screening receipt required")
    a, b = sources()
    item = read(OUTPUT)
    if item["bindings"] != bindings() or item["witnesses"] != sha(LOCAL):
        raise ValueError("Modified passage check")
    excluded = read(LOCAL)["exclude"]
    assert all(isinstance(x, bool) for x in excluded) and len(excluded) == len(a) + len(b)
    assert grouping(a, b, excluded) == item["union"]
    return [s for s, f in zip(a, excluded[: len(a)], strict=True) if not f], [
        s for s, f in zip(b, excluded[len(a) :], strict=True) if not f
    ]


def main(pin):
    start = perf_counter()
    root = cpu()
    if pin != NOMINATED or OUTPUT.exists() or LOCAL.exists():
        raise ValueError("Check address and preserve original releases")
    a, b = sources()
    bind = bindings()
    book = d.strict()
    rows = d.original.rows("fit", book)
    info = scan.pages.authenticated(scan.ARCHIVE)
    omitted = read(scan.pages.DROPPED)
    codec, _ = scan.pages.lexicon()
    assert codec.sha == book["alphabet"]
    pools = scan.pages.reader(codec, "fit")
    texts = [x["context"] for x in a + b]
    n = len(texts)
    texts += scan.probes(codec, pools, omitted)
    texts.append(probe(rows, book, codec))
    screen = scan.Screen(texts)
    print("Searching", n, len(screen.address), "windows", flush=True)
    then = perf_counter()
    dialogs, old, dialogues = dialogue(book, rows, codec, pools.header, screen, texts)
    dialogs.update(seconds=perf_counter() - then, hits=grouping(a, b, old[:n]))
    print("dialogues", dialogs["hits"], dialogs["seconds"], flush=True)
    used = np.zeros(len(texts), bool)
    records = {}
    visits = {}
    for k, name in enumerate(scan.pages.GROUPS):
        then = perf_counter()
        stats, hits = screen.run(pools, k, omitted[name])
        assert hits[n + k, 0] > 0
        control = info["fit"]["groups"][name]
        assert stats["records"] == control["records"] and stats["glyphs"] == control["glyphs"]
        visits[name] = screen.confirm(codec, pools.inputs[k], hits, texts)
        assert len(visits[name]) == int((hits[:, 0] > 0).sum())
        used |= hits[:, 0] > 0
        records[name] = dict(
            **stats,
            positive_probe=True,
            seconds=perf_counter() - then,
            hits=int((hits[:n, 0] > 0).sum()),
        )
        print(name, stats["glyphs"], records[name]["hits"], round(perf_counter() - then, 2), flush=True)
    assert used[n:-1].all()
    totals = {k: sum(row[k] for row in records.values()) for k in scan.FIELDS}
    assert totals["records"] == 9258002 and totals["glyphs"] == 14692328578
    dropped = (used | old)[:n].tolist()
    write(LOCAL, dict(dialogues=dialogues, pretraining=visits, exclude=dropped))
    result = dict(
        bindings=bind,
        dialogues=dialogs,
        pretraining=dict(sets=records, totals=totals, hits=grouping(a, b, used[:n])),
        union=grouping(a, b, dropped),
        witnesses=sha(LOCAL),
        native=screen.code,
        windows=len(screen.address),
        keep=scan.sha256_bytes(screen.keep),
        table=scan.sha256_bytes(pools.table),
        cost=receipt(root, start),
    )
    assert not result["cost"]["swap_bytes"] and result["cost"]["seconds"] < 5400
    write(OUTPUT, result)
    print("Screened", result["union"], sha(OUTPUT), result["cost"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
