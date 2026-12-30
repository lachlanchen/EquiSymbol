"""Repaint each writer reply from the addressed source and glyph code table.

No model, reference file or article identifiers are used to choose a glyph.
"""

from collections import Counter
import math
import sys
from zipfile import ZipFile
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.window_reader import windows
from research.stream_camera import seal as original
from . import emit, materials, study as s


def puzzle(letters, q, p):
    # Code 0 is the stop. It is never an admissible address.
    codes = [None, *letters]
    place = {}
    for i, cell in enumerate(letters, 1):
        place[(cell.width, cell.height, cell.rgba)] = i
    assert len(place) == len(letters)
    ids = []
    for g in (*q, None, *p):
        if g is None:
            ids.append(0)
            continue
        key = g.width, g.height, g.rgba
        if key not in place:
            place[key] = len(codes)
            codes.append(g)
        ids.append(place[key])
    return codes, ids


def physical(field, request, record, slot, stream):
    if request == "clean":
        return field
    image = original.photo(stream[slot])
    boxes = original.bounds(record(slot), len(field), image)
    return original.crop(image, boxes)


def decode(codes, ids, raw, edges, base, data, arm, reply, evidence):
    assert data["seconds"] >= 0 and data["stop"] in ("cap", "eos")
    trail = data["trace"]
    reached = data["stop"] == "eos"
    assert 1 <= len(trail) <= s.MAXIMUM + 1 and (reached or len(trail) == s.MAXIMUM + 1)
    n = len(trail) - 1
    crossings = []
    assert n == len(reply) == len(evidence)
    stats = Counter()
    for t, values in enumerate(trail):
        code, action, site, prob, part, literal, rate, total = values
        assert all(math.isfinite(k) for k in values)
        assert all(isinstance(k, int) and not isinstance(k, bool) for k in values[:3])
        assert (
            0 <= literal <= part + 1e-6 and 0 < part <= prob + 1e-5 and prob <= 1.00001
        )
        assert 0 <= rate < 1 and (arm == "continue" or rate == 0)
        assert abs(total - 1) < 1e-4
        assert 0 <= code < len(codes) and (code == 0) == (reached and t == n)
        if action == 0:
            assert site == -1 and code < base and part == literal
            origin = codes[code]
        else:
            assert (
                0 <= site < len(ids) and ids[site] == code > 0 and raw[site] is not None
            )
            origin = raw[site]
            assert action in (1, 2)
            if action == 2:
                assert arm == "continue" and t > 0 and rate > 0
                # Some compatible position, independent of the earlier witness.
                assert site > 0 and ids[site - 1] == trail[t - 1][0] > 0
                if t < n and site in edges:
                    crossings.append(t)
        if t < n:
            assert codes[code] == reply[t] and origin == evidence[t]
            stats[("literal", "jump", "successor")[action]] += 1
            stats["unseen"] += int(code >= base)
            stats["different"] += int(reply[t] != evidence[t])
    assert crossings == list(data["crossings"])
    stats["crossed"] += len(crossings)
    stats["rows_crossed"] += int(bool(crossings))
    stats["marks"] += n
    stats[data["stop"]] += 1
    stats["empty"] += int(n == 0)
    return stats


def main(pin):
    start = s.start(
        "seal",
        *emit.bindings(),
        s.path("read"),
        s.R / "seal.py",
        "research/stream_camera/seal.py",
    )
    release = s.read("read", pin)
    tables, pages = emit.inventory(release["restore"], release["screens"])
    assert tuple(release["methods"]) == emit.CONDITIONS
    letters = Carrier.receive(
        lexicon(), s.file(tables[0], materials.ALPHABET).read_bytes()
    ).ink.cells
    wordbank = original.bank()
    reports = {
        trial: {arm: Counter() for arm in emit.modes(trial)} for trial in emit.TRIALS
    }
    ledger = s.records(release, emit.ROWS)
    with ZipFile(s.file(release, emit.ART)) as z:
        index = original.Packets(z)
        checked = 0
        for rec, req in zip(ledger, emit.feed(*pages), strict=True):
            row, trial, cursor, source, query = req
            assert cursor == row["donor" if trial == "displaced" else "ordinal"]
            assert (row["id"], row["ordinal"], row["group"], trial, cursor) == tuple(
                rec[k] for k in ("id", "ordinal", "group", "trial", "source")
            )
            assert rec["whole"] >= 0 and set(rec["writers"]) == set(emit.modes(trial))
            base = rec["root"]
            index.one(base, source, query, trial, 1, wordbank)
            stats = reports[trial]
            if base["stop"] == "unavailable":
                for arm, data in rec["writers"].items():
                    assert (
                        data["stop"] == "unavailable"
                        and data["message"] == base["message"]
                    )
                    stats[arm]["unavailable"] += 1
            else:

                def get(k):
                    return index(base[k])

                def tape(name):
                    packet = Carrier.receive(lexicon(), index(base[name]["sha"]))
                    return packet.ink.strip_labels()

                q, p = tape("question"), tape("page")
                ends = [len(q) + 1 + w.first for w in windows(len(p), len(q))[1:]]
                assert base["cuts_between_views"] == ends
                if trial == "clean":
                    assert (
                        base["page"]["text"] == source
                        and base["question"]["text"] == query
                    )
                frames = {"cuts": source, "query_cuts": query}
                left = physical(q, trial, get, "query_cuts", frames)
                right = physical(p, trial, get, "cuts", frames)
                raw = (*left.cells, None, *right.cells)
                codes, ids = puzzle(letters, q.cells, p.cells)
                for arm, data in rec["writers"].items():
                    if data["answer"] is None:
                        assert data["original"] is None
                        a = b = ()
                    else:
                        a = index.check(data, "answer", True).cells
                        b = index.check(data, "original", True).cells
                    stats[arm].update(
                        decode(codes, ids, raw, ends, len(letters) + 1, data, arm, a, b)
                    )
            checked += 1
            if checked % 300 == 0:
                print(checked, index.n["answered_pixels"], flush=True)
        assert checked == pages[0]["inputs"] * len(emit.TRIALS)
        assert len(z.namelist()) == len(index.keys) == release["payloads"]
        assert set(z.namelist()) == index.keys
    for entries in reports.values():
        for stats in entries.values():
            assert (
                stats["marks"] == stats["literal"] + stats["jump"] + stats["successor"]
            )
            assert (
                sum(stats[k] for k in ("cap", "eos", "unavailable"))
                == pages[0]["inputs"]
            )
    s.finish(
        "seal",
        start,
        verified=True,
        read=pin,
        checked=checked,
        packets=index.n,
        reports=reports,
        source=tables[0]["source"],
        reconstructed=len(index.keys),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
