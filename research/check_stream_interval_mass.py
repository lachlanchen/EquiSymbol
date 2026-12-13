"""Exhaustive, pre-label reference for the interval surface reduction."""

from __future__ import annotations
from base64 import b64decode
from zipfile import ZipFile
from collections import Counter
from hashlib import sha256
from time import perf_counter
import sys
import numpy as np

from radial.stream_selection_base import lexicon
from radial.stream_edges import Edges
from research import pool_stream_intervals as pool
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

SCRIPT = "research/check_stream_interval_mass.py"
REPORT = pool.REPORT.parent / "pooled-replay.json"


def full(cells, values, chosen):
    """Enumerate every legal region by its exact sequence, including overlapping regions."""
    dictionary = {}
    encoded = []
    for cell in cells:
        tag = (cell.width, cell.height, cell.rgba)
        encoded.append(dictionary.setdefault(tag, len(dictionary)))
    seq = np.array(encoded, dtype="<u2").tobytes()
    limit = len(cells)
    table = {}
    count = 0
    for i, weights in enumerate(values.tolist()):
        width = min(96, limit - i)
        assert not any(weights[width:]) and min(weights) >= 0
        for z, p in enumerate(weights[:width]):
            a, b = p.as_integer_ratio()
            u = a * ((1 << 149) // b)
            word = seq[2 * i : 2 * (i + z + 1)]
            index = 96 * i + z
            state = table.get(word)
            if state is None:
                table[word] = [u, u, index]
            else:
                state[0] += u
                if state[1] < u:
                    state[1] = u
                    state[2] = index
            count += 1
    i, d = divmod(chosen, 96)
    prior = seq[2 * i : 2 * (i + d + 1)]
    best = max(v[0] for v in table.values())
    tied = [v for v in table.values() if v[0] == best]
    winner = chosen if table[prior][0] == best else max(tied, key=lambda x: (x[1], -x[2]))[2]
    return dict(
        mass=best,
        index=winner,
        leaders=sorted(a[2] for a in tied),
        groups=len(table),
        locations=count,
        strict=int(table[prior][0] < best),
    )


def verified(freeze, surface, verifier):
    if not verifier or sha(REPORT) != verifier:
        raise ValueError("Use a completed pre-reference verification")
    card = read(REPORT)
    assert card["freeze"] == freeze and card["surface"] == surface and card["script"] == sha(SCRIPT)
    assert (
        card["requests"] == 5766
        and card["counts"]["locations"] == read(pool.REPORT)["counts"]["locations"]
    )
    return pool.verified(freeze, surface)


def main(freeze, surface):
    t = perf_counter()
    cg = cpu()
    assert not REPORT.exists()
    docs, old, offsets, path = pool.load(freeze)
    rows = pool.verified(freeze, surface)
    _, joint = lexicon()
    total = Counter()
    elapsed = 0
    with path.open("rb") as f, ZipFile(pool.ROOT / "answers.zip") as z:
        for i, (d, r, source, (off, n)) in enumerate(zip(docs, rows, old, offsets, strict=True)):
            q, p = pool.trial.cases.case(joint, d)
            page = q if p is None else p
            primary = source["arms"]["joint"]
            assert r["index"] == d["index"] == i and len(page) == n
            assert primary["source"] == page.fingerprint == r["reply"]["source"]
            f.seek(off)
            a = np.frombuffer(f.read(384 * n), dtype="<f4").reshape(n, 96)
            idx = 96 * primary["left"] + primary["cells"] - 1
            assert (
                float(a.flat[idx]) == float(a.max()) == primary["probability"]
                and abs(a.sum(dtype=np.float64) - 1) < 2e-5
            )
            start = perf_counter()
            evidence = full(page.cells, a, idx)
            elapsed += perf_counter() - start
            y = r["summary"]
            assert evidence["leaders"] == y["winners"]
            assert evidence["mass"] == int(y["numerator"]) and evidence["index"] == y["index"]
            assert evidence["locations"] == y["locations"]
            h = r["reply"]
            name = h["surface"]
            which, shift = divmod(evidence["index"], 96)
            signs = b64decode(r["code"], validate=True)
            assert h["left"] == which and h["right"] == which + shift + 1 and h["cells"] == shift + 1
            assert h["probability"] == evidence["mass"] / (1 << 149) and h["stop"] == "edge"
            assert (
                signs == Edges(which, shift + 1).pack() and h["coordinate"] == sha256(signs).hexdigest()
            )
            packet = z.read(name + ".eqg")
            reply = pool.trial.cases.checked(joint, packet)
            assert (
                name == sha256(packet).hexdigest()
                and h["sha256"] == reply.fingerprint
                and h["projection"] == reply.project()
            )
            assert h["anonymous"] == [k for k, g in enumerate(reply.cells) if g.text is None]
            for x, b in zip(reply.cells, page.cells[which : which + shift + 1], strict=True):
                assert (x.width, x.height, x.rgba) == (b.width, b.height, b.rgba)
            assert evidence["strict"] == int(h["sha256"] != primary["sha256"])
            total.update({k: evidence[k] for k in ("groups", "locations", "strict")})
            total["ties"] += len(evidence["leaders"]) > 1
            if (i + 1) % 512 == 0:
                print("exhaustive", i + 1, total["locations"], round(elapsed, 2), flush=True)
    report = read(pool.REPORT)
    assert total["locations"] == report["counts"]["locations"]
    assert (
        total["strict"] == report["counts"]["distinct_from_primary"]
        and total["ties"] == report["counts"]["ties"]
    )
    x = dict(
        freeze=freeze,
        surface=surface,
        script=sha(SCRIPT),
        counts=dict(total),
        requests=len(rows),
        enumeration_seconds=elapsed,
        fast_seconds=report["reduction_seconds"],
        runtime=receipt(cg, t),
    )
    write(REPORT, x)
    print("sealed", sha(REPORT), x)


if __name__ == "__main__":
    main(*sys.argv[1:])
