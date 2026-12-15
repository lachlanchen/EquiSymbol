"""Check actual renderer rankings and report a projection of the same printed answers."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys
import numpy as np

from equisymbol.choices import print_bank
from research import emit_ilm_choices as test, score_ilm_external as score
from research.stream_legend import sha, read, write

ORIGINAL = "48dad81d35faa31e05a383b808d66412a574a632faa22c5ae06cfa6c0cf24202"
CHECK = "b06cb57784f6a7c489398173013bc3963fdd651fcfb6f175829a21f603b63158"
gen = test.gen
OUT = test.PUBLIC / "result.json"
DETAIL = test.LOCAL / "observed.jsonl.gz"


def past():
    check = score.source.PUBLIC / "verification.json"
    assert sha(check) == CHECK and sha(score.RESULT) == read(check)["result"] == ORIGINAL
    res = read(score.RESULT)
    assert res["freeze"] == test.BASE
    return gen.load_rows(score.LEDGER, res["ledger"])


def positions(archive, bank):
    a = np.load(test.LOCAL / "scores.npy", mmap_mode="r", allow_pickle=False)
    raw = np.load(test.LOCAL / "marks.npy", mmap_mode="r", allow_pickle=False)
    assert raw.shape == (archive["drawn"], 256) and raw.dtype == np.uint8
    assert a.shape == (len(raw), 341) and a.dtype == np.float32 and np.isfinite(a).all()
    scalar = np.asarray([ord(k.decode()) for k in bank.names])
    scalar -= np.where(scalar < 0xD800, 0, 2048)
    x = scalar // 6144
    y = 181 + (scalar // 64) % 96
    z = 181 + 96 + scalar % 64
    assert max(z) < 341
    for block in range(0, len(raw), 64):
        table = np.ascontiguousarray(a[block : block + 64].T)
        dense = table[x] + table[y]
        dense += table[z]
        assert np.isfinite(dense).all()
        best = dense.argmax(0)
        height = dense[best, np.arange(len(best))]
        ties = (dense == height[None, :]).sum(0)
        yield from zip(best.tolist(), ties.tolist(), strict=True)


def samples(f, q):
    bank = print_bank()
    assert bank.digest.hex() == f["bank"]
    saved = gen.load_rows(test.LOCAL / test.FILES[0], f["files"][test.FILES[0]])
    order = positions(f, bank)
    vocab = gen.tokens.vocabulary()
    dictionary = gen.tokens.lexicon()
    for input, events, r, previous in zip(q, test.records(), saved, past(), strict=True):
        key = input["id"]
        assert key == events["id"] == r["id"] == previous["id"]
        page = gen.page(input).page
        a = gen.record.read(page, events["reply"])
        candidate = bytes.fromhex(r["pack"])
        indices = bank.unpack(a.cells, candidate)
        assert tuple(r["selected"]) == indices
        first = bank.size(a.cells, indices)
        assert vars_from(first) == r["size"] and len(candidate) == first.total_bytes
        assert bank.pack(a.cells, indices) == candidate
        text = []
        n = 0
        tied = []
        copied = unnamed = 0
        for event in a.decisions.events:
            if event.verb == gen.record.DRAW:
                address, ties = next(order)
                assert indices[n] == address
                text.append(bank.names[address].decode())
                tied.append(ties)
                n += 1
            elif event.verb == gen.record.LIFT:
                for j in range(event.begin, event.end + 1):
                    assert indices[n] is None and a.cells.cells[n] == page.positions[j]
                    name = dictionary.known(page.positions[j])
                    copied += 1
                    unnamed += int(name is None)
                    text.append(name or "\ufffc")
                    n += 1
        assert n == len(indices) and tied == r["ties"] and sum(t > 1 for t in tied) == r["tied"]
        source = "".join(text)
        tokens = vocab.encode(source)
        assert vocab.decode(tokens) == source
        z = previous["outputs"]["address"]
        assert z["ink"] == a.cells.fingerprint
        rendered = dict(z["answer"], text=source.strip())
        metadata = {
            **r["size"],
            "copied": copied,
            "unknown": unnamed,
            "ties": r["tied"],
            "different_from_estimate": int(rendered["text"] != z["answer"]["text"]),
            "token_count": len(tokens),
            "rank_bytes": (first.choice_bits + 7) // 8,
        }
        yield dict(
            id=key,
            events=metadata,
            text_sha256=sha256(source.encode()).hexdigest(),
            candidate=rendered,
            learned=z["grades"],
            inverse=previous["outputs"]["address_exact_inverse"]["grades"],
        )
    assert next(order, None) is None


def vars_from(s):
    return {
        k: getattr(s, k)
        for k in ("cells", "selected", "ambiguous", "choice_bits", "occupancy_bytes", "total_bytes")
    }


KEYS = ("learned", "inverse", "exchanged")


def group(rows):
    rng = np.random.Generator(np.random.PCG64(604230))
    n = len(rows)
    ix = rng.integers(n, size=(10000, n))
    scores = {}
    for name in ("recorded", "learned", "inverse"):
        scores[name] = {
            k: float(np.mean([x[name][k] for x in rows]))
            if k in score.AVERAGES
            else int(sum(x[name][k] for x in rows))
            for k in rows[0][name]
        }
    metadata = Counter()
    for item in rows:
        metadata.update(item["events"])
    comparisons = {}
    for k in KEYS:
        col, measure = ("recorded", "ended_wrong") if k == "exchanged" else (k, "ended_chrf")
        d = np.asarray([x["recorded"]["ended_chrf"] - x[col][measure] for x in rows])
        lo, hi = np.percentile(d[ix].mean(1), [2.5, 97.5])
        comparisons[k] = dict(
            delta=float(d.mean()),
            lo=float(lo),
            hi=float(hi),
            won=int((d > 0).sum()),
            lost=int((d < 0).sum()),
        )
    return dict(n=n, scores=scores, events=dict(metadata), compared=comparisons)


def main(pin):
    start = perf_counter()
    root = score.source.cpu()
    if OUT.exists() or DETAIL.exists():
        raise FileExistsError(OUT)
    f, q = test.verify(pin)
    rows = list(samples(f, q))
    prompts, refs = score.authenticated(test.BASE)
    assert prompts == q
    by, rotate = score.organize(refs)
    lookup = {}
    for r, ref in zip(rows, refs, strict=True):
        assert r["id"] == ref["id"]
        lookup[r["id"]] = r
        r["recorded"] = score.translated(ref, r["candidate"], rotate[r["id"]])
    result = {k: group([lookup[r["id"]] for r in items]) for k, items in by.items()}
    totals = Counter()
    for panel in result.values():
        totals.update(panel["events"])
    assert totals["selected"] == f["drawn"] and totals["selected"] + totals["copied"] == totals["cells"]
    reliable = all(s["compared"][k]["lo"] > 0 for s in result.values() for k in KEYS[:2])
    ok = not totals["unknown"]
    cost = score.source.receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 3600
    write(
        OUT,
        dict(
            freeze=pin,
            ledger=gen.save_rows(DETAIL, rows),
            original=ORIGINAL,
            audit=CHECK,
            groups=result,
            code=sha(Path(__file__)),
            totals=dict(totals),
            cost=cost,
            checked_scores=totals["selected"] * 34840,
            decision=dict(complete_chosen_names=ok, quality=reliable),
        ),
    )
    print(sha(OUT), cost, ok, reliable)


if __name__ == "__main__":
    main(*sys.argv[1:])
