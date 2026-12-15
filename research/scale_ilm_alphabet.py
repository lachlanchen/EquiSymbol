"""Hold a printed gallery and every query fixed while changing vector precision."""

from __future__ import annotations
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import numpy as np
import torch

from radial.ilm import scaled_alphabet as compact
from radial.ilm.alphabet import Alphabet, Gate, _best, _encode, _masks
from research import probe_ilm_alphabet as old, verify_ilm_alphabet as original
from research.stream_legend import read, sha, write

PUBLIC = old.OUT / "scale"
PLAN = PUBLIC / "protocol.md"
RESULT = PUBLIC / "result.json"
ROWS = old.PRIVATE / "precision.json"
KEY = "0e0705709028e6d604979d46c91291f2b847bc166e236d44178e8ed80369d835"
MODES = ("full", "scaled", "float16")


def restore(pin, check):
    if not __debug__ or sha(PLAN) != KEY or sha(old.RESULT) != pin or sha(original.RESULT) != check:
        raise ValueError("Need signed print ledger, check and protocol")
    assert read(original.RESULT)["result"] == pin
    former = read(old.RESULT)
    assert sha(old.ROWS) == former["private"]
    b = former["bindings"]
    model, ids, mapping, d, _ = old.restore(*(b[k] for k in ("grade", "recount", "served", "plan")))
    assert b == d and b["qualified"]
    return model, ids, mapping, former, read(old.ROWS)


def summarize(now, prior):
    n = len(now)
    a = np.array([v["position"] for v in now])
    b = np.array([v["full"]["position"] for v in prior])
    y = np.array([v["gold"] for v in prior])
    left = np.array([v["other"] for v in now])
    right = np.array([v["full"]["other"] for v in prior])
    d = np.abs(np.array([v["score"] for v in now]) - np.array([v["full"]["score"] for v in prior]))
    change = int((a != b).sum())
    diff = int((a == y).sum() - (b == y).sum())
    return dict(
        n=n,
        correct=int((a == y).sum()),
        previous=int((b == y).sum()),
        gains=int(((a == y) & (b != y)).sum()),
        losses=int(((a != y) & (b == y)).sum()),
        changed=change,
        next_changed=int((left != right).sum()),
        winner_kept_next_changed=int(((a == b) & (left != right)).sum()),
        max_drift=float(d.max()),
        mean_drift=float(d.mean()),
        qualified=100 * change <= n and 100 * diff >= -n,
    )


@torch.inference_mode()
def examine(model, q, indices, before, prior):
    times = {}
    ledger = {}
    masks = _masks(q)
    assert all(masks) and q.fingerprint == before["delivery"]["full"]["source"]
    start = perf_counter()
    embeddings = _encode(model, masks, 256, False)
    encoded = perf_counter() - start
    table = {}
    for name, index in indices.items():
        start = perf_counter()
        run = index.align(q)
        wall = perf_counter() - start
        assert run.query == q and len(run.hits) == len(prior) and all(run.hits)
        ledger[name] = [asdict(h) for h in run.hits]
        rows = ledger[name]
        if name == "full":
            assert rows == [r["full"] for r in prior]
        visual = old.recover(run, Gate(-2, 0))
        if name == "full":
            assert visual == before["delivery"]["full"]
        start = perf_counter()
        table[name] = (embeddings, None) if name == "full" else compact.encode_vectors(embeddings, name)
        times[name] = dict(
            query_pack=perf_counter() - start,
            physical_align=wall,
            seconds=[],
            outcomes=summarize(rows, prior),
            delivery=visual,
        )
    # Rotate full, scaled and half tables. Each run returns the full Hit records.
    for j in range(3):
        for name in MODES[j:] + MODES[:j]:
            idx = indices[name]
            a, s = table[name]
            hits = []
            t = perf_counter()
            for i in range(0, len(a), 256):
                stop = slice(i, i + 256)
                if name == "full":
                    z = _best(a[stop], idx._codes, idx._visible, idx.slots, False, 4096)
                else:
                    z = compact.search(
                        (a[stop], None if s is None else s[stop]),
                        (idx._codes, idx._scales),
                        idx._visible,
                        idx.slots,
                        4096,
                    )
                hits.extend(z)
            times[name]["seconds"].append(perf_counter() - t)
            assert [asdict(h) for h in hits] == ledger[name]
    for rec in times.values():
        rec["median"] = median(rec["seconds"])
    idx = indices["scaled"]
    digest = sha256()
    for batch in table["scaled"][0].split(64):
        m = compact.products(batch, idx._codes, idx._scales)
        digest.update(m.cpu().numpy().astype("<f8", copy=False).tobytes())
    return dict(encoding=encoded, methods=times, scaled_products=digest.hexdigest()), ledger


def main(pin, check):
    root = old.data.cpu()
    t = perf_counter()
    if RESULT.exists() or ROWS.exists():
        raise FileExistsError("existing precision study")
    model, ids, order, former, rows = restore(pin, check)
    labels, images, folds = old.reference()
    ref = old.tape([images[c] for c in labels])
    assert ref.fingerprint == former["indexes"]["full"]["reference"]
    for split in ids:
        assert sorted(ids[split]) == sorted(folds[split])
    indices = {}
    books = {}
    for name in MODES:
        start = perf_counter()
        idx = (
            Alphabet(model, ref)
            if name == "full"
            else compact.ScaledAlphabet(model, ref, precision=name)
        )
        elapsed = perf_counter() - start
        assert idx.slots == tuple(range(20975)) and bool(idx._visible.all())
        indices[name] = idx
        vectors = idx.vector_bytes
        used = vectors + idx._visible.numel()
        if name != "full":
            a, b = compact.encode_vectors(indices["full"]._codes, name)
            assert torch.equal(a, idx._codes) and used == idx.index_bytes
            if b is not None:
                assert torch.equal(b, idx._scales)
        books[name] = dict(
            positions=len(labels),
            vector_bytes=vectors,
            availability=used - vectors,
            index_bytes=used,
            construction=elapsed,
        )
    reports = {}
    archive = {}
    for face in old.data.PANELS:
        keys = ids["calibration" if face == "long" else "transfer"]
        targets = [keys[i] for i in order[face]]
        panel = old.replay.original(face, targets)
        assert targets == [labels[r["gold"]] for r in rows[face]]
        reports[face], archive[face] = examine(model, panel, indices, former["panels"][face], rows[face])
        print(face, reports[face]["methods"]["scaled"]["outcomes"], flush=True)
    write(ROWS, archive)
    decision = {
        k: all(reports[f]["methods"][k]["outcomes"]["qualified"] for f in old.data.TEST)
        for k in ("scaled", "float16")
    }
    cost = old.data.receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(
        RESULT,
        dict(
            program=sha(Path(__file__)),
            core=sha(compact.__file__),
            plan=KEY,
            previous=pin,
            audit=check,
            reference=ref.fingerprint,
            encoder=former["bindings"]["choice"],
            books=books,
            rows=sha(ROWS),
            panels=reports,
            decision=decision,
            cost=cost,
        ),
    )
    print(sha(RESULT), decision, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
