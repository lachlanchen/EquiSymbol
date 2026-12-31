"""Frozen score replay. Do not read or score any reference text."""

from io import BytesIO
from zipfile import ZipFile
import sys
import numpy as np
from PIL import Image
from research.turn_memory import seal
from equisymbol import focus_strip as fs, turn_reader as t
from . import study as s
from .study import c, tm

STAGE = "archive"
ROWS = "archive.jsonl.gz"


def choice(row):
    return row.left, row.right, row.word


def idx(a, n):
    return n + a.word if a.word is not None else a.left


def trace(r, read):
    x = np.frombuffer(read(r["trace"]), "<f8").reshape(2, r["n"])
    assert np.isfinite(x).all() and np.all(x[0] >= 0) and abs(x[0].sum() - 1) < 1.0e-12
    return x[0]


def verify(prior, r, alone, read):
    n = r["n"]
    assert n == len(prior) and r["ordinal"] >= 2
    rows = [
        (np.frombuffer(read(h), "<f4"), np.frombuffer(read(a), "<f4").reshape(-1, 4))
        for h, a in r["views"]
    ]
    plan = t.ws.m.windows(n, r["context"])
    original = t.decision(plan, rows, prior)
    assert choice(original) == (r["start"], r["stop"], r["word"])
    reference = trace(r, read)
    assert np.array_equal(original.location, reference)
    diff = abs(original.probability - r["probability"])
    assert diff < 1.0e-11
    prev = t.decision(plan, rows, alone) if alone is not None else None
    result = dict(
        exact=choice(original),
        original=original.probability,
        drift=diff,
        n=n,
        raw=prior.nbytes,
        single=None if prev is None else choice(prev),
        historical_pair=r["history"],
    )
    for bits in [8, 16]:
        image = fs.ribbon(prior, bits)
        p = fs.resolve(image, n, bits)
        k = (1 << bits) - 1
        with Image.open(BytesIO(image)) as im:
            values = k - np.asarray(im, dtype=np.int64).reshape(-1)
        assert values.sum() == k and np.array_equal(values / k, p)
        err = float(np.abs(np.cumsum(p - prior, dtype=np.float64)).max())
        assert err <= 0.5 / k + 1.0e-12
        a = t.decision(plan, rows, p)
        cert = fs.test_action(rows, p, idx(a, n), bits=bits)
        same = choice(original) == choice(a)
        assert np.array_equal(reference, a.location)
        # Verify enclosure independently on each archived exact multiplier.
        exact = np.exp(original.change)
        new = np.exp(a.change)
        h = np.array([v[0] for v in rows], float)
        g = np.repeat(np.arange(len(rows)), [len(v[1]) for v in rows])
        ker = np.exp(h[:, 1 + t.law.WORDS :])[g]
        cuts = np.clip(np.arange(n)[:, None] + t.law.BREAKS, 0, n)
        lengths = np.diff(np.column_stack([np.zeros(n), cuts, np.full(n, n)]), axis=1)
        normal = (lengths * ker).sum(axis=1) / n
        tv = (abs(np.diff(ker, axis=1)) * ((0 < cuts) & (cuts < n))).sum(axis=1)
        error = np.abs(exact - new) * normal
        assert np.all(error <= 0.5 / k * tv + 1.0e-10 * ker.max(axis=1))
        result["b" + str(bits)] = dict(
            action=choice(a),
            change=not same,
            cdf=err,
            png=len(image),
            pin=c.digest(image),
            gap=cert.gap,
            margin=cert.margin,
            clear=cert.clear,
            probability=a.probability,
            delta=abs(a.probability - original.probability),
        )
    return result


def outcomes(run):
    with ZipFile(tm.file(run, run["stage"] + "/packets.zip")) as z:

        def get(h):
            b = z.read(h)
            assert c.digest(b) == h
            return b

        prior = alone = None
        for r, a in zip(
            seal.rows(run, "clean"), seal.rows(run, "cleared"), strict=True
        ):
            assert all(
                r[k] == a[k] for k in ("index", "turn", "media", "query", "source", "n")
            )
            if r["turn"] == 0:
                prior = alone = None
            if r["turn"]:
                info = (
                    None
                    if r["failure"] or prior is None
                    else verify(prior, r, alone, get)
                )
                yield dict(page=r["index"], turn=r["turn"], detail=info)
            prior = None if r["failure"] else trace(r, get)
            if a["failure"]:
                alone = None
            else:
                assert not a["history"] and a["context"] == a["question"]
                if not r["failure"]:
                    assert a["question"] == r["question"]
                alone = trace(a, get)


def summary(rows):
    eligible = [r["detail"] for r in rows if r["detail"] is not None]
    base = sum(z["raw"] for z in eligible)
    single = [r for r in eligible if r["single"] is not None]
    result = dict(
        later=len(rows),
        usable=len(eligible),
        raw=base,
        single=len(single),
        single_changes=sum(tuple(z["exact"]) != tuple(z["single"]) for z in single),
        original_error=max(z["drift"] for z in eligible),
    )
    for bits in ["b8", "b16"]:
        g = [z[bits] for z in eligible]
        ok = [x for x in g if x["clear"]]
        changed = [z for z in g if z["change"]]
        size = sum(x["png"] for x in g)
        result[bits] = dict(
            checked=len(g),
            clear=len(ok),
            fraction=len(ok) / len(g),
            changed=len(changed),
            unsafe=sum(x["change"] for x in ok),
            png=size,
            factor=base / size,
            peak_cdf=max(x["cdf"] for x in g),
            peak_probability=max(x["delta"] for x in g),
            peak_cert_probability=max((x["delta"] for x in ok), default=None),
            minimum_gap=min((x["gap"] for x in ok), default=None),
        )
    return result


def main(pin):
    assert pin == s.PLAN
    tick, b = s.begin(STAGE, s.R / "archive.py", tm.path("sensitivity"))
    old = tm.read("sensitivity", s.SENSITIVITY)["summary"]
    run = tm.read("read-motion", s.MOTION)
    rows = list(outcomes(run))
    assert (
        len(rows)
        == len(set((r["page"], r["turn"]) for r in rows))
        == old["turns"]
        == 7483
    )
    files = {ROWS: c.rows(s.W / ROWS, rows)}
    result = summary(rows)
    assert summary(list(c.consume(s.W / ROWS, files[ROWS]))) == result
    assert result["usable"] == old["checked"] == 7412
    a = result["b16"]
    ok = a["fraction"] >= 0.95 and not a["unsafe"] and a["factor"] >= 2
    s.finish(
        STAGE,
        tick,
        b,
        files=files,
        results=result,
        eligible=ok,
        source=s.MOTION,
        prior_audit=s.SENSITIVITY,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
