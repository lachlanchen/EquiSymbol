"""Restore every answer from its two physical strips before opening the labels."""

from collections import Counter
import gzip
import json
from math import isfinite
from struct import unpack_from
import sys
from zipfile import ZipFile
from equisymbol.paired_stream import PairedStrip
from radial.ilm.tokens import lexicon
from . import emit, study as s
from .study import c


def alphabet(export):
    spec = s.original("open-reading/site")["spec"]
    with gzip.open(c.check("docs/" + spec["file"], spec["sha"]), "rb") as f:
        n = unpack_from("<I", f.read(24), 8)[0]
        symbols = json.loads(f.read(n))["alphabet"]
    with gzip.open(s.file(export, s.EXPORT), "rb") as f:
        n = unpack_from("<I", f.read(24), 8)[0]
        fresh = json.loads(f.read(n))["forms"]
    assert len(symbols) == 8287 and len(fresh) == 1834
    return tuple(symbols) + tuple(fresh)


def check_ink(row, ink, reached, field, export, letters, codec, total):
    rec = row["result"]
    assert (
        rec["model"] == export["model"]["base"]
        and rec["update"] == export["model"]["sha"]
    )
    assert (
        rec["automatic_tilt"] is export["tilt"] and rec["support_cut"] == export["cut"]
    )
    assert (
        isfinite(rec["support"]) and isfinite(rec["logMass"]) and rec["logMass"] <= 1e-5
    )
    assert rec["accepted"] is (rec["support"] >= export["cut"])
    reached.update([row["layer"], row["second"]])
    a = ink.read(row["layer"] + ".eqr")
    b = ink.read(row["second"] + ".eqr")
    assert (
        c.digest(a) == row["layer"] == rec["eqr_sha256"]
        and c.digest(b) == row["second"]
    )
    pair = PairedStrip.loads(a)
    assert (
        pair.original.fingerprint == rec["original"]["sha256"]
        and pair.reading.fingerprint == rec["proposed"]["sha256"]
    )
    i, j = rec["bounds"]
    assert (
        0 <= i < j <= rec["page"]["count"] and j - i == len(pair) == rec["count"] <= 96
    )
    assert rec["page"]["count"] + rec["question"]["count"] <= 960
    assert rec["page"]["text"][i:j] == rec["text"]
    assert len(rec["cuts"]) == len(pair)
    for r, x, y, ch in zip(
        rec["cuts"], pair.original.cells, pair.reading.cells, rec["text"], strict=True
    ):
        left, t, u, v, k = r[:5]
        assert 0 <= left < u <= field.width and 0 <= t < v <= field.height
        patch = field.crop((left, t, u, v))
        assert (x.width, x.height) == patch.size and x.rgba == patch.tobytes()
        assert 0 <= k < len(letters)
        expect = x if k == 95 else codec.alphabet.spelling.cell(letters[k])
        assert (y.width, y.height, y.rgba) == (expect.width, expect.height, expect.rgba)
        assert (codec.known(y) or "\ufffc") == ch
        total["marks"] += 1
        total["unnamed"] += int(k == 95)
    total["repeated"] += int(a == b and row["seen_text"] == rec["text"])


def main(pin):
    t, b = s.begin(
        "verification",
        s.R / "verify.py",
        s.R / "emit.py",
        "equisymbol/paired_stream.py",
        "radial/stream_folio.py",
        "radial/ilm/tokens.py",
        *s.TILES,
        c.check(s.path("outputs"), pin),
    )
    out = s.read("outputs", pin)
    export = s.read("export", out["export"])
    letters = alphabet(export)
    touched = set()
    codec = lexicon()
    tallies = Counter()
    parts = Counter()
    with ZipFile(s.file(out, emit.PICTURES)) as ink:
        for i, (row, (key, p, q)) in enumerate(
            zip(s.rows(out, emit.LOG), emit.cases(), strict=True)
        ):
            assert row["case"] == key and row["index"] == i and row["seconds"] >= 0
            assert (
                c.digest(p) == key["p"]
                and c.digest(q.encode() if isinstance(q, str) else q) == key["q"]
            )
            parts[key["part"]] += 1
            tallies["n"] += 1
            if "error" in row:
                assert row["error"] and not row.get("layer") and not row.get("result")
                tallies["no_answer"] += 1
            else:
                check_ink(
                    row, ink, touched, emit.open_ink(p), export, letters, codec, tallies
                )
                tallies["reply"] += 1
        assert len(touched) == len(ink.namelist()) == out["packets"]
    assert parts == dict(
        upright=512, traditional=246, tilted=192, support=768, museum=96
    )
    assert all(tallies[k] == v for k, v in out["tallies"].items())
    assert tallies["n"] == out["cases"] == emit.TOTAL
    valid = tallies["reply"] > 0 and tallies["reply"] == tallies["repeated"]
    print(parts, tallies, flush=True)
    s.finish(
        "verification",
        t,
        b,
        outputs=pin,
        export=out["export"],
        tallies=dict(tallies),
        parts=dict(parts),
        all_checks=valid,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
