"""Verify both photo banks and every answer without consulting any reference."""

import sys
from collections import Counter
import numpy as np
from . import raw, pathways as p, study as z, evidence as e
from .study import c


def cameras(units, record, reservation):
    checks = Counter()
    fingerprints = []
    with e.archive(record, e.BANK) as bank, e.archive(
        reservation, "sample.zip"
    ) as samples:
        assert bank.namelist() == list(map(str, range(len(units))))
        for j, unit in enumerate(units):
            d, digest = e.load(bank, j)
            fingerprints.append(digest)
            payload = samples.read(unit["sha"])
            assert c.digest(payload) == unit["sha"]
            image = raw.decode(payload)
            e.check_shape(unit, d)
            tape = e.restore(d)
            assert np.array_equal(d["readback"].astype(int), d["readback"])
            for index, box in enumerate(d["frames"].tolist()):
                assert image.crop(tuple(box)).tobytes() == tape.payload(index)
            checks.update(photos=1, frames=len(tape), pixels=int(tape.rgb.size // 3))
    return fingerprints, checks


def outputs(units, record, fingerprints):
    ledger = list(z.lines(record, e.RECORD))
    assert len(units) == len(ledger)
    done = Counter()
    seen = Counter()
    with e.archive(record, e.BANK) as bank, e.archive(record, e.SCORES) as scores:
        assert scores.namelist() == list(map(str, range(len(units))))

        def source(j):
            data, sha = e.load(bank, j)
            assert sha == fingerprints[j]
            return e.restore(data)

        page = source(0)
        for j, (u, r) in enumerate(zip(units, ledger, strict=True)):
            assert (
                r["photo"] == u["sha"] and r["question"] == u["ink"] and r["index"] == j
            )
            assert r["bank"] == fingerprints[j] and r["observed"] == len(page)
            other = source((j + 1) % len(units))
            data, sha = e.load(scores, j)
            assert sha == r["scores"] and len(data) == 7
            output = {}
            for name, mode in [(p.WARM, "normal")] + [
                (a, b) for a in p.METHODS for b in p.VIEWS
            ]:
                tape = other if mode == "other_p" else page
                matrix = data[e.key_of(name, mode)]
                assert np.isfinite(matrix).all()
                if name != p.WARM:
                    assert matrix.shape == (len(tape), 15)
                else:
                    assert matrix.shape[1] == 3 and len(matrix) >= len(tape)
                output.update(e.emit(tape, matrix, name, mode))
            assert output == r["emitted"] and len(output) == 13
            for k, x in output.items():
                done.update(answers=1, cells=len(x["sites"]))
                seen[x["stop"]] += 1
            page = other
            if (j + 1) % 32 == 0:
                print(j + 1, "photos", done["answers"], "replies", flush=True)
    assert done["answers"] == record["answers"]
    return done, seen


def main(pin):
    t, bound = p.start("seal", z.R / "seal.py", z.path("write"), *e.files())
    record = z.read("write", pin)
    e.compare(record["models"])
    src = z.read("reservation", record["reservation"])
    units = e.units(src)
    fingerprints, checks = cameras(units, record, src)
    out, stops = outputs(units, record, fingerprints)
    assert (
        checks["photos"] == record["photos"] == len(units)
        and checks["frames"] == record["sensor"]["observed"]
    )
    z.publish(
        "seal",
        t,
        bound,
        write=pin,
        sample=record["reservation"],
        verified=True,
        files=record["files"],
        stops=stops,
        **checks,
        **out,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
