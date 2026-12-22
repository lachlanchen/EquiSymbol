"""Validate every returned crop, action and reply before joining any EST-VQA labels."""

import sys
import unicodedata
from zipfile import ZipFile
import numpy as np
from research.bilingual_evidence import (
    seal as first,
    write,
    frame,
    source,
    edition,
    match,
    study as est,
)
from . import decision, replay, emit, study as s
from .study import c


def folded(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def direct(bank, rec, params):
    base = (
        1.5 * np.log(np.maximum(1e-8, bank["confidence"]))
        + 1.35 * np.array(bank["location"])
    ).tolist()
    votes = bank["rank"]
    t = params["return"]
    f = replay.lines(base, votes["optical"])
    x = replay.lines(base, votes["optical_exchanged"])
    g = replay.lines(base, votes["optical"], True)

    def first_idx(a):
        return max(range(len(a)), key=lambda i: (a[i], -i))

    def win(p, k):
        return first_idx([(replay.D - k) * a + k * b for a, b in p])

    sites = {
        "return": win(f, t),
        "constant": win(g, params["constant"]),
        "map": win(f, replay.D),
        "combined": win(f, 0),
        "exchanged": win(x, t),
    }
    original = rec["text"] or ""
    support = match.alphabet(original)
    assert bank["support"] == support
    y = folded(original)
    extra = []
    points = []
    total = 0
    own = 0
    for i, ((a, b), r) in enumerate(zip(f, bank["greedy"], strict=True)):
        u, v = (replay.D - t) * a, t * b
        total += u + v
        own += u
        z = folded(r["text"])
        changed = bool(
            support["spelling"] and r["end"] and z and (not rec["valid"] or z != y)
        )
        extra.append(changed)
        # Explicitly enumerate all legal (location, wording) values.
        points.append(((2 * u + v if changed else 2 * u + 2 * v), -i, 0))
        if changed:
            points.append((u + 2 * v, -i, -1))
    _, neg, take = max(points)
    out = {k: (v, False) for k, v in sites.items()}
    out["compose"] = (-neg, bool(take))
    for k in ("return", "map", "combined"):
        out["always_" + k] = (sites[k], extra[sites[k]])
    return out, own / total


def audit(row, reply, bank, pred, params, photo):
    frame.aligned(row, pred)
    assert pred["writer"] == reply["packet"] == bank["input"]
    assert pred["language"] == row["language"] and pred["donor"] == row["donor"]
    assert pred["donor_packet"] == bank["foreign"]
    fields = write.field(reply)
    spatial = match.search.log_map(bank["boxes"], bank["view"], *fields)
    assert np.allclose(spatial, bank["location"], rtol=0.0, atol=2e-13)
    rec = reply["record"]
    expected, rho = direct(bank, rec, params)
    assert set(pred["arms"]) == set(expected) == set(decision.ARMS)
    assert pred["trust"] == rho
    seen = {}
    for key, res in pred["arms"].items():
        j, moved = expected[key]
        assert (res["choice"], res["revision"]) == (j, moved)
        read = bank["greedy"][j]
        assert res["text"] == (read["text"] if moved else (rec["text"] or ""))
        assert res["stop"] == ("end" if moved else rec["stop"])
        assert res["complete"] == (moved or rec["valid"])
        # Independent exact half-open scaling.
        w, h = bank["view"]
        a, b, x, y = bank["boxes"][j]
        uw, vh = row["size"]
        assert res["box"] == [
            a * uw // w,
            b * vh // h,
            -((-x * uw) // w),
            -((-y * vh) // h),
        ]
        if key in ("map", "combined"):
            assert all(
                res[k] == bank["arms"][key][k] for k in ("box", "glyph", "choice")
            )
        first.verify_crop(photo, res, seen)
    return len(seen)


def main(pin):
    t = s.begin("seal")
    meta, b = s.read("emit", pin)
    assert meta["no_test_reference"]
    rows, series, dense, h, params = emit.frozen(
        meta["replay"], meta["fixed"], meta["field"]
    )
    assert h.items() <= b.items() and params == meta["settings"]
    issued = c.consume(s.W / emit.RAW, meta["issued"])
    pixels = sites = count = 0
    with ZipFile(edition.original("test.zip")) as archive:
        for (row, response, bank), output in zip(
            emit.inputs(rows, series, dense), issued, strict=True
        ):
            page = source.photo(archive, row)
            pixels += audit(row, response, bank, output, params, np.asarray(page))
            sites += len(bank["boxes"])
            count += 1
    assert sites == meta["counts"]["sites"] and count == est.N
    bound = b | s.bind(
        s.R / "seal.py", s.R / "replay.py", est.R / "match.py", est.R / "seal.py"
    )
    s.publish(
        "seal",
        t,
        bound,
        emission=pin,
        fixed=meta["fixed"],
        field=meta["field"],
        issued=meta["issued"],
        cases=count,
        crops=count * len(decision.ARMS),
        sites=sites,
        distinct_boxes_within_question=pixels,
        no_test_reference=True,
        verified=True,
    )


def close(pin):
    meta, b = s.read("seal", pin)
    if not meta["verified"] or meta["cases"] != est.N or not meta["no_test_reference"]:
        raise ValueError("Need a complete release")
    y = list(c.consume(s.W / emit.RAW, meta["issued"]))
    assert len(y) == est.N
    return meta, b, y


if __name__ == "__main__":
    main(*sys.argv[1:])
