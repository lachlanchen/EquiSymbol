"""Bind all 512 paired requests and recheck their original crops."""

from __future__ import annotations
from collections import Counter
from io import BytesIO
from math import isfinite
import sys
from time import perf_counter
from zipfile import ZipFile
from PIL import Image

from research.stream_exam_kit import load_rows
from research.quote_or_silence import seal as old
from . import emit as e
from research.quote_or_silence import emit as base
from .fit import c, train
from .emit import f, qv

PUBLIC = f.OUT / "seal.json"


def runs(fit, profile, qualify, reader, general):
    bound = e.bind(fit, profile, qualify)
    records = {}
    for key, pin in zip(e.NAMES, (reader, general), strict=True):
        rec = c.admit(e.receipt(key), pin)
        assert rec["name"] == key and rec["bindings"] == bound
        c.PIN(e.ledger(key), rec["answers"])
        c.PIN(e.archive(key), rec["archive"])
        records[key] = rec
    assert records["reader"]["meta"]["extra_control"] == 0
    assert records["general"]["meta"]["components"]["backbone"] == base.app.COUNT
    return bound, records


def stream(recs, arm):
    return load_rows(e.ledger(arm), recs[arm]["answers"])


def old_reader():
    return old.verify(f.FREEZE)


def panel(bound):
    rows = list(load_rows(f.PANEL, bound["sample"]))
    assert len({x["page"] for x in rows}) == 256
    return rows


def proposals(release, rows):
    addresses = {r["id"] for r in rows}
    out = {}
    for row in old.rows("compact", release["packages"]):
        if row["view"] == "clean" and row["id"] in addresses:
            assert row["id"] not in out
            out[row["id"]] = row
    assert addresses == set(out)
    return out


def agree(prior, row, group, cuts):
    same, _, drift = old.agree(prior, row)
    if prior["failure"] or row["failure"]:
        return same, same, drift
    saved = qv.compare(group, prior["scores"], cuts)
    return same, saved == row["choices"], drift


def check(records, bound, meta, old_release):
    rows = panel(bound)
    previous = proposals(old_release, rows)
    model = train.release(f.SCALE)
    rule = f.v.Filter.load(f.FIT, bound["fit"])
    face = f.Pictures()
    seen = {k: set() for k in e.NAMES}
    measured = {k: 0.0 for k in e.NAMES}
    successes = Counter()
    diff = 0.0
    calls = e.source(rows, bound["old"], meta)
    with ZipFile(e.archive("reader")) as rzip, ZipFile(e.archive("general")) as g:

        def decode(key):
            data = rzip.read(key)
            assert base.pictures.rawsha(data) == key
            seen["reader"].add(key)
            return old.prior.picture(data)

        for sample, (identity, raw, prompt), r, y in zip(
            rows,
            calls,
            stream(records, "reader"),
            stream(records, "general"),
            strict=True,
        ):
            saved = previous[identity["id"]]
            assert all(v == r[k] == y[k] == saved[k] for k, v in identity.items())
            for arm, row in zip(e.NAMES, (r, y), strict=True):
                assert isfinite(row["elapsed"]) and row["elapsed"] > 0.0
                measured[arm] += row["elapsed"]
            # Verify the large model's original bitmap packet and termination.
            assert y["limit"] == base.LIMIT
            if y["failure"]:
                assert old.removed(y) and y["failure"].startswith("prompt/")
            else:
                base.responses.replay(g, y, seen["general"])
            with Image.open(BytesIO(raw)) as image:
                photo = image.convert("RGBA")
            group = f.v.group(rule.density, face.ids(prompt))
            copy = dict(r)
            if r["failure"] is None:
                assert group == r["group"]
                assert qv.compare(group, r["scores"], rule.cuts) == r["choices"]
                copy["decisions"] = base.policy(
                    r["scores"], {k: model["rules"][k] for k in r["scores"]}
                )
            else:
                assert "group" not in r and "choices" not in r
                if r["failure"] == "width":
                    assert r["detected"] + len(prompt) > 960
            old.validate(
                copy,
                photo,
                model["rules"],
                decode,
                ("separated", "separated_presence", "confidence"),
            )
            ink, actions, drift = agree(saved, r, group, rule.cuts)
            diff = max(diff, drift)
            successes["total"] += 1
            successes["same"] += int(ink)
            successes["decisions"] += int(actions)
            successes["within"] += int(drift <= 1e-5)
            if r["failure"]:
                successes["failures"] += 1
            successes[str(sample["panel"]) + "/" + sample["language"]] += 1
        for arm, z in zip(e.NAMES, (rzip, g), strict=True):
            expected = {h + ".eqg" if arm == "general" else h for h in seen[arm]}
            assert expected == set(z.namelist())
            assert len(expected) == records[arm]["members"] == len(z.namelist())
            assert measured[arm] == records[arm]["elapsed"]
    assert successes["total"] == 512
    return dict(
        counts=dict(successes),
        drift=diff,
        transfers=all(successes[k] == 512 for k in ("same", "decisions", "within")),
    )


def scripts():
    return old.scripts() | c.ENGINE(f.HERE / "seal.py")


def release(pin):
    r = c.admit(PUBLIC, pin)
    bound, rec = runs(*r["pins"])
    assert (bound, rec, scripts()) == (r["bindings"], r["records"], r["code"])
    return r


def main(*pins):
    t = perf_counter()
    root = c.bounds(8, False)
    if PUBLIC.exists():
        raise FileExistsError(PUBLIC)
    files = scripts()
    bound, rec = runs(*pins)
    summary = check(rec, bound, f.source(), old_reader())
    assert files == scripts() and runs(*pins) == (bound, rec)
    c.write(
        PUBLIC,
        dict(
            pins=list(pins),
            bindings=bound,
            records=rec,
            code=files,
            replay=summary,
            cost=c.receipt(root, t),
        ),
    )
    print(summary, f.sha(PUBLIC))


if __name__ == "__main__":
    main(*sys.argv[1:])
