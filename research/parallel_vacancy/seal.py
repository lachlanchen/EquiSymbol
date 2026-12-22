"""Reread every proposed visual location and the bytes written by the model."""

from collections import Counter
from time import perf_counter
from io import BytesIO
import math
from zipfile import ZipFile
import sys
from PIL import Image

from radial.stream_folio import Folio, Glyph
from research.visual_evidence import grade as prior
from research.quote_or_silence import seal as small
from research.stream_exam_kit import load_rows
from . import emit as e
from .emit import a, s, f, c, u, historical

PUBLIC = s.OUT / "seal.json"


def verify(pin):
    doc = c.admit(e.PUBLIC, pin)
    b = doc["bindings"]
    assert b == e.binding(b["fit"])
    assert set(doc["records"]) == set(e.PARTS)
    for part, res in doc["records"].items():
        ledger, archive = e.paths(e.FOLDER, part)
        c.PIN(ledger, res["answers"])
        c.PIN(archive, res["archive"])
    return doc


def rows(records, part):
    return load_rows(e.paths(e.FOLDER, part)[0], records[part]["answers"])


def valid(row, photo, decode, group, limits, part):
    if err := row["failure"]:
        assert (err == "width" or err.startswith("camera/")) and small.removed(row)
        assert all(k not in row for k in ("choices", "group", "confidence", "holes"))
        return
    begin, end = row["left"], row["right"]
    boxes = row["boxes"]
    assert 0 <= begin < end <= row["detected"] and len(boxes) == end - begin <= 96
    assert all(
        0 <= x < i <= photo.width and 0 <= y < j <= photo.height for x, y, i, j in boxes
    )
    real = Folio(tuple(Glyph.from_image(photo.crop(box)) for box in boxes))
    assert real == decode(row["original"])
    marked = decode(row["working"])
    info = prior.decoder(marked.cells)
    assert (
        len(real) == len(marked)
        and info.text == row["spelling"]
        and list(info.holes) == row["holes"]
    )
    scores = row["scores"]
    assert group == row["group"] and row["choices"] == u.decisions(
        group, scores, limits
    )
    if part == "all":
        assert set(row["choices"]) == set(u.METHODS)
    else:
        assert not any(k in row["choices"] for k in ("natural", "parallel"))
        assert "matched" in row["choices"]
    assert math.isclose(
        scores["concentration"], math.log(row["confidence"]), abs_tol=2e-6
    )
    assert math.isclose(
        scores["transport"], scores["any"] + scores["concentration"], abs_tol=1.0e-5
    )
    assert (
        scores["any"] + 1e-4 >= scores["peak"]
        and scores["copies"] + 1e-4 >= scores["transport"]
    )
    assert (
        scores["owner"] <= scores["peak"] + 1e-4 and scores["concentration"] <= 1.0e-4
    )


def check(doc):
    bind = doc["bindings"]
    profile = f.v.Filter.load(f.FIT, a.PROFILE)
    limits = c.admit(s.OUT / "fit.json", bind["fit"])["limits"] | {
        "transport": c.admit(a.PUBLIC, bind["previous"])["limits"]["transport"]
    }
    old = historical.release(bind["historical"])["release"]["records"]
    face = f.Pictures()
    source = f.source()
    overlap = {}
    consistent = 0
    for part in e.PARTS:
        previous = iter(historical.rows(old, part))
        records = doc["records"]
        res = records[part]
        addresses = set()
        seen = set()
        counts = Counter()
        total = 0.0
        last = None
        with ZipFile(e.paths(e.FOLDER, part)[1]) as z:

            def decode(digest):
                payload = z.read(digest)
                assert e.base.pictures.rawsha(payload) == digest
                seen.add(digest)
                return prior.picture(payload)

            for (info, raw, q), r in zip(
                e.incoming(part, bind, source), rows(records, part), strict=True
            ):
                assert all(v == r[k] for k, v in info.items())
                key = (r["kind"], r["id"], r["view"])
                assert (
                    key not in addresses
                    and math.isfinite(r["elapsed"])
                    and r["elapsed"] > 0
                )
                addresses.add(key)
                counts["total"] += 1
                counts[r["language"]] += 1
                if r["failure"]:
                    counts["failures"] += 1
                total += r["elapsed"]
                if last != r["image"]:
                    with Image.open(BytesIO(raw)) as im:
                        page = im.convert("RGBA")
                    last = r["image"]
                group = f.v.group(profile.density, face.ids(q))
                valid(r, page, decode, group, limits, part)
                before = next(previous)
                for name, value in before.items():
                    if (
                        name not in ("choices", "scores", "elapsed")
                        and value != r[name]
                    ):
                        raise ValueError(
                            "Changed source, stop, ink or location "
                            + str((part, counts["total"], name))
                        )
                if not r["failure"]:
                    for name, value in before["scores"].items():
                        assert abs(r["scores"][name] - value) < 1.0e-5
                    for k in ("every", "transport", "zero_owner"):
                        assert r["choices"][k] == before["choices"][k]
                if r["failure"] == "width":
                    assert r["detected"] + len(q) > 960
                if part == "timed" or key in overlap:
                    record = {k: v for k, v in r.items() if k != "elapsed"}
                    for column in ("choices", "scores"):
                        if column in record:
                            record[column] = {
                                k: v
                                for k, v in record[column].items()
                                if not k.endswith(("natural", "parallel"))
                            }
                    if part == "timed":
                        overlap[key] = record
                    else:
                        consistent += int(overlap.pop(key) == record)
        assert next(previous, None) is None
        assert len(seen) == res["members"] == len(z.namelist()) and seen == set(
            z.namelist()
        )
        assert (
            len(addresses) == e.PARTS[part]
            and res["elapsed"] == total
            and counts == res["counts"]
        )
    assert not overlap
    return dict(calls=e.PARTS, timing_repeated=consistent, complete=True)


def scripts():
    return small.scripts() | c.ENGINE(s.HERE / "seal.py")


def release(pin):
    obj = c.admit(PUBLIC, pin)
    assert obj["code"] == scripts() and obj["checked"]["complete"]
    assert verify(obj["emissions"]) == obj["release"]
    return obj


def main(pin):
    t = perf_counter()
    cg = c.bounds(8, False)
    if PUBLIC.exists():
        raise FileExistsError(PUBLIC)
    code = scripts()
    outputs = verify(pin)
    checked = check(outputs)
    assert outputs == verify(pin) and scripts() == code
    c.write(
        PUBLIC,
        dict(
            emissions=pin,
            release=outputs,
            checked=checked,
            code=code,
            cost=c.receipt(cg, t),
        ),
    )
    print(f.sha(PUBLIC), checked, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
