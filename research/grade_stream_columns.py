"""Book-level test grades and an independent check of the physical carrier."""

from __future__ import annotations

import sys
import time
import hashlib
from struct import Struct
import zlib
from collections import Counter

import numpy as np
from PIL import Image
from io import BytesIO

from .calibrate_stream_columns import (
    ROSTER,
    PUBLIC,
    LOCAL,
    verify_selection,
    checked,
    load_camera,
    inputs,
    sha,
    write,
    cpu,
    receipt,
    key,
    save_rows,
    display,
    book_values,
)
from .emit_stream_columns import carrier, sealed
from .stream_ancient_material import roster
from .check_stream_ancient_camera import metric
from radial.stream_actions import Alphabet
from radial.stream_tape import Joint
from radial.stream_exchange import dumps
from radial.stream_folio import Folio, Glyph

RESULT = PUBLIC / "result.json"


def only_transcripts(pin):
    frozen, rows = sealed(pin)
    m = roster(ROSTER)
    for r, x, fields in zip(
        rows, m["cases"]["test"], checked(LOCAL / "test.json", m["private"]["test"]), strict=True
    ):
        assert len(fields) == 4 and key(fields[2]) == x["text"]
        yield r, fields[2]


def difference(reference, trial, picks):
    delta = np.subtract(book_values(reference), book_values(trial))
    interval = np.quantile(delta[picks].mean(axis=1), [0.025, 0.975])
    return dict(
        mean=float(delta.mean()),
        ci=interval.tolist(),
        wins=int((delta > 0).sum()),
        ties=int((delta == 0).sum()),
        losses=int((delta < 0).sum()),
    )


def equivalent(framed, joint):
    """Read a local-only wire independently via its Walsh basis columns.

    This function accepts bytes reconstructed here from the known case only.
    It is not an untrusted file loader or a bounded-error-correcting decoder.
    """
    h = Struct("<8s32s32s32sII")
    m = Struct("<HHI")
    tag, vocab, bank, surface, n, distinct = h.unpack(framed[: h.size])
    assert tag == b"eqglyph\x01" and vocab.hex() == joint.vocab
    width = joint.code.side
    words = np.unpackbits(np.frombuffer(framed, "u1", count=n, offset=h.size)).reshape(-1, 2, width)
    basis = 2 ** np.arange(width.bit_length() - 1)
    pairs = words[..., basis] @ basis
    cols = np.arange(width)
    parity = np.array([n.bit_count() % 2 for n in range(width)], dtype="u1")
    assert (words == parity[pairs[..., None] & cols]).all()
    addresses = pairs[:, 0] * width + pairs[:, 1]
    j = h.size + n
    table = []
    for k in range(distinct):
        w, t, size = m.unpack(framed[j : j + m.size])
        j += m.size
        rgba = zlib.decompress(framed[j : j + size])
        assert len(rgba) == w * t * 4
        j += size
        table.append(rgba)
    assert j == len(framed)
    assert all(joint.start <= i < joint.start + len(table) for i in addresses)
    return [table[a - joint.start] for a in addresses]


def confirm(joints, raw, r):
    if r["deferred"]:
        return 0
    with Image.open(BytesIO(raw)) as im:
        rgba = np.array(im.convert("RGBA"))
    parts = []
    for a in r["attributes"]:
        x, y, w, h = a["box"]
        body = rgba[y:h, x:w].tobytes()
        assert hashlib.sha256(body).hexdigest() == a["rgba"]
        parts.append(Glyph(w - x, h - y, body))
    fs = Folio(tuple(parts))
    assert fs.fingerprint == r["images"]
    assert r["columns"]["text"] == "".join(a["guess"] or "\ufffc" for a in r["attributes"])
    for label, j in joints.items():
        actual = carrier(j, fs)
        assert all(r["transport"][label][k] == v for k, v in actual.items() if k != "seconds")
        assert equivalent(dumps(j.encode(fs)), j) == [f.rgba for f in parts]
    return len(parts)


def compare(rows, labels):
    if len(rows) != len(labels) or len(rows) % 2:
        raise ValueError("Unpaired books")
    n = len(rows)
    for k in range(n):
        assert rows[k]["ordinal"] == k and rows[k]["group"] == rows[k ^ 1]["group"]
    assert len(set(r["group"] for r in rows)) == n // 2
    out = {}
    for arm, source, partner in [
        ("old", "old", 0),
        ("columns", "columns", 0),
        ("old_other", "old", 1),
        ("columns_other", "columns", 1),
    ]:
        out[arm] = [metric(y, rows[k ^ partner][source]["text"]) for k, y in enumerate(labels)]
    indices = np.random.Generator(np.random.PCG64(20270101)).integers(0, n // 2, (10000, n // 2))
    tests = {
        a: difference(out[a], out["columns"], indices) for a in ["old", "old_other", "columns_other"]
    }
    report = {}
    grades = []
    for i, r in enumerate(rows):
        record = {a: x[i] for a, x in out.items()}
        diff = record["old"]["standard"]["edits"] - record["columns"]["standard"]["edits"]
        grades.append(dict(image=r["image"], group=r["group"], ordinal=i, observed=record, gain=diff))
        if diff:
            tag = "first_gain" if diff > 0 else "first_loss"
            report.setdefault(tag, dict(image=r["image"], ordinal=i, saved_edits=diff))
    return grades, dict(
        conditions={k: display(v) for k, v in out.items()},
        tests=tests,
        boot=dict(seed=20270101, unit="book", draws=10000),
        first=report,
        pages=dict(
            gain=sum(r["gain"] > 0 for r in grades),
            tie=sum(r["gain"] == 0 for r in grades),
            loss=sum(r["gain"] < 0 for r in grades),
        ),
    )


def run(pin):
    start = time.perf_counter()
    cg = cpu()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    release, rows = sealed(pin)
    model = load_camera()
    total = 0
    try:
        joints = {"compact": model.joint, "partner": Joint(Alphabet.qwen(model.joint.alphabet.spelling))}
        for r, (x, raw) in zip(rows, inputs(ROSTER, "test"), strict=True):
            assert x["image"] == r["image"]
            total += confirm(joints, raw, r)
    finally:
        model.close()
    report = {}
    for name in ["compact", "partner"]:
        tally = Counter()
        for r in rows:
            tally.update(
                {k: v for k, v in r["transport"][name].items() if k not in {"sha", "vocabulary", "side"}}
            )
        report[name] = dict(tally)
    pixels = sum(r["columns"]["image_cells"] for r in rows)
    ok = all(v["correct"] == pixels for v in report.values())
    pressure = {
        name: dict(
            blank=sum(not r[name]["text"] for r in rows),
            errors=sum(r[name]["error"] is not None for r in rows),
            cells=sum(r[name]["image_cells"] for r in rows),
            elapsed=sum(r[name]["elapsed"] for r in rows),
            median=float(np.median([r[name]["elapsed"] for r in rows])),
        )
        for name in ["columns", "old"]
    }
    gold = [s for _, s in only_transcripts(pin)]
    grades, metrics = compare(rows, gold)
    selection = verify_selection(release["selection"])
    decision = (
        len(rows) >= 64
        and ok
        and total > 0
        and selection["selected"] != "camera"
        and all(v["ci"][0] > 0 for v in metrics["tests"].values())
    )
    assert sealed(pin)[0] == release
    answer = dict(
        **metrics,
        roster=ROSTER,
        freeze=pin,
        code=sha(__file__),
        grades=save_rows(LOCAL / "scores.jsonl.gz", grades),
        books=len(rows) // 2,
        selected=selection["selected"],
        best=selection["best"],
        adopt=decision,
        timing=pressure,
        preservation=dict(
            ledgers=report,
            original_cut_replays=total,
            total=pixels,
            original_bytes=sum(x["bytes"] for x in roster(ROSTER)["cases"]["test"]),
            frame_bytes=sum(r["frame_bytes"] for r in rows),
            raw_bytes=sum(r["rgba_bytes"] for r in rows),
            deferred=sum(r["deferred"] for r in rows),
            passed=ok,
        ),
        resources=receipt(cg, start),
    )
    write(RESULT, answer)
    for label, v in metrics["conditions"].items():
        print(label, v["mean_book_cer"], v["scores"]["standard"])
    print(sha(RESULT), decision, total, metrics["tests"], answer["resources"])


if __name__ == "__main__":
    run(sys.argv[1])
