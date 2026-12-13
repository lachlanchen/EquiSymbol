"""Recover every previous full activation from features with no character number."""

from collections import Counter
from time import perf_counter as now
from pathlib import Path
import sys
import json
import torch
import numpy as np
from radial.stream_feature_carrier import FeatureCamera, Plane, _restore_delta
from research import check_stream_carrier_scripts as older
from research.replay_stream_brush_carrier import (
    m,
    digest,
    sha,
    read,
    write,
    save_rows,
    load_rows,
    cpu,
    receipt,
    PUB,
    HOME,
)

OUT = PUB / "compact"
LOCAL = HOME / "compact"
RESULT = OUT / "result.json"
ARCHIVE = LOCAL / "checks.jsonl.gz"
POLICY = "e701cf4f51f8fab75a5943c59aedd4ee607efb4933665dead76fa7b68c5d225c"
PLAN = OUT / "plan.md"
FILES = [
    __file__,
    "radial/stream_feature_carrier.py",
    "tests/test_stream_feature_carrier.py",
    "radial/stream_brush.py",
    "radial/stream_brush_field.py",
    "radial/stream_brush_carrier.py",
    "research/check_stream_carrier_scripts.py",
    "research/replay_stream_brush_carrier.py",
]


def verify(first, second):
    assert (
        __debug__ and POLICY == sha(PLAN) and first == sha(older.SOURCE) and second == sha(older.RESULT)
    )
    assert read(older.RESULT)["projection"] == first and read(older.SOURCE)["eligible"]
    assert read(older.SOURCE)["inputs"]["implementation"] == "deferred"
    assert read(older.SOURCE)["inputs"]["original"] == m.bind()
    return dict(
        policy=POLICY,
        first=first,
        second=second,
        model=m.CARD,
        files={Path(k).name: sha(k) for k in FILES},
    )


def summary(values):
    def stats(v):
        return dict(total=sum(v), minimum=min(v), median=float(np.median(v)), maximum=max(v))

    keys = (
        "wire",
        "dense_wire",
        "raw",
        "expanded",
        "dense_field",
        "last_unit",
        "last_bytes",
        "encode",
        "inverse",
        "serialize",
        "deserialize",
        "recover",
        "rebuild",
    )
    m0 = {k: stats([r[k] for r in values]) for k in keys}
    return dict(
        n=len(values),
        values=m0,
        full_identity=sum(r["full"] for r in values),
        exact_undo=sum(r["edit"] for r in values),
        plate_count=sum(r["last_unit"] != 0 for r in values),
        actions=Counter(r["action"] for r in values),
        compression=m0["dense_wire"]["median"] / m0["wire"]["median"],
    )


def check(eye, p, r, raw, recorded):
    t = now()
    field = p.field
    t1 = now()
    received = Plane.from_field(field)
    t2 = now()
    wire = received.to_bytes()
    t3 = now()
    stored = Plane.from_bytes(wire)
    t4 = now()
    v = eye.expand(stored)
    t5 = now()
    complete = v.field
    t6 = now()
    assert np.array_equal(stored.field, field)
    assert stored.glyph.rgba == raw == v.reading.glyph.rgba and stored.changed is None
    if recorded:
        assert digest(complete) == r["contents"] and digest(v.to_bytes()) == r["packet"]
        assert json.loads(json.dumps(v.reading.summary())) == r["after"]
    else:
        assert digest(complete) == r["tensor"] and digest(v.to_bytes()) == r["wire"]
        assert v.reading.decision == r["detector"] and list(v.reading.guesses) == r["guesses"]
        assert len(stored.delta) == 0
    edit = None
    if v.reading.guesses:
        i = (eye.layer.indices[v.reading.guesses[0]] + 1) % len(eye.layer.letters)
        letter = eye.layer.letters[i]
        f2 = eye.intervene(field, letter)
        v2 = eye.inspect(f2)
        assert v2.changed == i and v2.reading.decision == "edited" and v2.reading.text == letter
        assert v2.reading.glyph.rgba == raw and v2.raster == v.raster
        if recorded:
            assert i == r["edit"]["index"] and digest(v2.field) == r["edit"]["edited"]
        else:
            assert np.array_equal(v2.field, eye.layer.intervene(complete, letter))
        assert np.array_equal(field, eye.intervene(f2))
        edit = digest(f2)
    num = int(np.count_nonzero(_restore_delta(stored.delta))) if stored.delta else 0
    return dict(
        action=v.reading.decision,
        edit=edit is not None,
        full=True,
        corpus=r.get("dataset", r.get("family")),
        raw=len(raw),
        wire=len(wire),
        dense_wire=len(v.to_bytes()),
        expanded=field.nbytes,
        dense_field=complete.nbytes,
        last_unit=num,
        last_bytes=len(stored.delta),
        encode=t1 - t,
        inverse=t2 - t1,
        serialize=t3 - t2,
        deserialize=t4 - t3,
        recover=t5 - t4,
        rebuild=t6 - t5,
        digest=digest(field),
        packet=digest(wire),
        edit_field=edit,
        physical=digest(raw),
    ), wire


def replay_images(eye):
    rows = []
    elapsed = 0.0
    begin = now()

    def check_batch(batch):
        nonlocal elapsed
        t = now()
        g = eye.planes([r[1] for r in batch])
        elapsed += now() - t
        for (row, im, ref), state in zip(batch, g, strict=True):
            assert row["sha"] == ref["file"] and ref["index"] == len(rows)
            got, _ = check(eye, state, ref, im.convert("RGBA").tobytes(), True)
            rows.append(got)

    batch = []
    for (row, im), ref in zip(
        m.image_rows(m.SOURCE),
        load_rows(HOME / "checks.jsonl.gz", read(older.SOURCE)["private"]),
        strict=True,
    ):
        batch.append((row, im, ref))
        if len(batch) == 32:
            check_batch(batch)
            batch = []
            if len(rows) % 320 == 0:
                print("checked", len(rows), round(now() - begin, 1), flush=True)
    if batch:
        check_batch(batch)
    assert len(rows) == 7020
    return rows, elapsed


def camera(eye):
    answers = {}
    rows = []
    timing = []
    ledger = read(older.RESULT)
    all0 = list(load_rows(older.LEDGER, ledger["ledger"]))
    records = {(r["family"], r["i"]): r for r in all0 if "i" in r}
    tasks = {(r["family"], r["exercise"]): r for r in all0 if "exercise" in r}
    assert len(records) == 645 and len(tasks) == 15
    a, pack = older.Model.load(older.DEPLOY, expected=older.MODEL, device="cpu", with_shelf=False)
    try:
        writer = older.AffinityWriter.attach(a, pack, older.MIXED)
        for name, origin in older.sources(a.joint):
            files = {}
            for i, g in enumerate(origin.cells):
                orig = records[name, i]
                assert g.digest == orig["source"]
                t = now()
                (p,) = eye.planes([g.original()])
                timing.append(now() - t)
                result, wire = check(eye, p, orig, g.rgba, False)
                rows.append(result)
                if i < 4 or orig["detector"] != "reading":
                    files[orig["wire"]] = wire
            answers[name] = {}
            for (k, b), old in tasks.items():
                if k != name:
                    continue
                wires = [files[c] for c in old["incoming"]]
                new = older.downstream(a.joint, eye, writer, wires, old["ask"])
                assert all(
                    old[key] == json.loads(json.dumps(value))
                    for key, value in new.items()
                    if key != "incoming"
                )
                answers[name][b] = dict(
                    exact=new["exact"],
                    stop=new["stop"],
                    bytes=sum(map(len, wires)),
                    record=digest(json.dumps(new, sort_keys=True).encode()),
                )
            print(name, len(origin), len(answers[name]), flush=True)
    finally:
        a.close()
    return rows, answers, float(np.median(timing))


@torch.inference_mode()
def main(first, second):
    t = now()
    cg = cpu()
    assert not RESULT.exists() and not ARCHIVE.exists()
    x = verify(first, second)
    eye = FeatureCamera.load(m.MODEL, m.CARD)
    model_bytes = sum(f.numel() * f.element_size() for f in eye.reader.model.state_dict().values())
    c, answers, seconds = camera(eye)
    w, batched = replay_images(eye)
    art = summary(c)
    handwriting = summary(w)
    assert verify(first, second) == x
    eligible = handwriting["compression"] >= 4 and all(
        r["exact"] and r["stop"] == "eos" for d in answers.values() for r in d.values()
    )
    output = dict(
        inputs=x,
        handwriting=handwriting,
        scripts=art,
        downstream=answers,
        weights=model_bytes,
        camera_median=seconds,
        handwriting_encoder=batched,
        private=save_rows(ARCHIVE, w + c),
        eligible=eligible,
        cost=receipt(cg, t),
    )
    write(RESULT, output)
    print("done", sha(RESULT), handwriting["compression"], eligible, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
