"""Public reader API vs a GPU record and reversible transport of the same originals."""

import gc
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from itertools import islice
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import cv2
from PIL import Image, ImageDraw
import numpy as np
import torch

from radial import stream_ink_profile as studio
from radial.stream_feature_carrier import Plane
from research import stream_stust as st
from research.stream_heritage import TARGET, original, roster
from research.prepare_stream_calligraphy import image_rows
from research.prepare_stream_writing_test import HCSU, SETS, check_label_free
from research.emit_stream_writing import answers, IMAGES, FREEZE
from research.export_stream_writing_camera import recover, PUB
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt

RESULT = PUB / "camera.json"
SIZE = 16


def material():
    meta, _ = check_label_free(IMAGES)
    want = {k: [r for r in meta if r["corpus"] == k][:SIZE] for k in SETS}
    pictures = {}
    first = None
    for raw, r in zip(islice(st.images(st.source()), SIZE), want["stust"], strict=True):
        im, _, e = st.inspect(raw)
        assert e["raw"] == r["source"]
        pictures[r["i"]] = im
        if first is None:
            first = raw
    at = {k: {r["index"]: r for r in samples} for k, samples in want.items()}
    for a, im in image_rows(HCSU):
        r = at[a["corpus"]].get(a["order"])
        if r:
            assert r["source"] == a["sha"]
            pictures[r["i"]] = im.copy()
        if len(pictures) == SIZE * 3:
            break
    with open(TARGET / "test.bits", "rb") as f:
        for m, r in zip(islice(roster("test"), SIZE), want["history"], strict=True):
            assert m["sha"] == r["source"]
            pictures[r["i"]] = original(f, m).copy()
    assert len(pictures) == 4 * SIZE and first is not None
    for i, im in pictures.items():
        assert sha256(im.convert("RGBA").tobytes()).hexdigest() == meta[i]["rgba"]
    return {i: pictures[i] for i in sorted(pictures)}, meta, first


def supplements():
    mark = Image.new("RGBA", (37, 33), (203, 251, 248, 87))
    ImageDraw.Draw(mark).line(
        [(1, 17), (17, 2), (27, 17), (19, 30), (33, 12), (3, 23)], fill=(22, 22, 23, 255), width=2
    )
    return (mark, Image.new("L", (23, 41), 255))


def exact(bridge, im):
    plane = bridge.camera.planes([im])[0]
    state = Plane.from_field(plane.field)
    assert state == plane and state.glyph.rgba == im.convert("RGBA").tobytes()
    wire = state.to_bytes()
    assert Plane.from_bytes(wire).to_bytes() == wire
    snap, expanded = bridge.inspect(wire)
    eye = expanded.reading
    assert snap == state and eye.glyph.rgba == state.glyph.rgba
    wrong = replace(state, model=bytes((v ^ 255 for v in state.model)), changed=None).to_bytes()
    msg, pic = studio.read(wrong, True, None)
    assert msg["reading"] is None and msg["source"] == "image_only"
    with Image.open(BytesIO(pic["image.png"])) as restored:
        assert restored.size == im.size and restored.tobytes() == state.glyph.rgba
    if not state.blank:
        char = next(c for c in bridge.camera.reader.letters if c not in eye.guesses)
        proposal, answer = bridge.inspect(wire, change=True, value=char)
        assert answer.reading.text == char and answer.reading.decision == "edited"
        assert proposal.features == state.features and proposal.glyph.rgba == state.glyph.rgba
        undone, _ = bridge.inspect(proposal.to_bytes(), change=True, value=None)
        assert undone.to_bytes() == wire
        assert studio.read(proposal.to_bytes(), True, bridge)[1]["layer.eqv"] == wire
    return state, eye, len(wire), len(pic["image.png"])


def command(camera, raw, record):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        query = root / "original.png"
        query.write_bytes(raw)
        folder = root / "output"
        cmd = [
            sys.executable,
            "-m",
            "radial.stream_ink_profile",
            str(query),
            "--camera",
            record["file"],
            record["sha256"],
            "--out-dir",
            str(folder),
        ]
        start = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, check=True, timeout=90)
        wall = time.perf_counter() - start
        data, files = studio.read(raw, False, camera)
        assert json.loads(p.stdout) == json.loads(json.dumps(data)) == read(folder / "result.json")
        assert all((folder / f).read_bytes() == value for f, value in files.items())
        return dict(
            input=sha(query), seconds=wall, output=data["files"], captured=sha256(p.stdout).hexdigest()
        )


def recognition(camera, im, labels, slot):
    state, eye, amount, picture = exact(camera, im)
    assert slot["empty"] == state.blank
    common = dict(edited=int(not state.blank), packet=amount, png=picture)
    if not eye.guesses:
        assert slot["empty"] and not slot["accepted"] and not slot["top"]
        return common | dict(
            changed_top=0,
            changed_list=0,
            changed_approval=0,
            changed_group=0,
            drift=0.0,
            post=0.0,
            margin=0.0,
        )
    rank = [labels[c] for c in eye.guesses]
    return common | dict(
        changed_top=int(slot["top"][0] != rank[0]),
        changed_list=int(slot["top"] != rank),
        changed_approval=int(slot["accepted"] != (eye.text is not None)),
        changed_group=int((slot["style"] == 13) != eye.group),
        drift=abs(slot["confidence"] - eye.confidence),
        margin=abs(
            (slot["probabilities"][0] - slot["probabilities"][1]) - (eye.values[0] - eye.values[1])
        ),
        post=max(abs(x - y) for x, y in zip(slot["probabilities"], eye.values, strict=True)),
    )


def stats(rows):
    n = len(rows)
    return dict(
        samples=n,
        **{
            k: sum(a[k] for a in rows)
            for k in ("changed_top", "changed_list", "changed_approval", "changed_group", "edited")
        },
        **{k: max(a[k] for a in rows) for k in ("drift", "post", "margin")},
        **{k: statistics.median(a[k] for a in rows) for k in ("packet", "png")},
    )


def run(index, freeze, recount):
    t = time.perf_counter()
    cg = cpu()
    cv2.setNumThreads(1)
    assert not RESULT.exists() and __debug__ and torch.get_num_threads() == 1
    assert (
        sha(PUB / "verification.json") == recount and read(PUB / "verification.json")["freeze"] == freeze
    )
    assert sha(FREEZE) == freeze
    options = recover(index)
    original = read(FREEZE)
    assert original["pins"]["option"] == options["option"]
    panel, meta, raw = material()
    traces = {}
    cameras = {}
    photos = list(panel.values())
    for m, record in options["profiles"].items():
        base = time.perf_counter()
        camera = studio.load(record["file"], record["sha256"])
        restore = time.perf_counter() - base
        cold = command(camera, raw, record)
        cameras[m] = camera
        labels = {c: i for i, c in enumerate(camera.camera.reader.letters)}
        u = original["models"][m]
        stored = {r["i"]: r for r in load_rows(answers(m), u["file"]) if r["i"] in panel}
        scores = {i: recognition(camera, im, labels, stored[i]) for i, im in panel.items()}
        extra = []
        for im in supplements():
            state, eye, size, pix = exact(camera, im)
            extra.append(dict(blank=state.blank, wire=size, png=pix, status=eye.decision))
        assert [z["blank"] for z in extra] == [False, True]
        traces[m] = dict(
            restore=restore,
            cold=cold,
            synthetic=extra,
            all=stats(list(scores.values())),
            sets={
                c: stats([results for i, results in scores.items() if meta[i]["corpus"] == c])
                for c in SETS
            },
            times=dict(read=[], capture=[], project=[]),
        )
        print(m, traces[m]["all"], flush=True)
    for run in range(5):
        for m in list(cameras)[:: (-1) ** run]:
            bridge = cameras[m]
            gc.collect()
            start = time.perf_counter()
            direct = [bridge.camera.reader.read(i) for i in photos]
            a = time.perf_counter()
            packets = [Plane.from_field(bridge.camera.forward(i)).to_bytes() for i in photos]
            b = time.perf_counter()
            answers_ = [bridge.inspect(v)[1].reading for v in packets]
            c = time.perf_counter()
            for image, r, s in zip(photos, direct, answers_, strict=True):
                assert r.glyph.rgba == s.glyph.rgba == image.convert("RGBA").tobytes()
                assert r.text == s.text and r.guesses == s.guesses and r.decision == s.decision
            for k, e in zip(("read", "capture", "project"), (a - start, b - a, c - b), strict=True):
                traces[m]["times"][k].append(e)
    for v in traces.values():
        v["median_ms_per_image"] = {
            k: float(np.median(q)) * 1000 / len(photos) for k, q in v["times"].items()
        }
    assert sha(FREEZE) == freeze and recover(index) == options
    write(
        RESULT,
        dict(
            profiles=index,
            freeze=freeze,
            recount=recount,
            program=sha(__file__),
            source={c: [meta[i]["source"] for i in panel if meta[i]["corpus"] == c] for c in SETS},
            n=len(photos),
            results=traces,
            cost=receipt(cg, t),
        ),
    )
    print("verified", sha(RESULT))


if __name__ == "__main__":
    run(*sys.argv[1:])
