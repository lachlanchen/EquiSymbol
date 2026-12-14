"""Reenter original and returned sign images on CPU, then compare with archived decisions."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from radial.stream_sign_volume import BOOK, INSTALL, Volume, OUTPUT
from radial.stream_selection_base import lexicon
from radial.match_drawing import deliver, display
from radial.stream_sign_index import raster
from radial.stream_folio import Folio
from radial.stream_example_bank import one
from research import (
    stream_oracle_release as panel,
    stream_oracle_fit as work,
    install_stream_oracle as installer,
)
from research import stream_oracle_data as data
from research.stream_legend import sha, read

TARGET = OUTPUT / "replay.json"


def clock(samples):
    if not samples:
        raise ValueError("No recorded calls")
    return dict(
        n=len(samples),
        total=sum(samples),
        median=float(np.median(samples)),
        p95=float(np.quantile(samples, 0.95)),
    )


def packet(a, joint):
    # Recover original bytes independently of whether the model selected it.
    keys = {}
    for role, cell in (("input", a.source), ("answer", a.answer)):
        items = deliver(Folio((cell,)), joint)
        assert len(items) == 2
        keys[role] = {n: sha256(b).hexdigest() for n, b in items.items()}
    if a.example is None:
        assert not a.image.accepted and a.answer == a.source
    else:
        assert a.answer == (a.example if a.image.accepted else a.source)
    return keys


def specimen(run, i, pin, joint, form, raw, roles):
    dest = run / f"sample-{i}"
    dest.mkdir(mode=0o700)
    p = dest / "input.png"
    p.write_bytes(raw)
    tic = perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "radial.match_drawing",
            str(p),
            "--index",
            pin,
            "--output",
            str(dest / "fresh"),
            "--eqg",
        ],
        capture_output=True,
        timeout=120,
        check=True,
    )
    cold = perf_counter() - tic
    receipt = read(dest / "fresh/receipt.json")
    assert (
        receipt == json.loads(proc.stdout)
        and receipt["release"] == pin
        and sha(p) == receipt["raw_sha256"]
    )
    assert receipt["result"] == form.report()
    actual = display(form, joint)
    assert set(receipt["files"]) == set(actual)
    for name, b in actual.items():
        assert (
            b == (dest / "fresh" / name).read_bytes() and sha256(b).hexdigest() == receipt["files"][name]
        )
    for role, cell in [("input", form.source), ("answer", form.answer)]:
        assert one(actual[role + ".eqg"], joint) == cell == one(actual[role + ".png"])
    return dict(
        registration=roles, receipt=sha(dest / "fresh/receipt.json"), seconds=cold, files=len(actual)
    )


def compare(run, vol, joint, pin, a, part, meta):
    cuts = vol.cuts
    name = vol.spec["mode"]
    tag = vol.spec["selection"]
    f = work.LOCAL / panel.bookname(part, tag)
    image, letter = "five", name
    with np.load(f) as x:
        frozen = {
            k: x[k]
            for k in [
                "five_sha256",
                "five_support",
                *(m + s for m in ("five", name) for s in ("_rank", "_confidence")),
            ]
        }
    items = list(data.records(part, panel.SOURCE))
    pixels = panel.assets(meta, part)
    logs = run / f"{part}.jsonl"
    n = len(items)
    measured = []
    saved = []
    hi = [0.0, 0.0]
    match = Counter()
    cases = []
    start = perf_counter()
    with ZipFile(BOOK) as files, logs.open("xb") as out:
        addresses = data.members(files)
        for i, r in enumerate(items):
            b = files.read(addresses[r["path"]])
            assert i == r["index"] and data.digest(b) == r["sha256"]
            tic = perf_counter()
            reply = vol.read(b)
            measured.append(perf_counter() - tic)
            assert reply.source == one(b)
            if reply.example is not None:
                assert np.array_equal(raster(reply.source), pixels[i])
                j = reply.ordinal
                assert sha256(reply.blob).digest() == bytes(a["source"][j])
                expected = int(reply.image.indices[0])
                left = int(np.sum(a["sizes"][:expected]))
                assert left <= j < left + int(a["sizes"][expected])
                assert reply.example == one(reply.blob)
                assert tuple(vol.names[k] for k in reply.letter.indices) == reply.candidates
                match["addressed"] += 1
            else:
                assert not np.any(pixels[i])
                match["empty"] += 1
            tic = perf_counter()
            media = packet(reply, joint)
            saved.append(perf_counter() - tic)
            record = dict(index=i, input=r["sha256"], payload=reply.report(), carrier=media)
            for pos, (key, mode, call) in enumerate(
                [("image", image, reply.image), ("letter", letter, reply.letter)]
            ):
                ids = frozen[mode + "_rank"][i].tolist()
                conf = float(frozen[mode + "_confidence"][i])
                cut = cuts[key]
                assert call.threshold == cut and call.accepted == bool(
                    call.indices and cut is not None and call.probability >= cut
                )
                same = bool(call.indices) and ids[0] == call.indices[0]
                agree = call.accepted == (cut is not None and conf >= cut)
                hi[pos] = max(hi[pos], abs(conf - call.probability))
                match[key + "_top"] += int(same)
                match[key + "_five"] += int(ids == list(call.indices))
                match[key + "_decision"] += int(agree)
                match[key + "_accept"] += int(call.accepted)
                if not same or not agree or ids != list(call.indices):
                    record[key + "_alternate"] = dict(indices=ids, confidence=conf)
            match["same_support"] += int(reply.ordinal == int(frozen["five_support"][i]))
            match["same_picture"] += int(
                reply.blob is not None and sha256(reply.blob).digest() == bytes(frozen["five_sha256"][i])
            )
            out.write((json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode())
            if i % 2048 == 2047:
                print(part, i + 1, "verified", flush=True)
    elapsed = perf_counter() - start
    # No score or specimen choice before all the native rows in this split are recorded.
    grades = Counter()
    with logs.open("rb") as fh:
        for i, (r, rec) in enumerate(zip(items, map(json.loads, fh), strict=True)):
            p = rec["payload"]
            assert rec["index"] == i and rec["input"] == r["sha256"]
            if part == "unassigned":
                if i == 0:
                    cases.append((i, "first_unassigned"))
                continue
            if not r["eligible"]:
                continue
            g = p["image"]["ids"]
            correct = bool(g) and int(a["classes"][g[0]]) == r["category"]
            accepted = p["image"]["accepted"]
            grades["images"] += 1
            grades["right_image"] += int(correct)
            grades["accepted"] += int(accepted)
            grades["accepted_right"] += int(correct and accepted)
            for key in ("right" if correct else "wrong", "accepted" if accepted else "declined"):
                if key not in [k for _, k in cases]:
                    cases.append((i, key))
            if r["literal"] is not None:
                ok = bool(p["proposed"]) and p["proposed"][0] == r["literal"]
                grades["unambiguous"] += 1
                grades["name_accept"] += int(p["literal"]["accepted"])
                grades["name_accept_correct"] += int(p["name"] == r["literal"])
                if r["training"] > 0:
                    grades["known"] += 1
                    grades["named"] += int(ok)
    with ZipFile(BOOK) as files:
        examples = {}
        addresses = data.members(files)
        for i, key in cases:
            if i in examples:
                examples[i]["roles"].append(key)
                continue
            raw = files.read(addresses[items[i]["path"]])
            form = vol.read(raw)
            examples[i] = dict(raw=raw, form=form, roles=[key])
    assets = []
    for i, w in examples.items():
        assets.append(specimen(run, part + str(i), pin, joint, w["form"], w["raw"], w["roles"]))
    agree = all(match[key] * 1000 >= 999 * n for key in ("letter_top", "image_top"))
    result = dict(
        n=n,
        seconds=elapsed,
        calls=clock(measured),
        first64=clock(measured[:64]),
        carriers=clock(saved),
        archive=sha(logs),
        agreement=dict(match),
        peak_drift=hi,
        grades=dict(grades),
        examples=assets,
        qualifies=agree,
    )
    print(part, n, match, flush=True)
    return result


def main(pin):
    if not __debug__ or sha(INSTALL) != pin or TARGET.exists() or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Require one pinned CPU, a signed release and no prior result")
    os.umask(0o077)
    torch.set_num_threads(1)
    spec = read(INSTALL)
    data.check(spec["bindings"])
    a, tag, mode, cuts, meta = installer.settings(spec["answers"], spec["result"], spec["verification"])
    assert tag == spec["selection"] and mode == spec["mode"] and cuts == spec["cuts"]
    base = installer.BASE / ("check-" + pin[:16])
    base.mkdir(mode=0o700)
    t = perf_counter()
    joint = lexicon()[1]
    restore_lexicon = perf_counter() - t
    t = perf_counter()
    with Volume.load(pin) as reader:
        restore = perf_counter() - t
        for v in ["white", "black", (0, 15, 8, 0)]:
            reply = reader.read(Image.new("RGBA", (31, 57), v))
            assert (
                not reply.image.accepted and not reply.letter.accepted and reply.source == reply.answer
            )
            packet(reply, joint)
        stats = {s: compare(base, reader, joint, pin, a, s, meta) for s in ("test", "unassigned")}
    # Rerun a one-cell input with only the picture assets restored.
    first = min(base.glob("sample-test*/input.png"), key=lambda p: int(p.parent.name[11:]))
    with Volume.load(pin, pictures_only=True) as vr:
        assert not vr.names and vr.head is None
        got = vr.read(first.read_bytes())
        assert got.report()["name"] is None
        assert one((first.parent / "fresh/answer.png").read_bytes()) == got.answer
    use = resource.getrusage(resource.RUSAGE_SELF)
    work.publish(
        TARGET,
        dict(
            index=pin,
            source=sha(Path("research/replay_stream_oracle.py")),
            restore_seconds=restore,
            alphabet_seconds=restore_lexicon,
            results=stats,
            flat=3,
            without_spelling=True,
            cpu_seconds=use.ru_utime + use.ru_stime,
            peak_kib=use.ru_maxrss,
            child_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            qualifies=all(v["qualifies"] for v in stats.values()),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
