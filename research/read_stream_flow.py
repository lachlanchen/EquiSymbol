"""Predict boundaries, aligned readings and free answers before opening new source texts."""

from __future__ import annotations
import sys
from base64 import b64encode
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
import torch

from radial import stream_flow as flow
from radial.stream_exchange import dumps
from research import read_stream_paper_questions as camera
from research import emit_stream_reading_transfer as old
from research import verify_stream_reading_transfer as prior
from research import train_stream_flow as fit
from research import stream_flow_material as base
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from research.stream_runtime import job

HERE = "research/read_stream_flow.py"
OUT = base.PUBLIC / "freeze.json"
ROOT = base.DEVICE / "readings"
STYLES = ("clean", "noisy")
SENSORS = ("line", "field")
HISTORICAL = "768a8ca314874b99fec57f46f9e618a6ae63be5711dc4af62dc884944a08bbe1"
ANONYMOUS = "75f39daf0aff4fe45ad91c0a86e90691dbf730ecf24fa77c164d208df3bb004f"
PROOF = "99b03761b3590823438f68f5b15fc5fc507b787ca108406593ec4e0ac429f156"


def auth(pin):
    x = fit.authenticate(pin)
    fixed = base.verified(x["source"], only=("images.json", "images.zip"))
    info, articles, _, _, seen = prior.confirmed(ANONYMOUS, PROOF)
    assert info["selected"] == "field" and old.PIN == camera.PIN
    captured = {(r["id"], r["edition"]): r for r in camera.verify(HISTORICAL)}
    pre = {v["address"]: v for v in seen if v["model"] == "field"}
    asked = []
    for a in articles:
        if a["task"] != "read":
            continue
        for style in STYLES:
            r = captured[a["index"], style]
            k = r["source"]
            image = a["camera"][style]
            assert (
                r["transcript"] == image["transcript"]
                and k == image["file"]
                and r["image"] == image["original"]
            )
            p = pre[k]
            assert p["source"] == r["source_fp"] and len(p["text"]) == len(r["layout"]) == len(
                r["transcript"]
            )
            asked.append(
                dict(
                    key=a["id"],
                    lang=a["lang"],
                    questions=a["questions"],
                    style=style,
                    photo=r["image"],
                    file=k,
                    layout=r["layout"],
                    transcript=r["transcript"],
                    projected=p["text"],
                )
            )
    assert len(asked) == 344
    photos = read(base.SOURCE / "images.json")
    assert len(photos) == fixed["held"]["documents"]
    signature = dict(
        script=sha(HERE),
        fit=pin,
        preparation=x["source"],
        weights=x["weights"],
        earlier=ANONYMOUS,
        proof=PROOF,
        images=HISTORICAL,
        language=old.PIN,
        reader=info["choice"],
        bindings={
            str(k): sha(k)
            for k in (camera.SCRIPT, old.HERE, prior.HERE, fit.HERE, "radial/stream_flow.py")
        },
    )
    return signature, asked, photos


def interpret(net, item):
    raw = item["transcript"]
    layout = item["layout"]
    second = item["projected"]
    if len(raw) != len(second) or len(raw) != len(layout):
        raise ValueError("A proposed reading must retain exactly one position per cell")
    plan = flow.read(net, raw, layout)
    return dict(
        id=item["key"],
        style=item["style"],
        photo=item["photo"],
        file=item["file"],
        decisions=[asdict(z) for z in plan.breaks],
        versions={
            m + "-" + sensor: plan.apply(m, values=value).value
            for m in flow.POLICIES
            for sensor, value in zip(SENSORS, (raw, second), strict=True)
        },
    )


def identity(prompt):
    return sha256(np.asarray(prompt, dtype="<i4").tobytes()).hexdigest()


def pool(versions, asked, codec):
    requests = []
    batch = {}
    for page, a in zip(versions, asked, strict=True):
        assert page["id"] == a["key"] and page["photo"] == a["photo"] and page["style"] == a["style"]
        for label, text in page["versions"].items():
            for j, q in enumerate(a["questions"]):
                value = old.inputs.parallel.reading(text, q, a["lang"])
                prompt, trim = old.inputs.parallel.chat_ids(value, codec, "native", old.CAP["read"])
                k = identity(prompt)
                if batch.setdefault(k, prompt) != prompt:
                    raise ArithmeticError("Non-unique request address")
                requests.append(
                    dict(
                        id=page["id"],
                        arm=page["style"] + "-" + label,
                        number=j,
                        task="read",
                        answer=k,
                        lost=trim,
                    )
                )
    assert len(requests) == 344 * 8 * 2
    return requests, {"read": batch}


def fresh(signature, dest, photos, device, clock):
    t = perf_counter()
    agent, _ = camera.Model.load(
        camera.CARD, expected=camera.PIN, device=device, books=False, with_shelf=False
    )
    eye = old.OpticalReader.load(signature["reader"], "field", device=device)
    torch.cuda.synchronize()
    clock["camera_load"] = perf_counter() - t
    result = []
    saved = set()
    ready = []
    size = 0

    def finish():
        nonlocal size
        if not ready:
            return
        t = perf_counter()
        cuts = [r[1] for r in ready]
        observations = eye.observe(cuts)
        for (address, _), reading in zip(ready, eye.project(cuts, observations), strict=True):
            address["projected"] = reading.letters
            address["code"] = b64encode(reading.data).decode("ascii")
        torch.cuda.synchronize()
        clock["field"] += perf_counter() - t
        ready.clear()
        size = 0

    try:
        with ZipFile(base.SOURCE / "images.zip") as pictures, ZipFile(dest / "sources.zip", "w") as wire:
            for num, page in enumerate(photos):
                assert page["id"] == num
                for style in STYLES:
                    address = page["images"][style]
                    payload = pictures.read(address)
                    assert sha256(payload).hexdigest() == address
                    t = perf_counter()
                    try:
                        photo = camera.paper.photograph(agent, payload)
                    except ValueError as exc:
                        item = dict(error=str(exc))
                    else:
                        raw = photo.view.text
                        paper = photo.folio
                        layout = [
                            (g.box, g.method, g.line, g.suggested, g.confidence) for g in paper.cells
                        ]
                        item = dict(error=None)
                        if not raw or len(paper) != len(raw):
                            item["error"] = "no aligned cell reading"
                        torch.cuda.synchronize()
                        clock["camera"] += perf_counter() - t
                        t = perf_counter()
                        if len(paper):
                            tape = dumps(agent.joint.encode(paper))
                            tag = sha256(tape).hexdigest()
                            if tag not in saved:
                                wire.writestr(ZipInfo(tag), tape)
                                saved.add(tag)
                            item.update(
                                original=tag,
                                turns=int(photo.view.orientation.turns),
                                deskew=float(photo.view.deskew),
                                size=list(photo.plane.size),
                                original_layout=layout,
                                first=raw,
                                source_fp=paper.fingerprint,
                            )
                            if item["error"] is None:
                                item.update(transcript=raw, file=tag, layout=layout)
                                ready.append((item, paper.strip_labels()))
                                size += len(paper)
                        clock["archive"] += perf_counter() - t
                    if item["error"]:
                        item.update(layout=[], file=None, transcript="", projected="", code="")
                    item.update(key=num, style=style, photo=address)
                    result.append(item)
                    if size >= 5000:
                        finish()
                if (num + 1) % 32 == 0:
                    print("observed", num + 1, len(saved), dict(clock), flush=True)
            finish()
    finally:
        agent.close()
    return result


def load(root, files, name):
    k = name + ".jsonl.gz"
    return list(load_rows(root / k, files[k]))


def verify(stamp):
    if not stamp or sha(OUT) != stamp:
        raise ValueError("Check native release")
    sealed = read(OUT)
    signature, asked, photos = auth(sealed["fit"])
    assert all(sealed[k] == val for k, val in signature.items())
    assert {p.name: sha(p) for p in sorted(ROOT.iterdir())} == sealed["files"]
    logs = {k: load(ROOT, sealed["files"], k) for k in ("sources", "boundaries", "requests", "replies")}
    assert [r["photo"] for r in logs["sources"]] == [p["images"][s] for p in photos for s in STYLES]
    assert all(len(v) == sealed["numbers"][k] for k, v in logs.items())
    return sealed, asked, logs


@torch.inference_mode()
def main(pin):
    start = perf_counter()
    if not __debug__ or OUT.exists() or ROOT.exists():
        raise ValueError("Keep terminal replies")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    sign, asked, photos = auth(pin)
    times = Counter()
    net = flow.Model.load(sign["weights"])
    with job(0.76) as sysinfo, TemporaryDirectory(dir=base.DEVICE) as tmp:
        dest = Path(tmp)
        assert sysinfo.world == 1 and "4090" in torch.cuda.get_device_name()
        sources = fresh(sign, dest, photos, sysinfo.device, times)
        codec, joint = old.lexicon()
        save_rows(dest / "sources.jsonl.gz", sources)
        t = perf_counter()
        decisions = [interpret(net, a) for a in [*asked, *sources]]
        times["boundaries"] = perf_counter() - t
        requests, items = pool(decisions[: len(asked)], asked, codec)
        save_rows(dest / "boundaries.jsonl.gz", decisions)
        save_rows(dest / "requests.jsonl.gz", requests)
        core, _ = old.frozen(sysinfo.device)
        replies, elapsed = old.generate(core, codec, joint, items, dest)
        save_rows(dest / "replies.jsonl.gz", replies)
        times.update(elapsed)
        assert sign == auth(pin)[0]
        files = {p.name: sha(p) for p in sorted(dest.iterdir())}
        costs = old.resources(start)
        assert (
            costs["allocated"] <= 21 * 2**30
            and costs["wall_seconds"] <= 10800
            and costs["cgroup_peak"] <= 20 * 2**30
            and not costs["swap"]
        )
        log = dict(
            **sign,
            files=files,
            numbers=dict(
                sources=len(sources),
                boundaries=len(decisions),
                requests=len(requests),
                replies=len(replies),
            ),
            times=dict(times),
            cost=costs,
        )
        dest.rename(ROOT)
    write(OUT, log)
    print(sha(OUT), log["numbers"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
