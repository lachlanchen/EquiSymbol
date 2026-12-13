"""Fetch the last 24 reserved works and exclude near-copies before learning.

This module deliberately has no access to target strings in either
assessment source. All image addresses refer to the archived originals.
"""

from __future__ import annotations

import hashlib
import io
import sys
import time

import numpy as np
import requests
from PIL import Image
from research.stream_manuscript_sources import PUB, MANIFEST, SPLITS, certify, examples
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt
from research import stream_ancient_material as source

INVENTORY = "ba0f60392a4ddda0e6e509601a3eda148f4f4cb854e97a7d369342e2689805e4"
PROTOCOL = "95afd48ed53fd4be3b5f5548611a6ed5972e653460a8cd8557b804b56857eec4"
ANCIENT = "aa1161a35a3cf0fdb9286fcc09f51c5f3a3aecd18f8a1afe4427e8cf22e79249"
CAMERA = "746118d973a8a3cabb2ab8392ce896ae650dbad5b1b39834ec2885e1c33e2366"
FIT = "21ebf14544b0c82755111188abd922f29c2be0a07866d73c1718f3917b406fb5"
ADMISSION = PUB / "reservation.json"


def pins():
    assert sha(PUB / "plan.md") == PROTOCOL and sha(MANIFEST) == INVENTORY
    assert (
        sha(PUB / "verification.json")
        == "bcadcdf304a79c5c21dcad9adf7b7ae2b0725f74ee77487141fab76d06481ed7"
    )
    assert sha(PUB.parent / "routing/camera.json") == CAMERA
    assert sha(PUB.parent / "fit.json") == FIT
    return dict(
        protocol=PROTOCOL,
        inventory=INVENTORY,
        ancient=ANCIENT,
        camera=CAMERA,
        fit=FIT,
        code=sha(__file__),
        reader=sha("research/stream_manuscript_sources.py"),
    )


def selected():
    saved = source.roster(ANCIENT)["cases"]["reserve"]
    assert len(saved) == 96 and all(r["ordinal"] == j for j, r in enumerate(saved))
    rows = [
        {k: r[k] for k in ("index", "image", "path_sha", "ordinal", "group", "bytes", "side")}
        for r in saved[48:]
    ]
    assert len(set(r["group"] for r in rows)) == 24
    return rows


def ancient():
    for r in selected():
        data = (source.IMAGES / (r["image"] + ".png")).read_bytes()
        assert len(data) == r["bytes"] and hashlib.sha256(data).hexdigest() == r["image"]
        yield dict(row=r["ordinal"], group=r["group"], source=r["image"], split="reserved"), data, {}


def scan(blob):
    with Image.open(io.BytesIO(blob)) as im:
        im.load()
        rgba = im.convert("RGBA")
        thumb = np.asarray(rgba.convert("L").resize((32, 32), Image.Resampling.BOX), dtype=np.int16)
        return im.size, hashlib.sha256(rgba.tobytes()).hexdigest(), thumb.flatten()


def verify(pin):
    if not __debug__ or not pin or sha(ADMISSION) != pin:
        raise ValueError("Require source reservation")
    spec = read(ADMISSION)
    assert spec["pins"] == pins() and spec["reserved"] == selected()
    roster = certify(INVENTORY)
    ok = [
        r["row"]
        for r in roster["assignment"]
        if r["row"] == r["original"] and r["split"] == "train" and r["group"] not in spec["excluded"]
    ]
    assert ok and ok == spec["train"]
    return spec


def run(protocol):
    c = cpu()
    t = time.perf_counter()
    assert protocol == PROTOCOL and not ADMISSION.exists() and __debug__
    files = pins()
    reserved = selected()
    urls = {source.key(it["rfilename"]): it["rfilename"] for it in read(source.INVENTORY)["siblings"]}
    with requests.Session() as caller:
        for i, r in enumerate(reserved, 1):
            source.fetch(r, caller, urls)
            if not i % 4:
                print("verified", i, flush=True)
    meta = []
    thumbs = []
    for s in (*SPLITS, "reserved"):
        sample = ancient() if s == "reserved" else examples(INVENTORY, s)
        for obj, data, _ in sample:
            dims, digest, thumb = scan(data)
            meta.append(
                dict(
                    split=s,
                    row=obj["row"],
                    sha=digest,
                    size=dims,
                    source=obj["source"],
                    group=obj["group"],
                )
            )
            thumbs.append(thumb)
    a = np.stack(thumbs)
    training = [i for i, m in enumerate(meta) if m["split"] == "train"]
    other = [i for i, m in enumerate(meta) if m["split"] != "train"]
    assert len(training) == 197 and len(other) == 25 + 112 + 48
    nearest = {}
    exclude = set()
    hits = []
    for i in other:
        d = np.abs(a[training] - a[i]).sum(1)
        s = meta[i]["split"]
        nearest[s] = min(int(d.min()), nearest.get(s, 2**31))
        for j, k in enumerate(training):
            exact = meta[k]["sha"] == meta[i]["sha"] and meta[k]["size"] == meta[i]["size"]
            if exact or d[j] <= 1536:
                exclude.add(meta[k]["group"])
                hits.append(
                    dict(
                        train=meta[k]["row"], other=meta[i]["row"], split=s, exact=exact, error=int(d[j])
                    )
                )
    records = [meta[i]["row"] for i in training if meta[i]["group"] not in exclude]
    assert records and files == pins()
    write(
        ADMISSION,
        dict(
            pins=files,
            train=records,
            reserved=reserved,
            nearest={s: v / 1024 for s, v in nearest.items()},
            excluded=sorted(exclude),
            hits=hits,
            rgba_order=hashlib.sha256("".join(r["sha"] for r in meta).encode()).hexdigest(),
            thumbnails=hashlib.sha256(a.astype("u1").tobytes()).hexdigest(),
            comparisons=len(training) * len(other),
            cost=receipt(c, t),
        ),
    )
    assert verify(sha(ADMISSION))["train"] == records
    print("admitted", len(records), len(exclude), sha(ADMISSION), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
