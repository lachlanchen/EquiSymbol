"""Fit a rubbing gate that also sees unassembled drawings as negatives."""

from collections import Counter, defaultdict
from dataclasses import replace
from io import BytesIO
import math
import sys
import time
import numpy as np
from PIL import Image

from research.train_stream_rubbing_gate import (
    material,
    solve,
    features,
    signature,
    Material,
    RUBBING,
    source,
    load as original_fit,
    sha,
    verify,
    write,
    cpu,
    receipt,
    OUT,
    TEMP,
    LOG,
)
from research.stream_series import montage, ORIGINS, LENGTHS, groups
from research.stream_heritage import roster, original, TARGET, TEMP as INVENTORY

PUBLIC = OUT / "strips"
WORK = TEMP / "strips"
FITTED = PUBLIC / "fit.json"
DETAIL = WORK / "examples.json"
ASSET = WORK / "gate.json"
BEFORE = "8c158840e1f64db54f1c7c9e40c15b849ca0144941b11af6dacefd96f0407b38"
REGISTRATION = "47391584262cd576381b6e3c01a3ab18640eba6893181fc6eb7ce20b7516321b"
BANK = "b7a90486e1b727af716da82549da1423bfca611aa007d912953e70377db48fa2"


def binding():
    return {
        k: sha("research/" + k + ".py")
        for k in (
            "train_stream_series_gate",
            "stream_heritage",
            "stream_series",
            "train_stream_rubbing_gate",
            "train_stream_material",
        )
    }


def check(part):
    info = verify(INVENTORY, BANK)
    for ext in (".bits", ".jsonl"):
        name = part + ext
        if sha(TARGET / name) != info["files"][name]:
            raise ValueError("Changed sign extraction")
    return info["counts"][part]["images"]


def strips(part, seed, skip, counts):
    n = check(part)
    buckets = defaultdict(list)
    for entry in roster(part):
        if entry["source"] in ORIGINS and entry["sha"] not in skip:
            buckets[entry["source"]].append(entry)
    if n < sum(map(len, buckets.values())):
        raise ValueError("more drawings than inventory")
    rng = np.random.default_rng(seed)
    with (TARGET / (part + ".bits")).open("rb") as fp:
        for kind in ORIGINS:
            counts[kind] = len(buckets[kind])
            order = rng.permutation(len(buckets[kind]))
            pos = 0
            for j in range(180):
                length = LENGTHS[j % 4]
                seq = [buckets[kind][k] for k in order[pos : pos + length]]
                if len(seq) != length:
                    break
                pos += length
                pic, _ = montage([original(fp, x) for x in seq], rng, bool((j // 4) % 2))
                yield kind, tuple(x["sha"] for x in seq), Image.open(BytesIO(pic)).convert("RGB")


def additional(counts):
    for kind, seq, pic in strips("fit", 24300, set(), counts):
        yield "fit", kind, seq, pic
    check("dev")
    for data, row in groups("dev"):
        yield "dev", row["group"], tuple(row["inputs"]), Image.open(BytesIO(data)).convert("RGB")


def scope(model, events):
    out = {}
    for part in ("fit", "dev"):
        out[part] = {}
        for kind in ("rubbing", "paper", "photo", "strip"):
            scores = [r["score"] for r in events if r["part"] == part and r["role"] == kind]
            out[part][kind] = dict(
                n=len(scores),
                passes=sum(v >= model.minimum for v in scores),
                min=min(scores),
                max=max(scores),
            )
    return out


def fit(pin):
    start = time.perf_counter()
    cg = cpu()
    if (
        pin != REGISTRATION
        or sha(PUBLIC / "plan.md") != pin
        or any(p.exists() for p in (ASSET, FITTED, DETAIL))
    ):
        raise ValueError("registration, or repeated selection")
    _, obs = original_fit(BEFORE)
    prior = verify(LOG, obs["train"])
    data = []
    matrix = []
    seen = set()
    for before, (part, kind, im) in zip(prior, material(source(RUBBING)), strict=True):
        key = signature(im)
        if (part, kind, key) != (before["part"], before["role"], before["signature"]):
            raise ValueError("Changed previous material")
        seen.add(key)
        data.append(dict(part=part, role=kind, signature=key))
        matrix.append(features(im))
    counts = {}
    removed = Counter()
    ids = {"fit": set(), "dev": set()}
    for part, origin, seq, pic in additional(counts):
        key = signature(pic)
        if key in seen:
            removed[part] += 1
            continue
        seen.add(key)
        ids[part].update(seq)
        data.append(dict(part=part, role="strip", signature=key, source=origin, inputs=seq))
        matrix.append(features(pic))
    if ids["fit"] & ids["dev"]:
        raise ValueError("shared sign")
    x = np.stack(matrix)
    y = np.array([r["role"] == "rubbing" for r in data])
    train = np.array([r["part"] == "fit" for r in data])
    model, sol = solve(x[train], y[train])
    s = np.array(
        [
            model.intercept
            + math.fsum((model.coefficients * ((v - model.means) / model.scales)).tolist())
            for v in matrix
        ]
    )
    low = float(np.quantile(s[y & ~train], 0.05))
    high = float(s[~y & ~train].max())
    level = max(math.nextafter(high, math.inf), 0.5 * (low + high))
    model = replace(model, minimum=level)
    for r, val in zip(data, s, strict=True):
        r["score"] = float(val)
    summary = scope(model, data)
    dev = summary["dev"]
    eligible = dev["rubbing"]["passes"] >= 0.90 * dev["rubbing"]["n"] and not any(
        dev[v]["passes"] for v in ("paper", "photo", "strip")
    )
    write(ASSET, model.dump())
    write(DETAIL, data)
    assert Material.load(ASSET, expected=sha(ASSET)).dump() == model.dump()
    write(
        FITTED,
        dict(
            plan=pin,
            old=BEFORE,
            inventory=BANK,
            code=binding(),
            sources=counts,
            removed=removed,
            individual_drawings={k: len(v) for k, v in ids.items()},
            weights=sha(ASSET),
            train=sha(DETAIL),
            parameters=1 + len(model.coefficients),
            threshold=level,
            positive_q05=low,
            worst_negative=high,
            eligible=eligible,
            summary=summary,
            cost=receipt(cg, start),
            solution=sol,
        ),
    )
    print(sha(FITTED), eligible, summary)


def load(pin):
    info = verify(FITTED, pin)
    if (
        info["code"] != binding()
        or sha(DETAIL) != info["train"]
        or sha(PUBLIC / "plan.md") != info["plan"]
        or info["old"] != BEFORE
    ):
        raise ValueError("fit changed")
    return Material.load(ASSET, expected=info["weights"]), info


if __name__ == "__main__":
    fit(*sys.argv[1:])
