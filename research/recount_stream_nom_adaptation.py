"""Rebuild the post-adaptation comparison from the emitted addresses and original annotations."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
import sys
import time

import numpy as np
import torch
from research import recount_stream_nom_reader as direct
from research import grade_stream_nom_adaptation as report
from research.grade_stream_nom_adaptation import (
    release,
    train,
    data,
    fixed,
    PUBLIC,
    read,
    sha,
    write,
    cpu,
    receipt,
)
from research.stream_exam_kit import load_rows

REPLAY = PUBLIC / "recount.json"


def exposure(letters, records):
    fitting = set()
    positions = [r for r in records if r[0]["split"] == "train"]
    real = []
    for _, row in positions:
        for glyph in row["chars"]:
            s = glyph["text"] or ""
            if len(s) == 1:
                fitting.add(s)
                if s in letters:
                    real.append(s)
    with np.load(data.SAMPLES, allow_pickle=False) as v:
        assert real == [letters[i] for i in v["label"]]
        printed = [letters[i] for i in v["addresses"]]
        hashes = {sha256(g.tobytes()).hexdigest() for g in v["real"]}
    gen = torch.Generator().manual_seed(848118)
    seen = [
        {s[j] for j in torch.randint(len(s), (8192 * 128,), generator=gen).unique().tolist()}
        for s in (real, printed)
    ]
    overall = seen[0] | seen[1]
    assert len(overall) == read(train.FIT)["draws"]["used"]
    return fitting, seen[0], seen[1], hashes


def recount(pin, freeze):
    start = time.perf_counter()
    group = cpu()
    if REPLAY.exists() or not __debug__ or sha(report.RESULT) != pin:
        raise ValueError("need exact outcome")
    r = read(report.RESULT)
    assert (
        r["freeze"] == freeze
        and sha(report.LEDGER) == r["ledger"]
        and r["producer"] == sha(report.__file__)
    )
    _, bank, obs, original, ctrl = release.verify(freeze)
    signed = list(load_rows(report.LEDGER, r["ledger"]))
    roster = fixed.corpus.certify(fixed.INVENTORY)["assignment"]
    dataset = [
        (id, p)
        for id, p in zip(roster, fixed.corpus.rows(["chars"]), strict=True)
        if id["row"] == id["original"]
    ]
    prev, impressions, fonts, hashes = exposure(bank, dataset)
    held = [(id, row["chars"]) for id, row in dataset if id["split"] == "test"]
    sums = defaultdict(Counter)
    edits = defaultdict(Counter)
    match = Counter()
    trusted = Counter()
    for (stamp, chars), item, old, new in zip(held, signed, ctrl, obs, strict=True):
        assert (
            stamp["source"] == item["source"] == old["source"] == new["source"]
            and item["group"] == stamp["group"]
        )
        links = direct.aligned(chars, old["rect"], item["links"])
        parent = old["arms"][original["arm"]]
        adapted = new["arms"]["trained"]
        disjoint = new["arms"]["previous_offset"]
        for branch in (parent, adapted, disjoint):
            direct.reproduce(branch, bank)
        for key, which in dict(
            archive=old["arms"]["archived"],
            fixed=parent,
            fixed_selective=parent,
            previous_offset=disjoint,
            trained=adapted,
            selective=adapted,
        ).items():
            keep = which["mask"] if key.endswith("selective") else [True] * len(new["central"])
            values = direct.reading(chars, which["text"], keep, links)
            for i, cell in enumerate(chars):
                v = cell["text"] or ""
                if len(v) != 1:
                    continue
                j = links.get(i)
                ok = j is not None and keep[j] and which["text"][j] == v
                high = ord(v) > 65535
                tags = ["real" if v in impressions else "type_only" if v in fonts else "not_drawn"]
                tags.append("optimized" if (v in impressions or v in fonts) else "no_gradient")
                if high:
                    tags += ["high_" + x for x in tags]
                    if v not in prev:
                        tags.append("high_novel")
                    if v not in bank:
                        tags.append("high_absent")
                if j is not None and new["central"][j] in hashes:
                    tags.append("crop_shared")
                for tag in tags:
                    values[tag] += 1
                    values[tag + "_right"] += int(ok)
            assert all(int(item["arms"][key].get(k, 0)) == v for k, v in values.items())
            edits[key, stamp["group"]].update(values)
            sums[key].update(values)
        for i, j in links.items():
            c = chars[i]["text"] or ""
            before = parent["text"][j] == c
            after = adapted["text"][j] == c
            change = (
                "gained" if after and not before else "lost" if before and not after else "unchanged"
            )
            match["all_" + change] += 1
            if len(c) == 1 and ord(c) > 65535:
                match["high_" + change] += 1
                if c not in prev:
                    match["high_novel_" + change] += 1
                if c not in impressions and c not in fonts:
                    match["high_no_gradient_" + change] += 1
            trusted["overlap"] += int(new["central"][j] in hashes)
    for k, v in match.items():
        if "unchanged" not in k:
            assert v == r["transition"].get(k, 0)
    order = sorted(r["groups"])
    losses = {}
    for k, fields in sums.items():
        for field, val in fields.items():
            assert val == r["totals"][k].get(field, 0)
        losses[k] = np.asarray([edits[k, g]["edit"] / edits[k, g]["reference"] for g in order])
        assert abs(losses[k].mean() - r["mean_error"][k]) < 1.0e-12
    indices = np.random.default_rng(848118).integers(4, size=40000)
    for k, v in losses.items():
        d = losses["fixed"] - v
        np.testing.assert_allclose(
            np.quantile(d[indices].reshape(10000, 4).mean(1), [0.025, 0.975]),
            r["paired"][k]["bounds"],
            rtol=0,
            atol=1e-12,
        )
    wins = losses["trained"] < losses["fixed"]
    override = losses["trained"] < losses["archive"]
    positive = bool(
        wins.sum() >= 3
        and override.sum() >= 3
        and (losses["trained"].mean() < min(losses["fixed"].mean(), losses["archive"].mean()))
        and sums["trained"]["high_right"] >= 1206
        and sums["trained"]["high_right"] > sums["fixed"]["high_right"]
    )
    b = sums["selective"]
    auto = (
        positive
        and b["high_right"] >= 0.9 * b["high_named"]
        and b["all_right"] >= 0.9 * b["assigned"]
        and 2 * b["high_right"] >= sums["trained"]["high_right"]
    )
    assert positive == r["decision"]["prefer"] and bool(auto) == r["decision"]["automatic"]
    write(
        REPLAY,
        dict(
            result=pin,
            source=freeze,
            script=sha(__file__),
            pages=len(held),
            transitions=match,
            overlaps=trusted["overlap"],
            verified=dict(bootstrap=len(losses), methods=sorted(losses), books=len(order)),
            prefer=positive,
            automatic=bool(auto),
            cost=receipt(group, start),
        ),
    )
    print(sha(REPLAY), positive, auto, flush=True)


if __name__ == "__main__":
    recount(*sys.argv[1:])
