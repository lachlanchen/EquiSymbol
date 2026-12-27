"""Replay pointers, all CTC marginals and all title-conditioned grades from picture bytes."""

from itertools import product
import math
from statistics import median
import sys
import cv2
import numpy as np
import torch
from radial.stream_folio import Glyph
from equisymbol import quote_visually
from equisymbol.visual_dialogue import ink, reading
from research.named_drawings.audit import lattice
from . import study as s
from .study import c


@torch.inference_mode()
def replay(model, alpha, image, log):
    plane = s.m.unroll(image)
    frame, loc = model.net(torch.as_tensor(plane.ink).unsqueeze(0))
    codes, v, tail = lattice(frame[0].double().softmax(-1).numpy())
    seq = log["order"]
    assert [model.keys[i - 1] for i in codes] == seq["captions"]
    diffs = [abs(v - seq["mass"]), abs(seq["left_out"] - tail)]
    z = loc[0].double().numpy()
    weights = [math.exp(x - z[:, 0].max()) for x in z[:, 0]]
    q = [p / math.fsum(weights) for p in weights]
    addresses = sorted(range(len(q)), key=lambda i: -q[i])
    pooled = {}
    decision = None
    gap = 1.0
    for n, a in enumerate(log["points"]):
        j = addresses[n]
        assert not decision and a["frame"] == j and n < 4
        diffs.append(abs(q[j] - a["weight"]))
        x = 8 * j + 4 + 8 * z[j, 1]
        y = 16 + 8 * z[j, 2]
        assert (x, y) == (a["strip_x"], a["strip_y"])
        pos = plane.focus(x, y)
        if pos is None:
            assert a["location"] is None
            continue
        h = alpha.read(plane.frame, *pos).title
        assert h == a["location"]["title"]
        if h is None:
            continue
        pooled[h] = pooled.get(h, 0.0) + q[j]
        margin = pooled[h] + v - 1.5
        gap = min(gap, abs(margin))
        if margin > 1e-10:
            decision = h
    assert decision == log["title"] and (decision or len(log["points"]) == 4)
    assert log["first"] == (decision if len(log["points"]) == 1 else None)
    diffs.append(abs(max(0.0, max(pooled.values(), default=0) + v - 1) - log["lower"]))
    assert max(diffs) < 1e-10
    return max(diffs), gap


def compare(ids, methods, results, draw):
    for u in methods:
        v = np.asarray(ids["compact"], dtype=int) - np.asarray(ids[u], dtype=int)
        item = results[u]
        assert item["gains"] == sum(v > 0) and item["losses"] == sum(v < 0)
        np.testing.assert_allclose(v.mean(), item["delta"], atol=1e-15, rtol=0)
        values = (draw @ v) / len(v)
        np.testing.assert_allclose(
            np.percentile(values, [2.5, 97.5]), item["interval"], atol=1e-15, rtol=0
        )


def main(pin):
    t, b = s.begin(
        "audit",
        s.R / "audit.py",
        s.path("result"),
        s.prior.R / "audit.py",
        "equisymbol/quote_visually.py",
        s.M / "reader.json",
        s.M / "reader.safetensors",
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    result = s.read("result", pin)
    check = s.read("sealed", result["sealed"])
    d = s.read("reservation", check["reservation"])
    fit = s.read("fit", check["fit"])
    n = len(d["people"])
    assert n == result["families"]
    model = s.m.Reader.load(s.M, pin=fit["package"])
    book = s.atlas.Atlas()
    alpha = quote_visually.names_for(book.entries)
    keys = {k: v for v, k in d["keys"].items()}
    proof = []
    seen = set()
    led = {}
    events = {}
    for arm in ("compact", "original"):
        live = check["arms"][arm]
        led[arm] = {
            r["key"]: r
            for r in c.consume(s.W / arm / "checked.jsonl.gz", live["ledger"])
        }
        assert len(led[arm]) == n * 16
    payloads = 0
    for row in c.consume(s.A / "outcomes.jsonl.gz", result["ledger"]):
        i = row["index"]
        q = d["cases"][i]
        label = (q["lang"], row["side"], q["family"], q["order"])
        assert label not in seen
        seen.add(label)
        h = d["people"][q["family"]]["head"]
        assert h == row["head"]
        tag = f"{i}-{row['side']}"
        photo = ink.photo(
            c.check(s.BANK / (tag + ".png"), q["files"][row["side"]]).read_bytes()
        )
        raw = {}
        for arm in ("compact", "original"):
            record = led[arm][tag]
            path = s.W / arm / tag
            r = c.read(path / "reply.json", record["reply"])
            output = row["predictions"][arm]
            assert record["source"] == q["files"][row["side"]] == row["source"]
            packet = output["packet"]
            if packet:
                cells = reading.opaque(
                    c.check(path / "answer.eqg", packet).read_bytes()
                ).cells
                assert [z.digest for z in cells] == output["cells"] and r[
                    "stop"
                ] == "complete"
                payloads += len(cells)
            else:
                assert not output["cells"] and r["stop"] == "abstain"
            head = (r.get("sheet") or {}).get("title")
            assert head == record["head"]
            seq = record["sequence"]
            raw[arm] = (head, seq)
            if arm == "compact":
                assert r["focus"] == record["focus"]
                proof.append(replay(model, alpha, photo, r["focus"]))
        a, pa = raw["compact"]
        z, pz = raw["original"]
        first = led["compact"][tag]["focus"]["first"]
        variants = dict(
            compact=(a, pa),
            original=(z, pz),
            single=(first, pa),
            old_list=(a, pz),
            old_title=(z, pa),
            supplied=(h, pa),
            supplied_old=(h, pz),
        )
        flags = {}
        for k, (title, seq) in variants.items():
            pred = row["predictions"][k]
            assert title == pred["head"]
            which = [keys[x] for x in seq["captions"]]
            entry = book.entries.get(title)
            bank = {p["stage"]: p for p in entry.pictures} if entry else {}
            pics = []
            if entry and seq["confident"] and all(u in bank for u in which):
                pics = [
                    Glyph.from_image(ink.photo(book.picture(bank[u]))).digest
                    for u in which
                ]
            assert pics == pred["cells"]
            approved = title == h and which == q["fields"] and seq["confident"]
            if q["order"] == "absent":
                approved = bool(
                    approved and not pics and pred["status"] == "unavailable"
                )
            else:
                approved = bool(
                    approved and len(pics) == 2 and pred["status"] == "complete"
                )
            assert approved == pred["hit"]
            flags[k] = (approved, bool(pics), title == h, which == q["fields"])
        events[label] = flags
    assert len(seen) == 16 * n == len(proof)
    indices = np.random.Generator(np.random.PCG64(20261228)).integers(0, n, (10000, n))
    draw = np.stack([np.bincount(a, minlength=n) for a in indices])
    winners = {}
    checks = []
    for lang in ("en", "zh"):
        x = result["performance"][lang]
        passes = {}
        for side in ("standard", "serif"):
            dst = x["views"][side]
            ids = {}
            for k in variants:
                a = [
                    events[(lang, side, i, j)][k]
                    for i, j in product(range(n), ("first", "second"))
                ]
                negative = [events[(lang, side, i, "absent")][k] for i in range(n)]
                ids[k] = [a[2 * i][0] and a[2 * i + 1][0] for i in range(n)]
                assert dst["scores"][k] == dict(
                    hits=sum(v[0] for v in a),
                    closed=sum(v[1] for v in a),
                    opened=sum(v[2] for v in a),
                    order=sum(v[3] for v in a),
                    both=sum(ids[k]),
                    refused_correct=sum(v[0] for v in negative),
                    false_return=sum(v[1] for v in negative),
                )
            compare(ids, set(variants) - {"compact"}, dst["contrasts"], draw)
            checks.extend(
                [
                    sum(ids["compact"]) / n >= 0.75,
                    dst["scores"]["compact"]["false_return"] / n <= 0.05,
                ]
            )
            if side == "standard":
                checks.append(dst["contrasts"]["original"]["interval"][0] > 0)
            passes[side] = ids
        for k in variants:
            assert x["all_four"][k] == sum(
                u and v
                for u, v in zip(passes["standard"][k], passes["serif"][k], strict=True)
            )
        winners[lang] = x["all_four"]
    for k in led:
        assert (
            median([r["seconds"] for r in list(led[k].values())[1:]])
            == result["timings"][k]["warm"]
        )
    assert result["passed"] == all(
        [*checks, result["checks"]["complete_rotation"], result["checks"]["blank"]]
    )
    s.publish(
        "audit",
        t,
        b,
        result=pin,
        questions=len(seen),
        views=len(proof),
        payloads=payloads,
        max_error=max(x[0] for x in proof),
        smallest_gap=min(x[1] for x in proof),
        all_four=winners,
        intervals=24,
        passed=result["passed"],
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
