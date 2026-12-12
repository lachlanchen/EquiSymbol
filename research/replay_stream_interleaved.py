"""Reassemble glyph messages from a signed action ledger. Verify the deployed CPU writer."""

from __future__ import annotations
import time
import resource
import sys
from pathlib import Path
from collections import defaultdict, Counter
from hashlib import sha256
import numpy as np
import cv2
import torch

from radial.stream_codec import START, END, V, PICTURE, USER, ASSISTANT
from radial.stream_exchange import dumps, loads
from radial.stream_folio import Folio
from radial.stream_mixed_writer import Writer, Model, AGENT
from radial.stream_local_words import prepare
from research.grade_stream_interleaved import (
    keyed,
    images,
    requests,
    read,
    write,
    sha,
    path,
    load_rows,
    ROWS,
    KEY,
    RESULT,
    PUBLIC,
)

CERT = PUBLIC / "cpu.json"


def ink(joint, ids, cells):
    parts = []
    buf = bytearray()

    def drain():
        if buf:
            parts.extend(joint.alphabet.spelling.render(bytes(buf)).cells)
            buf.clear()

    for t in ids:
        if 0 <= t < END:
            buf.extend(joint.alphabet.words[t])
        elif V <= t < V + len(cells):
            drain()
            parts.append(cells[t - V].anonymous())
        else:
            raise ValueError("unexpected tag or invalid object")
    drain()
    return Folio(tuple(parts))


def recover_input(joint, prompt, glyphs):
    ids = prompt["visual"]
    mid = ids.index(END)
    if ids[:2] != [START, PICTURE] or ids[mid + 1] != USER or ids[-2:] != [END, ASSISTANT]:
        raise ValueError("Visual question header missing")
    bank = [glyphs[j] for j in prompt["objects"]]
    frames = [ink(joint, u, bank) for u in (ids[2:mid], ids[mid + 2 : -2])]
    if [q.fingerprint for q in frames] != prompt["surfaces"]:
        raise ValueError("Page or question differs from source")
    return frames


def verify_control(pin, score):
    h, panel = keyed(pin)
    if sha(RESULT) != score:
        raise ValueError("Need released grade")
    record = read(RESULT)
    if record["predictions"] != pin:
        raise ValueError("unlinked score")
    pictures = images(panel)
    cases = requests(panel, pictures)
    status = load_rows(ROWS, record["rows"])
    free = load_rows(path("visual"), h["outputs"]["visual"]["sha256"])
    targets = load_rows(KEY, panel["private"])
    cohort = []
    allitems = zip(cases, free, targets, status, strict=True)
    for i, (q, r, t, metrics) in enumerate(allitems):
        if not all(v["id"] == i for v in (q, r, t, metrics)):
            raise ValueError("Roster")
        if metrics["scores"]["visual"]["ids"] != r["actions"]:
            raise ValueError("reply changed")
        cohort.append((q, r, t, metrics))
    return record, pictures, cohort


def replay(pin, score, base, adapter):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    start = time.monotonic()
    if CERT.exists():
        raise FileExistsError(CERT)
    record, pictures, cases = verify_control(pin, score)
    agent, card = Model.load(Path(AGENT), expected=base, books=True, with_shelf=False)
    try:
        writer = Writer.attach(agent, card, adapter)
        joint = agent.joint
        launch = time.monotonic() - start
        stats = defaultdict(Counter)
        seen = set()
        records = []
        occ = 0
        hand = defaultdict(list)
        for i, (q, r, t, metrics) in enumerate(cases):
            variant = t["variant"]
            name = t["task"] + "." + (variant[:-1] if t["task"] == "reading" else variant)
            bucket = stats[name]
            objects = q["objects"]
            actions = r["actions"]
            done = actions[-1] == END
            if done != (r["stop"] == "eos") or (not done and len(actions) != 48):
                raise ValueError("Invalid termination")
            seq = actions[:-1] if done else actions
            bank = [pictures[v] for v in objects]
            check = ink(joint, seq, bank)
            if check.fingerprint != metrics["scores"]["visual"]["surface"]:
                raise ValueError("Returned ink changed")
            original = ink(joint, t["visual"][:-1], bank)
            if t["visual"][-1] != END or original.fingerprint != t["expected"]:
                raise ValueError("Target pixels")
            ok = done and check.fingerprint == original.fingerprint
            if ok != metrics["scores"]["visual"]["whole"]:
                raise ValueError("Score drift")
            bucket.update(rows=1, correct=int(ok), stop=int(done))
            occ += sum(id >= V for id in seq)
            if name == "hand.different":
                d = int(ok) - int(metrics["nearest"])
                hand[t["cluster"]].append(d)
            key = t["task"], variant, t["language"]
            if key in seen:
                continue
            seen.add(key)
            frames = recover_input(joint, q, pictures)
            wires = [dumps(joint.encode(f)) for f in frames]
            loaded = [loads(b, joint) for b in wires]
            if list(prepare(joint, *loaded).bind(joint).prompt) != q["visual"]:
                raise ValueError("Mismatch at model input")
            before = time.monotonic()
            a = writer(*loaded, limit=48)
            seconds = time.monotonic() - before
            output = dumps(joint.encode(a.visual))
            if a.visual.fingerprint != joint.read(loads(output, joint)).cells.fingerprint:
                raise ValueError("Transport changed output")
            for p, k in zip(
                [z for z in a.visual.cells if z.digest in {y.digest for y in bank}],
                a.result.addresses,
                strict=True,
            ):
                if (p.width, p.height, p.rgba) != (bank[k].width, bank[k].height, bank[k].rgba):
                    raise ValueError("Pixel drift")
            records.append(
                dict(
                    condition=key,
                    index=i,
                    input=[sha256(b).hexdigest() for b in wires],
                    seconds=seconds,
                    actions=list(a.result.actions) == actions,
                    output=a.visual.fingerprint == check.fingerprint,
                    stop=a.result.stop == r["stop"],
                    valid=bool(a.result.valid_utf8),
                    drawings=len(a.result.addresses),
                )
            )
        for bucket, v in stats.items():
            h = record["scores"]["all"][bucket]["arms"]["visual"]
            if (v["rows"], v["correct"], v["stop"]) != (h["total"], h["whole"], h["stopped"]):
                raise ValueError("Summary")
        if occ != record["images_recovered"]["visual"]:
            raise ValueError("Returned drawing count")
        dy = np.array([sum(h) for g, h in sorted(hand.items())])
        dx = np.array([len(h) for g, h in sorted(hand.items())])
        rng = np.random.default_rng(np.random.PCG64(744104))
        z = rng.integers(0, len(dx), (10000, len(dx)))
        diff = dy[z].sum(1) / dx[z].sum(1)
        write(
            CERT,
            dict(
                base=base,
                adapter=adapter,
                release=pin,
                proposal=score,
                source=sha(__file__),
                labels="first row per language, task and intervention",
                cases=len(cases),
                drawings=occ,
                summary=stats,
                nearest_diagnostic=dict(
                    clusters=len(dx),
                    observed=float(dy.sum() / dx.sum()),
                    interval=np.quantile(diff, [0.025, 0.975]).tolist(),
                ),
                cpu_records=records,
                matched=sum(r["actions"] and r["output"] and r["stop"] for r in records),
                launch_seconds=launch,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
        )
        print("verified", sha(CERT), len(cases), len(records), occ, read(CERT)["matched"])
    finally:
        agent.close()


if __name__ == "__main__":
    replay(*sys.argv[1:])
