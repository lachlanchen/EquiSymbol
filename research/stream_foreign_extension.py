"""Recover all 49 query categories without rerunning the first 128 groups."""

from __future__ import annotations
import sys
from collections import Counter
import time
import torch
import cv2
from research import emit_stream_foreign as original
from research.grade_stream_foreign import auth
from research.stream_legend import sha, read, write
from research.stream_interleaved_panel import KEY
from research.stream_exam_kit import load_rows, save_rows
from research.stream_foreign_panel import choose, STUDY

PUBLIC = original.PUBLIC / "complete"
FOLDER = original.FOLD / "complete"
REQUESTS = FOLDER / "requests.json"
PLAN = original.PUBLIC / "extension.md"
ROSTER = PUBLIC / "panel.json"
FREEZE = PUBLIC / "freeze.json"


def split(rows, first):
    seen = set(first)
    bins = {}
    groups = {}
    old = []
    novel = []
    for n, r in enumerate(rows):
        if r["id"] != n:
            raise ValueError("Panel order")
        if r["task"] != "hand":
            continue
        prior = n in seen
        (old if prior else novel).append(n)
        v = (r["cluster"], prior, r["language"])
        if groups.setdefault(r["group"], v) != v:
            raise ValueError("Split group")
        bins.setdefault(r["group"], []).append(r["variant"])
    if any(tuple(g) != STUDY["hand"] for g in bins.values()):
        raise ValueError("Incomplete intervention")
    identities = Counter(v[0] for v in groups.values())
    if (len(old), len(novel), len(groups), len(identities), set(identities.values())) != (
        512,
        3408,
        980,
        49,
        {20},
    ):
        raise ValueError("Coverage")
    return old, novel


def prepare(panel):
    if ROSTER.exists() or REQUESTS.exists():
        raise FileExistsError(ROSTER)
    q, bundle, original_rows = original.verify(panel)
    keys = list(load_rows(KEY, bundle["private"]))
    indices, counts = choose(keys)
    if indices != original_rows or counts != q["counts"]:
        raise ValueError("Changed first study")
    known, remaining = split(keys, indices)
    write(REQUESTS, dict(reuse=known, extend=remaining))
    write(
        ROSTER,
        dict(
            panel=panel,
            inputs=bundle["inputs"],
            ids=sha(REQUESTS),
            plan=sha(PLAN),
            earlier=len(known),
            extra=len(remaining),
            limit=original.LIMIT,
            source=sha(__file__),
        ),
    )
    print("reserved", sha(ROSTER), len(known), len(remaining))


def sources(pin):
    if not pin or sha(ROSTER) != pin:
        raise ValueError("Roster missing")
    h = read(ROSTER)
    if h["plan"] != sha(PLAN) or h["ids"] != sha(REQUESTS) or h["source"] != sha(__file__):
        raise ValueError("Plan drift")
    q, panel, first = original.verify(h["panel"])
    if h["inputs"] != panel["inputs"] or h["limit"] != original.LIMIT:
        raise ValueError("Inputs changed")
    ix = read(REQUESTS)
    if (
        not set(ix["reuse"]) <= set(first)
        or set(first) & set(ix["extend"])
        or len(set(ix["extend"])) != 3408
    ):
        raise ValueError("Overlap")
    return q, panel, ix


def outfile(name):
    if name not in original.CONDITIONS:
        raise ValueError("unknown condition")
    return FOLDER / (name + ".jsonl.gz")


def results(arm):
    if arm not in original.FAMILY:
        raise ValueError("unknown fit")
    return PUBLIC / (arm + ".json")


@torch.inference_mode()
def emit(arm, pin, reference):
    if results(arm).exists() or any(outfile(k).exists() for k in original.FAMILY[arm]):
        raise FileExistsError(arm)
    start = time.perf_counter()
    cv2.setNumThreads(1)
    original.gpu()
    h = auth(reference)[0]
    if h["panel"] != read(ROSTER)["panel"]:
        raise ValueError("Unexpected first panel")
    q, panel, ix = sources(pin)
    glyphs, rows = original.raw_input(panel, ix["extend"])
    native, partner = original.lexicons()
    prompts = original.make_requests(native, partner, rows, arm == "handles")
    binding = original.producers()
    net = original.frozen()
    body = net.model.language_model
    stroke = original.load_reader(q["atlas"], "cuda")
    reader, rec = original.resume_reader(arm, q["training"][arm], body, "cuda")
    model = original.Decoder(body, reader)
    torch.cuda.synchronize()
    optical = time.perf_counter()
    vectors, report = original.embed(net, stroke, glyphs, rows)
    torch.cuda.synchronize()
    encoded = time.perf_counter() - optical
    if vectors.size(1) != rec["base"]["width"] or not report["zero_missing"]:
        raise ValueError("invalid embedding")
    files = {}
    counts = {}
    for mode in original.FAMILY[arm]:
        answers, stats = original.generate(mode, prompts, model, vectors, partner, rows)
        files[mode] = save_rows(outfile(mode), answers)
        counts[mode] = stats
        print("written", mode, stats, flush=True)
    cost = original.resources(start)
    if (
        cost["swap"]
        or cost["wall_seconds"] > 7200
        or cost["allocated"] > original.MEMORY
        or original.producers() != binding
    ):
        raise RuntimeError("stage bounds")
    write(
        results(arm),
        dict(
            arm=arm,
            cohort=pin,
            first=reference,
            bindings=binding,
            counts=counts,
            files=files,
            frozen=rec["base"],
            observation=report,
            resources=cost,
            vision_seconds=encoded,
        ),
    )
    print("complete", sha(results(arm)), flush=True)


def validate(pin, reference, direct, handles):
    out = {}
    shapes = []
    for arm, seal in zip(original.FAMILY, (direct, handles), strict=True):
        if not seal or sha(results(arm)) != seal:
            raise ValueError("Expected both verified runs")
        d = read(results(arm))
        if (
            d["arm"] != arm
            or d["cohort"] != pin
            or d["first"] != reference
            or d["bindings"] != original.producers()
            or set(d["files"]) != set(original.FAMILY[arm])
        ):
            raise ValueError("run mismatch")
        if any(
            d["counts"][k]["requests"] != 3408 or sha(outfile(k)) != s for k, s in d["files"].items()
        ):
            raise ValueError("trial drift")
        shapes.append((d["observation"], d["frozen"]))
        out.update(d["files"])
    if shapes[0] != shapes[1]:
        raise ValueError("mismatched observation")
    sources(pin)
    if auth(reference)[0]["panel"] != read(ROSTER)["panel"]:
        raise ValueError("first panel mismatch")
    return dict(
        files=out, cohort=pin, first=reference, direct=direct, handles=handles, source=sha(__file__)
    )


def close(*pins):
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    write(FREEZE, validate(*pins))
    print("frozen", sha(FREEZE))


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "close":
        close(*args)
    elif mode == "reserve":
        prepare(*args)
    else:
        emit(mode, *args)
