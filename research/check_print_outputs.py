"""Verify the mixed-print outcome from the outputs, independent of the grade tables."""

from __future__ import annotations
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path
import gzip
import json
import math
import os
from statistics import median
from tempfile import TemporaryDirectory
import subprocess
import sys
from time import perf_counter
from io import BytesIO
from zipfile import ZipFile
from PIL import Image
import numpy as np
from radial import form_ink as ink
from radial.form_material import read, sha, ROOT
from radial.stream_ink_sheet import sheet, unpack
from radial.stream_folio import Folio, Glyph
from radial.trace_print import PrintReader, FOLDER
from research.prepare_visual_faces import save
from research.read_visual_faces import PRIVATE_DIR, FREEZE, RESERVATION, RESERVE, PRIVATE
from research.form_catalogues import Books

RESULT = "8ed7052c4f499672c2a61fa0159b54ba4f7e407fa941daa7c7948e723e106e0f"
CHECK = "fb1cd208f65b939d8994999979d401949ab3adcb59ee1a9878052bb3f34616ef"
ARMS = ("raw", "lookup", "whole")
OUT = FOLDER / "recount.json"


def recalc(results):
    """Use only the frozen choices, stored glyphs and the original directory."""
    manifest = json.loads(read(FREEZE, results["freeze"]))
    materials = json.loads(read(RESERVE, RESERVATION))
    tests = {d["id"]: d for d in json.loads(read(PRIVATE, materials["source"]))}
    book = Books(materials, archive=False)
    entire = {}
    for i, p in enumerate(book.pages):
        for token in [p["head"], *p.get("aliases", [])]:
            entire[token] = i
    board = book.page(False, "serif", "original")
    keys = [ink.as_glyph(k).digest for k in board.keys]
    first = [0, 0]
    tally = defaultdict(lambda: {m: Counter() for m in ARMS})
    views = Counter()
    dist = defaultdict(lambda: defaultdict(lambda: Counter()))
    wins = Counter()
    losses = Counter()

    @lru_cache(None)
    def tile(asset):
        return ink.addressed_picture(book.images.bytes(asset)).digest

    @lru_cache(None)
    def cell(ch, alternate):
        return ink.as_glyph(ink.print_cell(ch, int(alternate))).digest

    def wordmark(uid, view, at):
        trial = tests[uid]
        second = {
            "primary": False,
            "sans": True,
            "alternating": at % 2 == 0,
            "subject": at == trial["at"],
        }[view]
        return cell(trial["question"][at], second)

    def glyphs(h, index, slots):
        v = [h]
        if index is not None:
            for j in slots:
                v.append(keys[j])
                pic = board.rows[index][j]
                if pic:
                    v.append(tile(pic))
        return v

    seen = set()
    pixels = set()
    prior = read(PRIVATE_DIR / "cells.zip", manifest["files"]["cells.zip"])
    with ZipFile(BytesIO(prior)) as z:
        for key in z.namelist():
            with Image.open(BytesIO(z.read(key))) as im:
                digest = Glyph.from_image(im).digest
                assert digest + ".png" == key
                pixels.add(digest)
    data = read(PRIVATE_DIR / "predictions.jsonl.gz", manifest["files"]["predictions.jsonl.gz"])
    grade = read(FOLDER / "decisions.jsonl.gz", results["decisions"])
    with gzip.open(BytesIO(data)) as a, gzip.open(BytesIO(grade)) as b:
        for raw, row in zip(map(json.loads, a), map(json.loads, b), strict=True):
            uid, view = row["id"], row["view"]
            item = tests[uid]
            at = item["at"]
            truth = entire.get(item["question"][at])
            assert (truth is None) == (item["split"] == "absent")
            assert (raw["id"], raw["view"]) == (uid, view)
            assert all(item[k] == row[k] for k in ("split", "lang", "rank"))
            assert (uid, view) not in seen
            seen.add((uid, view))
            k = "/".join([view, item["split"], item["lang"]])
            views[k] += 1
            available = truth is not None
            if available:
                target = glyphs(wordmark(uid, view, at), truth, item["request"])
            for m in ARMS:
                d = raw["answers"][m]
                candidate = d["position"]
                p = d["page"]
                pos = at == candidate
                current = glyphs(wordmark(uid, view, candidate), p, d["slots"])
                assert current == d["cells"] and set(current) <= pixels
                first[0] += 1
                first[1] += len(current)
                result = dict(position=pos, stop=d["stop"], served=p is not None)
                if available:
                    result.update(
                        heading=p == truth,
                        plan=d["slots"] == item["request"],
                        delivery=current == target,
                    )
                    result["whole"] = all(result.values())
                assert row[m] == result
                tally[k][m].update(result)
            if item["split"] == "page" and item["lang"] in ("zh", "en"):
                for m in ARMS[:2]:
                    sign = int(row["whole"]["whole"]) - row[m]["whole"]
                    dist[k, m][item["rank"]]["n"] += 1
                    dist[k, m][item["rank"]]["sum"] += sign
                    wins[k, m] += int(sign > 0)
                    losses[k, m] += int(sign < 0)
    assert (len(seen), len(pixels), first[0]) == (
        results["cases"],
        results["images"],
        results["outcomes"],
    )
    assert set(views) == set(results["comparison"])
    for k, n in views.items():
        assert (
            n == results["comparison"][k]["n"]
            and {m: dict(v) for m, v in tally[k].items()} == results["comparison"][k]["methods"]
        )
    # Recompute with integer gains. Form each resample histogram before taking its dot product.
    rng = np.random.Generator(np.random.PCG64(813481))
    w = np.stack([np.bincount(rng.integers(256, size=256), minlength=256) for _ in range(10000)])
    err = 0.0
    for (k, m), group in dist.items():
        z = results["comparison"][k]["gain"][m]
        assert len(group) == 256 and all(g["n"] == 5 for g in group.values())
        gains = np.array([group[j]["sum"] for j in sorted(group)])
        assert wins[k, m] == z["wins"] and losses[k, m] == z["losses"]
        assert math.isclose(gains.sum() / 1280, z["delta"], abs_tol=1e-14)
        sample = np.sort(w @ gains)
        lo = (0.025 * sample[249] + 0.975 * sample[250]) / 1280
        hi = (0.975 * sample[9749] + 0.025 * sample[9750]) / 1280
        err = max(err, abs(lo - z["ci"][0]), abs(hi - z["ci"][1]))
    assert len(dist) == 16 and err < 1e-13
    return dict(
        atlas=len(book.pages),
        physical=len(pixels),
        rows=len(seen),
        conditions=first[0],
        glyphs=first[1],
        slices=len(views),
        intervals=len(dist),
        max_error=err,
    )


def panel():
    # Fixed order, before seeing outcomes. Smoke tests of text, two anonymous routes
    # and a transported answer replay the browser questions without any labels.
    t0 = perf_counter()
    atlas = PrintReader.load()
    restore = perf_counter() - t0
    cmd = ["Show 水 in seal script, then bronze.", "先看「水」的小篆，再看金文。"]

    def make(s, k):
        return Folio(tuple(ink.as_glyph(ink.print_cell(c, k)) for c in s))

    ss = make(cmd[0], 1)
    check = json.loads(read(FOLDER / "portable/check.json", CHECK))["checks"]
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        a = folder / "question.html"
        a.write_bytes(sheet(ss))
        b = folder / "question.png"
        b.write_bytes(ss.framed())
        calls = []
        cases = [
            ("typed", ["--text", cmd[0]], "enserif"),
            ("chinese", ["--text", cmd[1]], "zhserif"),
            ("anonymous", ["--sheet", str(a)], "ensans"),
            ("framed", ["--image", str(b)], "ensans"),
            ("wire", ["--sheet", str(a), "--packet", str(folder / "anonymous/address.bin")], "ensans"),
            ("tokens", ["--tokens", json.dumps(list(atlas.edition.codec.encode(cmd[1])))], "zhserif"),
            ("again", ["--image", str(folder / "typed/glyphs.png")], None),
        ]
        for k, args, label in cases:
            t0 = perf_counter()
            dst = folder / k
            run = subprocess.run(
                [sys.executable, "-m", "radial.trace_print", *args, "--out", str(dst)],
                check=True,
                capture_output=True,
                timeout=60,
            )
            sec = perf_counter() - t0
            z = json.loads(run.stdout)
            details = json.loads((dst / "selection.json").read_bytes())
            assert all(details[i] == v for i, v in z.items())
            for key, value in details["files"].items():
                read(dst / key, value)
            before = unpack((dst / "ask.html").read_bytes())
            after = unpack((dst / "glyphs.html").read_bytes())
            wire = (dst / "address.bin").read_bytes()
            assert (
                after == Folio.read((dst / "glyphs.png").read_bytes())
                and before.cells[details["position"]] == after.cells[0]
            )
            for packet in (None, wire):
                y = atlas.deliver(before, packet=packet)
                assert y.reply == after and y.packet == wire
            if label is not None:
                row = check[label]
                assert (before.fingerprint, after.fingerprint, wire.hex()) == (
                    row["question"],
                    row["output"],
                    row["wire"],
                )
            else:
                assert before.fingerprint == check["enserif"]["output"]
            calls.append(
                dict(
                    kind=k,
                    seconds=sec,
                    check=label,
                    source=before.fingerprint,
                    product=after.fingerprint,
                    wire=sha(wire),
                    direct_and_received=True,
                    files=z["files"],
                )
            )
    return atlas, restore, calls


def clock(atlas):
    from research.read_visual_faces import sources, present

    pages = sorted(
        (d for d in sources() if d["split"] == "page" and d["lang"] in ("en", "zh")),
        key=lambda d: d["id"],
    )
    chosen = [r for lang in ("en", "zh") for r in [x for x in pages if x["lang"] == lang][:8]]
    trials = [present(r, "sans").strip_labels() for r in chosen]
    scale = sum(map(len, trials))
    values = []
    for i in range(6):
        elapsed = {}
        for key in (
            ("look", "plain", "probe", "whole", "full")
            if i % 2
            else ("full", "whole", "probe", "plain", "look")
        ):
            t0 = perf_counter()
            if key == "plain":
                rows = [atlas.choose([q], "raw")[0] for q in trials]
            elif key == "look":
                rows = [atlas.choose([q], "lookup")[0] for q in trials]
            elif key == "whole":
                same = [atlas.choose([q])[0] for q in trials]
            elif key == "full":
                out = [atlas.deliver(q) for q in trials]
            else:
                observed = [atlas.faces.observe(q) for q in trials]
            elapsed[key] = perf_counter() - t0
        assert len(rows) == len(same) == len(out) == len(observed) == 16
        for q, x, y in zip(trials, same, out, strict=True):
            assert y.packet == atlas.edition.channel.encode(x.position, x.addresses)
            assert y.reply.cells[0] == q.cells[x.position]
        if i:
            values.append(elapsed)
    ms = {key: 1000 * median([a[key] for a in values]) / len(trials) for key in elapsed}
    return dict(
        cases=len(trials),
        cells=scale,
        inputs=[q.fingerprint for q in trials],
        sweeps=values,
        ms_each=ms,
        probe_us_cell=1000 * len(trials) * ms["probe"] / scale,
    )


def main():
    if not __debug__ or OUT.exists():
        raise ValueError("Need active assertions and a fresh run")
    usage = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[
        -1
    ].lstrip("/")
    assert len(os.sched_getaffinity(0)) == 1 and (usage / "memory.swap.max").read_text().strip() == "0"
    assert int((usage / "memory.max").read_text()) <= 5 * 1024**3
    start = perf_counter()
    score = json.loads(read(FOLDER / "result.json", RESULT))
    counts = recalc(score)
    print(counts, flush=True)
    if sys.argv[1:] == ["--recount"]:
        return
    import torch

    torch.set_num_threads(1)
    atlas, elapsed, runs = panel()
    timing = clock(atlas)
    result = dict(
        score=RESULT,
        check=CHECK,
        script=sha(Path(__file__).read_bytes()),
        runtime={
            key: sha((ROOT / key).read_bytes())
            for key in [
                "radial/trace_print.py",
                "radial/visual_faces.py",
                "radial/trace_forms.py",
                "radial/form_reader.py",
            ]
        },
        recount=counts,
        restore_s=elapsed,
        cli=runs,
        timing=timing,
        cpu=list(os.sched_getaffinity(0)),
        torch=str(torch.__version__),
        seconds=perf_counter() - start,
        peak=int((usage / "memory.peak").read_text()),
        swap=int((usage / "memory.swap.peak").read_text()),
    )
    assert result["swap"] == 0 and result["seconds"] < 3600
    save(OUT, result)
    print(sha(OUT.read_bytes()), timing["ms_each"], result["seconds"], flush=True)


if __name__ == "__main__":
    main()
