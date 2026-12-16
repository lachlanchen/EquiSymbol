"""Private optical stage on original training scans. No document-reading validation answers."""

from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json
import os
import sys
from time import perf_counter

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein
import torch

from equisymbol import scan_pixels as px, scan_vision as v
from research.stream_legend import read, sha, write
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_foreign_features import resources
from research.glyph_law.inputs import bounds
from . import archives as a, projection as p, optics as o


PLAN = "d72b1733f0f72284d25874a92b9f5cd34b67156930841d3321f280419f40b78f"
ARCHIVE = a.PRIVATE / "optical.jsonl.gz"
TRIAL = a.PRIVATE / "optical-crops.jsonl.gz"
OUT = a.PUBLIC / "alignment.json"
FIELDS = ("boxes", "lines", "scores", "runs", "probabilities")


def binding(projection, locate, camera):
    if not __debug__ or sha(a.PUBLIC / "alignment.md") != PLAN:
        raise ValueError("Geometry rules changed")
    return dict(plan=PLAN, code=sha(Path(__file__)), projection=projection, locate=locate, camera=camera)


def arrays(words):
    return {name: getattr(words, name).tolist() for name in FIELDS}


def restore(raw):
    return v.Words(
        np.asarray(raw["boxes"], np.int32).reshape(-1, 4),
        np.asarray(raw["lines"], np.int32),
        np.asarray(raw["scores"], np.float32),
        np.asarray(raw["runs"], np.int32).reshape(-1, 4),
        np.asarray(raw["probabilities"], np.float32),
    )


def line(record):
    return json.dumps(record, allow_nan=False, separators=(",", ":")).encode() + b"\n"


def stored():
    with gzip.open(ARCHIVE, "rb") as predictions:
        for address, raw in zip(p.order(), predictions, strict=True):
            row = json.loads(raw)
            if address != row["image"]:
                raise ValueError("Original image changed")
            yield address, restore(row["output"]), row["failure"]


def verify(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Unverified optical evidence")
    doc = read(OUT)
    b = doc["binding"]
    if (
        not doc["complete"]
        or binding(b["projection"], b["locate"], b["camera"]) != b
        or sha(ARCHIVE) != doc["optical"]
        or sha(TRIAL) != doc["supplied"]
    ):
        raise ValueError("Missing measurements")
    return doc


def readback(ids):
    """An identity diagnostic against the enrolled alphabet, not the model's optional spelling."""
    return "".join(px.ALPHABET[v - 1] for v in ids)


def strings(words):
    return [readback(words.at(i)[:, 3]) for i in range(len(words.boxes))]


def overlaps(guess, truth):
    f = guess.astype(np.float64)
    g = truth.astype(np.float64)
    low = np.maximum(f[:, None, :2], g[None, :, :2])
    high = np.minimum(f[:, None, 2:], g[None, :, 2:])
    intersect = (high - low).clip(min=0).prod(2)
    return intersect / (
        (f[:, 2:] - f[:, :2]).prod(1)[:, None] + (g[:, 2:] - g[:, :2]).prod(1)[None, :] - intersect
    )


def pairs(scan, boxes):
    answer = {}
    if not len(boxes) or not len(scan.boxes):
        return answer
    # Keep at most 256 x N coordinates in memory, even for a poor detector.
    order = np.argsort(-scan.scores, kind="stable")
    claimed = np.zeros(len(boxes), bool)
    for i in range(0, len(order), 256):
        ids = order[i : i + 256]
        for k, row in zip(ids, overlaps(scan.boxes[ids], boxes), strict=True):
            row[claimed] = 0
            j = row.argmax()
            if row[j] >= 0.5:
                answer[int(k)] = int(j)
                claimed[j] = True
    return answer


def compare(left, right):
    return Counter(
        words=1,
        characters=len(left),
        outputs=len(right),
        exact=int(left == right),
        folded=int(left.lower() == right.lower()),
        edits=Levenshtein.distance(left, right),
    )


def page_counts(scan, ref):
    match = pairs(scan, ref["rectangles"])
    target = ref["words"]
    starts = strings(scan)
    out = Counter(pages=1, detected=len(starts), targets=len(target), located=len(match))
    used = set(match.values())
    for i, text in enumerate(starts):
        if i in match:
            out.update(compare(target[match[i]], text))
        else:
            out["edits"] += len(text)
            out["outputs"] += len(text)
    for j, text in enumerate(target):
        if j not in used:
            out["edits"] += len(text)
            out["characters"] += len(text)
    return out


def fraction(k, n):
    return k / n if n else 0.0


def summary(out):
    result = dict(out)
    for k in ("located", "exact", "folded"):
        result[k + "_scores"] = dict(
            precision=fraction(out[k], out["detected"]),
            recall=fraction(out[k], out["targets"]),
            f1=fraction(2 * out[k], out["targets"] + out["detected"]),
        )
    result["edits_per_character"] = fraction(out["edits"], out["characters"])
    return result


def rates(out):
    return dict(
        out,
        case_sensitive=fraction(out["exact"], out["words"]),
        case_insensitive=fraction(out["folded"], out["words"]),
        edits_per_character=fraction(out["edits"], out["characters"]),
    )


def exists(text, rows):
    lower = text.lower()
    joined = "".join(lower.split())
    out = Counter()
    for r in rows:
        alts = [s for s in r["answers"] if s.strip()]
        out["questions"] += 1
        out["verbatim"] += int(any(s in text for s in alts))
        out["lowercase"] += int(any(s.lower() in lower for s in alts))
        out["joined"] += int(any("".join(s.lower().split()) in joined for s in alts))
    return out


def evaluate():
    # The complete training prediction file and the two supplied-crop ledgers already exist.
    references = dict(p.transcripts())
    labels = defaultdict(list)
    for r in p.g.w.source():
        labels[r["docId"]].append(r)
    total = Counter()
    per = {k: Counter() for k in ("initial", "adapted")}
    book = {k: Counter() for k in ("training", "diagnostic", "overlap")}
    with gzip.open(TRIAL, "rb") as probes:
        for row, words, error in stored():
            key = row["page"]
            part = book[row["fold"]]
            part.update(
                pages=1,
                boxes=len(words.boxes),
                runs=len(words.runs),
                empty_pages=int(not len(words.runs)),
                failure=int(error is not None),
                no_letter=int((np.diff(words.boundaries) == 0).sum()),
            )
            # Retain a visual unknown for an unassigned word in the physical evidence.
            part.update(exists(" ".join(s if s else "\ufffd" for s in strings(words)), labels.pop(key)))
            ref = references.pop(key)
            if row["fold"] != "diagnostic":
                continue
            total.update(page_counts(words, ref))
            probe = json.loads(next(probes))
            if probe["image"] != row:
                raise ValueError("Supplied score and scan are not aligned")
            mask, _ = p.codewords(ref["words"])
            wanted = [t for t, v in zip(ref["words"], mask, strict=True) if v]
            for arm, counters in per.items():
                for truth, ids in zip(wanted, probe[arm], strict=True):
                    counters.update(compare(truth, readback(ids)))
        if probes.read(1):
            raise ValueError("Unexpected diagnostic case")
    if references or labels:
        raise ValueError("Scoring incomplete")
    hit = summary(total)
    estimate = {name: rates(x) for name, x in per.items()}
    if per["initial"]["words"] != booksize("diagnostic"):
        raise ValueError("Diagnostic count mismatch")
    return dict(
        diagnostics=hit,
        supplied=estimate,
        availability=book,
        criterion=bool(
            hit["located_scores"]["f1"] > 0.7 and per["adapted"]["exact"] > per["initial"]["exact"]
        ),
    )


def booksize(fold):
    return sum(z["labels"] for z in p.order() if z["fold"] == fold)


def pictures(camera, keys, bands, device):
    result = []
    for start in range(0, len(bands), 512):
        data = torch.from_numpy(bands[start : start + 512]).to(device).float() / 255
        z = v.law(camera, data, keys)
        runs, mass = v.identify(z)
        offsets = np.pad(np.cumsum(np.bincount(runs[:, 0], minlength=len(data))), [1, 0])
        result.extend(runs[i:j, 3].tolist() for i, j in zip(offsets[:-1], offsets[1:]))
    return result


def check_usage(start):
    m = resources(start)
    if m["wall_seconds"] > 3600 or m["allocated"] > 21 * o.K or m["swap"] or m["cgroup_peak"] > 20 * o.K:
        raise RuntimeError("Diagnostic exceeded resources")
    return m


@torch.inference_mode()
def emit(device, start, tag):
    manifest = p.check(tag["projection"], ("crops.u8", "order.jsonl.gz"))
    detector, first = o.restore("locate", tag["locate"], device)
    camera, last = o.restore("read", tag["camera"], device)
    if any(z["binding"]["projection"] != tag["projection"] for z in (first, last)):
        raise ValueError("Different training sets")
    # Build the exact reference frame before letting either camera see a crop.
    with torch.inference_mode(False):
        trunk, initial, keys, bank, glyphs = o.parent(last["binding"]["context"], device)
    if o.digest(keys) != last["camera"]["active"] or o.digest(bank) != last["camera"]["bank"]:
        raise ValueError("Wrong ink directions")
    samples = np.memmap(
        p.FOLDER / "crops.u8", dtype="u1", mode="r", shape=(manifest["n_crops"], 32, px.W)
    )
    n = 0
    seconds = 0.0
    with gzip.open(ARCHIVE, "xb", compresslevel=2) as stream, gzip.open(
        TRIAL, "xb", compresslevel=2
    ) as trial:
        for row, (key, doc, raw, pin) in zip(p.order(), p.training(), strict=True):
            if (row["encoded"], row["page"], row["document"]) != (pin, key, doc):
                raise ValueError("Wrong input")
            ink = px.picture(raw)
            if row["pixels"] != px.fingerprint(ink):
                raise ValueError("Different pixel buffer")
            torch.cuda.synchronize()
            t = perf_counter()
            try:
                prediction = v.scan(detector, camera, keys, ink)
                failure = None
            except OverflowError as exc:
                prediction = restore({k: [] for k in FIELDS})
                failure = str(exc)
            torch.cuda.synchronize()
            seconds += perf_counter() - t
            stream.write(line(dict(image=row, output=arrays(prediction), failure=failure)))
            if row["fold"] == "diagnostic":
                x = row["start"]
                fields = samples[x : x + row["labels"]].copy()
                trial.write(
                    line(
                        dict(
                            image=row,
                            initial=pictures(initial, keys, fields, device),
                            adapted=pictures(camera, keys, fields, device),
                        )
                    )
                )
            n += 1
            if n % 500 == 0:
                print(
                    "scan",
                    n,
                    round(seconds, 3),
                    round(check_usage(start)["wall_seconds"], 2),
                    flush=True,
                )
    if n != manifest["n_pages"]:
        raise ArithmeticError("Missing scan")
    return dict(scans=n, seconds=seconds, ms_per_image=1000 * seconds / n)


def main(projection, locate, camera):
    start = perf_counter()
    os.umask(0o077)
    cv2.setNumThreads(1)
    bounds(20, True)
    if any(path.exists() for path in (OUT, TRIAL, ARCHIVE)):
        raise FileExistsError("Preserve all outputs")
    tag = binding(projection, locate, camera)
    with job(0.79) as run:
        first = energy(run.gpus)
        timing = emit(run.device, start, tag)
        stop = energy(run.gpus)
        proof, control = sha(ARCHIVE), sha(TRIAL)
        print("frozen", proof, control, timing, flush=True)
        r = evaluate()
        if sha(ARCHIVE) != proof or sha(TRIAL) != control:
            raise ArithmeticError("Outputs changed")
        doc = dict(
            format="scan-ink/1",
            binding=tag,
            complete=True,
            optical=proof,
            supplied=control,
            results=r,
            timing=timing,
            before=first,
            after=stop,
            cost=check_usage(start),
        )
        write(OUT, doc)
        print("terminal", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
