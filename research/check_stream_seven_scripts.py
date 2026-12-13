"""Trace ordinary and isolated visual paths without exposing names to either reader."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from hashlib import sha256
from io import BytesIO
from dataclasses import asdict
import resource
import math
import sys
import time
import cv2
import numpy as np
from PIL import Image
import torch

from radial.glyph_pixels import ink_field
from radial.glyph_sign import CATEGORIES, center, outline
from radial.stream_folio import Folio
from radial.stream_unified import Model
from radial.stream_readability import unlabelled
from radial.stream_uncoded import KeepInk
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from research.package_stream_chat import DEPLOY
from research.prepare_stream_seven_scripts import (
    OUT,
    PRIVATE,
    CONFIRM,
    selected,
    original,
    STORE,
    STYLES,
)

OLD = OUT.parents[1] / "heritage" / "inventory.json"
HT = PRIVATE.parents[1] / "heritage"
RAW = PRIVATE / "readings.jsonl.gz"
GRADES = PRIVATE / "grades.jsonl.gz"
FREEZE = OUT / "freeze.json"
RESULT = OUT / "result.json"
SCRIPTS = [
    __file__,
    "radial/stream_unified.py",
    "radial/stream_uncoded.py",
    "radial/stream_readability.py",
    "radial/glyph_sign.py",
    "radial/glyph_script.py",
    "radial/glyph_pixels.py",
    "radial/stream_tape.py",
    "radial/stream_folio.py",
    "research/prepare_stream_seven_scripts.py",
]


def bind():
    return {
        str(Path(k).relative_to(Path.cwd()) if Path(k).is_absolute() else k): sha(k) for k in SCRIPTS
    }


def sources(pin, inv):
    if sha(CONFIRM) != pin or sha(OLD) != inv:
        raise ValueError("Original data")
    for name in ("alphabet.json", "fit.code"):
        if sha(HT / name) != read(OLD)["files"][name]:
            raise ValueError("Changed training inventory")
    c = read(CONFIRM)
    rows = selected(c["selection"])
    if sum((STORE / r["sha"]).is_file() for r in rows) != c["received"]:
        raise ValueError("Presence changed")
    return rows


def visual(model, picture):
    raw = unlabelled(picture)
    after, audit = model.joint.transfer(raw)
    framed = after.cells.framed()
    decoded = Folio.read(framed)
    rgba = picture.convert("RGBA")

    def same(cell):
        return cell.rgba == rgba.tobytes() and (cell.width, cell.height) == rgba.size

    if len(decoded) != 1 or not same(decoded.cells[0]) or not same(after.cells.cells[0]):
        raise AssertionError("Image round trip")
    return dict(
        rgba=sha256(rgba.tobytes()).hexdigest(),
        size=rgba.size,
        retained=True,
        words=audit["words"],
        bank=audit["bank"],
    )


def inspect(model, policy, detector, picture):
    trace = visual(model, picture)
    ink = ink_field(picture)
    item = center(ink)
    mark = ranks = category = accept = None
    if item is not None:
        tile = item[0]
        mark = outline(tile).hex()
        score, ids, probs, types = detector.encoder.scores(tile)
        ranks = [detector.letters[j] for j in ids[0]]
        k = int(types[0].argmax())
        category = (*CATEGORIES, "print", "group")[k]
        accept = bool(k < len(CATEGORIES) and float(score[0]) >= detector.threshold)
    t = time.monotonic()
    query = model.see(picture)
    duration = time.monotonic() - t
    view = query.seen.view
    sign = getattr(view, "sign", None)
    safer, events = policy.apply(query)
    observed = query.seen.original
    exact = (
        observed is not None
        and observed.size == picture.size
        and observed.convert("RGBA").tobytes() == picture.convert("RGBA").tobytes()
    )
    query.seen.verify()
    return dict(
        text=view.text,
        sign=asdict(sign) if sign else None,
        strict=safer.seen.view.text,
        veto=any(not e.assigned for e in events),
        stream=query.seen.folio.fingerprint,
        cells=len(query.seen.folio),
        original=bool(exact),
        seconds=duration,
        shape=mark,
        diagnostic=ranks,
        category=category,
        candidate=accept,
        visual=trace,
    )


@torch.inference_mode()
def emit(pin, inv, card):
    if FREEZE.exists() or RAW.exists():
        raise FileExistsError(FREEZE)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    start = time.monotonic()
    rows = sources(pin, inv)
    m, spec = Model.load(DEPLOY, expected=card, device="cpu")
    try:
        policy = KeepInk.attach(m, spec)
        det = m.model.camera.reader.sign.checked.detector
        if list(det.letters) != read(HT / "alphabet.json"):
            raise ValueError("Letter order changed")
        loaded = time.monotonic()
        out = []
        for i, row in enumerate(rows):
            if not (STORE / row["sha"]).is_file():
                out.append(None)
                continue
            data = original(row)
            with Image.open(BytesIO(data)) as image:
                image.load()
                record = inspect(m, policy, det, image)
            out.append(dict(sha=sha256(data).hexdigest(), **record))
            if (i + 1) % 40 == 0:
                print(i + 1, len(rows), round(time.monotonic() - loaded, 2))
        ledger = save_rows(RAW, out)
        write(
            FREEZE,
            dict(
                inputs=pin,
                inventory=inv,
                model=card,
                code=bind(),
                n=len(rows),
                readings=ledger,
                threshold=det.threshold,
                strict=policy.threshold,
                setup=loaded - start,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
        )
        print("frozen", sha(FREEZE))
    finally:
        m.close()


def wilson(a, n):
    if not n:
        return None
    z = 1.959963984540054
    p = a / n
    center = p + z * z / (2 * n)
    span = z * math.sqrt(p * (1 - p) / n + (z / (2 * n)) ** 2)
    return [(center + k * span) / (1 + z * z / n) for k in (-1, 1)]


def summary(rows):
    n = len(rows)
    counts = Counter()
    for row in rows:
        for k, v in row.items():
            if isinstance(v, bool):
                counts[k] += int(v)
    accepted = counts["accepted"]
    return {
        **counts,
        "n": n,
        "ci": wilson(counts["exact"], n),
        "precision": counts["correct_accepted"] / accepted if accepted else None,
    }


def status(row, a, d, alphabet):
    ref = row["c"]
    predict = a.get("text", "")
    sig = a.get("sign") or {}
    guesses = a.get("diagnostic") or []
    read = predict == ref
    via = bool(sig)
    return dict(
        script=row["script"],
        available=bool(a),
        alphabet=ref in alphabet,
        exact=read,
        emitted=bool(predict and predict != "\ufffc"),
        accepted=via,
        correct_accepted=read and via,
        alternative=ref in sig.get("candidates", []),
        script_correct=sig.get("category") == row["script"],
        strict=a.get("strict") == ref,
        strict_accept=via and not a["veto"],
        veto=a.get("veto", False),
        page_success=not via and read,
        raw_read=bool(guesses and guesses[0] == ref),
        raw_list=ref in guesses,
        raw_script=a.get("category") == row["script"],
        primary_source=a.get("original", False),
        transport=a.get("visual", {}).get("retained", False),
        distance=d,
        duplicate=d == 0,
        close=d is not None and d <= 8,
    )


def grade(pin):
    if sha(FREEZE) != pin or RESULT.exists() or GRADES.exists():
        raise ValueError("Score input")
    cv2.setNumThreads(1)
    start = time.monotonic()
    spec = read(FREEZE)
    if spec["code"] != bind():
        raise ValueError("Changed code")
    rows = sources(spec["inputs"], spec["inventory"])
    outputs = list(load_rows(RAW, spec["readings"]))
    labels = set(read(HT / "alphabet.json"))
    memory = np.fromfile(HT / "fit.code", dtype=np.uint8).reshape(-1, 128)
    lookup = [i for i, a in enumerate(outputs) if a and a["shape"]]
    distances = {}
    if lookup:
        known = np.frombuffer(
            b"".join(bytes.fromhex(outputs[i]["shape"]) for i in lookup), np.uint8
        ).reshape(-1, 128)
        scores, indices = cv2.batchDistance(known, memory, cv2.CV_32S, normType=cv2.NORM_HAMMING, K=1)
        if ((indices < 0) | (indices >= len(memory))).any():
            raise ValueError("Missing distance")
        if not np.array_equal(np.unpackbits(known ^ memory[indices[:, 0]], axis=1).sum(1), scores[:, 0]):
            raise AssertionError("Hamming")
        distances = {i: int(k) for i, k in zip(lookup, scores[:, 0], strict=True)}
    graded = []
    for i, (row, record) in enumerate(zip(rows, outputs, strict=True)):
        if record and (sha256(original(row)).hexdigest() != record["sha"]):
            raise ValueError("Receiver")
        graded.append(status(row, record or {}, distances.get(i), labels))
    groups = {}
    for k in STYLES.values():
        subset = [r for r in graded if r["script"] == k]
        fresh = [r for r in subset if r["distance"] is not None and not r["close"]]
        sections = {
            n: summary(x)
            for n, x in (
                ("all", subset),
                ("separate", fresh),
                ("known_separate", [r for r in fresh if r["alphabet"]]),
            )
        }
        groups[k] = {
            **sections,
            "passes": bool(
                sections["separate"]["ci"]
                and sections["separate"]["ci"][0] > 0.5
                and 2 * sections["all"]["exact"] > len(subset)
            ),
        }
    macro = np.mean([s["all"]["exact"] / s["all"]["n"] for s in groups.values()])
    digest = save_rows(GRADES, graded)
    write(
        RESULT,
        dict(
            freeze=pin,
            entries=summary(graded),
            shared_labels=summary([r for r in graded if r["script"] in CATEGORIES]),
            by_style=groups,
            macro=float(macro),
            heads=len(set(r["c"] for r in rows)),
            training_outlines=len(memory),
            records=digest,
            grade_seconds=time.monotonic() - start,
            check=sha(__file__),
        ),
    )
    print("verified", sha(RESULT))


if __name__ == "__main__":
    {"emit": emit, "grade": grade}[sys.argv[1]](*sys.argv[2:])
