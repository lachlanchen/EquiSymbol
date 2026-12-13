"""Check the exact quotation contrast from original page cells and output actions."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256, shake_256
from functools import lru_cache
import struct
import sys
import time
import unicodedata

import numpy as np
from radial.stream_raster import Tiles
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt
from research.stream_quotation_panel import PUB, PRIVATE, SEAL, TARGET, INPUT

RECOUNT = PUB / "verification.json"
MISTAKES = PRIVATE / "first-misses.json"


def name(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def pixel(b):
    assert len(b) == 4096
    return sha256(struct.pack("<II", 32, 32) + b).digest()


def fingerprint(order):
    return sha256(b"folio/1" + b"".join(order)).hexdigest()


def native(row):
    if "missing" in row:
        return None, None, "absent", 0
    record = row["reply"]
    out = record["output"]
    assert (
        out["actions"] == record["raw"]["tokens"] and out["projection"]["fingerprint"] == out["rejoined"]
    )
    s = bytes.fromhex(out["utf8_hex"]).decode() if out["valid_utf8"] else None
    if s is not None:
        assert s == out["generated_text"]
    return s, out["rejoined"], out["stop"], out["projection"]["cells"]


def span(source, tr):
    s = tr["span"]
    if not s:
        assert source is None and tr["received"] is None
        return None, None, "absent", 0
    left, right = s["begin"], s["end"]
    assert 0 <= left < right <= len(source)
    assert tr["page"] == fingerprint(source)
    seen = source[left:right]
    assert fingerprint(seen) == s["pixels"]
    return tr["received"], s["pixels"], "complete", len(seen)


def rating(word, dst, truth, result, stop, n, visual):
    complete = stop in ("eos", "complete")
    physical = dst == result and complete
    supported = complete and truth is not None
    return dict(
        exact=physical if visual else bool(supported and name(word) == name(truth)),
        bytes=not visual and supported and word == truth,
        pixels=physical,
        text=supported,
        contains=not visual and supported and name(word) in name(truth),
        stop=stop,
        literal_cells=n,
    )


def paired(a, b, ix):
    assert a.shape == b.shape == (170,)
    delta = a.astype(int) - b
    diff = np.sum(delta[ix], axis=-1)
    return dict(
        n=len(a),
        right=int(a.sum()),
        control=int(b.sum()),
        gain=int((a & ~b).sum()),
        loss=int((b & ~a).sum()),
        rate=float(delta.sum() / len(a)),
        interval=np.percentile(diff / len(a), [2.5, 97.5]).tolist(),
    )


def recount(inputs, release, est, ledger):
    key = read(TARGET)
    requests = read(INPUT)
    tiles = Tiles.load()

    @lru_cache(None)
    def tile(ch):
        ink = tiles.tile(ch)
        raw = np.full((32, 32, 4), 255, dtype=np.uint8)
        raw[:, :, :3] = ink[:, :, None]
        return pixel(raw.tobytes())

    def render(line):
        return [tile(c) for c in line]

    errors = defaultdict(list)
    pairs = defaultdict(list)
    marks = set()
    old = read(PUB / "freeze.json")
    assert release == sha(PUB / "freeze.json")
    total = 0
    groups = Counter()
    for i, (tag, g, r, record, note) in enumerate(
        zip(inputs["cases"], key, requests, ledger, old["observations"], strict=True)
    ):
        assert tag["i"] == g["i"] == r["i"] == i
        folder = PRIVATE / "predictions"
        file = folder / f"{i:03}.jsonl.gz"
        meta = file.with_suffix(".seal")
        assert sha(meta) == note
        a = read(meta)
        assert a["run"] == old["inputs"]
        page = render(r["page"])
        donor = render(requests[tag["donor"]]["page"])
        assert fingerprint(page) == tag["original"]
        delta = list(page)
        original = g["answers"]
        flipped = page[:]
        target = render(original[0]), render(original[1])
        rows = tag["questions"]
        for j, (left, right) in enumerate(g["spans"]):
            assert target[j] == page[left:right] and fingerprint(target[j]) == rows[j]["target"]
            k = left + len(original[j]) - len(original[j].lstrip())
            raw = shake_256(f"quotation-mark-v1/{i}/{j}".encode()).digest(4096)
            value = pixel(raw)
            assert value.hex() == rows[j]["mark"] and value not in page and value not in marks
            marks.add(value)
            delta[k] = value
            assert fingerprint(delta[left:right]) == rows[j]["marked"]
        for left, right, j in sorted(
            [(lo, hi, j) for j, (lo, hi) in enumerate(g["spans"])], reverse=True
        ):
            flipped[left:right] = target[1 - j]
        assert fingerprint(delta) == tag["marked"] and fingerprint(flipped) == tag["exchanged"]
        results = defaultdict(list)
        for j, (reply, recipient) in enumerate(zip(load_rows(file, a["file"]), record, strict=True)):
            identity = reply["input"]
            assert identity["found"] in (None, r["title"])
            found = identity["found"] is not None
            assert recipient["used"] == found and recipient["asked"] == (
                r["title"] == identity["literal"]
            )
            assert (i, j, tag["family"], rows[j]["language"]) == (
                recipient["i"],
                recipient["j"],
                recipient["family"],
                recipient["language"],
            )
            groups[tag["group"]] += 1
            for view, source in {
                "supplied": page,
                "automatic": page if found else None,
                "exchanged": flipped,
                "marked": delta,
                "donor": donor,
            }.items():
                viewdata = reply["outputs"][view]
                prior = reply["outputs"]["supplied"]
                mapped = j if view != "exchanged" else 1 - j
                visual = view == "marked"
                dst = rows[mapped]["marked" if visual else "target"]
                modes = (
                    ("blind", "match", "native")
                    if view in ("supplied", "automatic")
                    else ("blind", "match")
                )
                for method in modes:
                    raw0 = viewdata[method] if method in viewdata else prior[method]
                    output = native(raw0) if method == "native" else span(source, raw0["trace"])
                    got = rating(original[mapped], dst, *output, visual)
                    measure = recipient["scores"][view][method]
                    assert got == measure, (i, j, view, method, got, measure)
                    total += 1
                    if not got["exact"] and len(errors[view + "/" + method]) < 4:
                        errors[view + "/" + method].append(
                            dict(
                                i=i,
                                j=j,
                                query=r["questions"][j],
                                requested_title=r["title"],
                                returned_title=identity["literal"],
                                response=output[0],
                                sha=output[1],
                                target=None if visual else original[mapped],
                                target_pixels=dst,
                            )
                        )
                    for token in ("exact", "pixels", "bytes"):
                        results[(view, method, token)].append(got[token])
        for k, both in results.items():
            assert len(both) == 2
            pairs[k].append(both)
    assert len(marks) == 340
    ix = np.random.Generator(np.random.PCG64(20270104)).integers(170, size=(10000, 170))
    for (v, m, s), t in pairs.items():
        u = est["summary"]["conditions"][v][m]
        assert (sum(map(sum, t)), sum(map(all, t))) == (u["all"][s], u["both"][s])

    def ok(v, m, s):
        return np.asarray(pairs[(v, m, s)], dtype=bool).all(1)

    for field, stats in est["paired"].items():
        assert stats["alignment"] == paired(
            ok("supplied", "match", field), ok("supplied", "blind", field), ix
        )
        for arm in ("match", "blind"):
            assert stats[arm]["donor"] == paired(ok("supplied", arm, field), ok("donor", arm, field), ix)
            for view in ("automatic", "supplied"):
                assert stats[arm][view] == paired(ok(view, arm, field), ok(view, "native", field), ix)
    write(MISTAKES, errors)
    return dict(
        marks=len(marks),
        responses=total,
        groups=groups,
        intervals=21,
        examples=sha(MISTAKES),
        counts={k: len(v) for k, v in errors.items()},
    )


def main(panel, release, result):
    start = time.monotonic()
    cg = cpu()
    summary = read(PUB / "result.json")
    assert (
        __debug__
        and not RECOUNT.exists()
        and sha(PUB / "result.json") == result
        and summary["source"] == release
    )
    assert sha(SEAL) == panel
    inputs = read(SEAL)
    assert sha(TARGET) == inputs["key"] and sha(INPUT) == inputs["private"]
    numbers = recount(
        inputs, release, summary, list(load_rows(PRIVATE / "grade.jsonl.gz", summary["grades"]))
    )
    write(
        RECOUNT,
        dict(
            panel=panel,
            release=release,
            result=result,
            code=sha(__file__),
            **numbers,
            resources=receipt(cg, start),
        ),
    )
    print(sha(RECOUNT), numbers, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
