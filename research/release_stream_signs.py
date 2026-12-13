"""Package the calibrated optical models before reading test labels or test outputs."""

from __future__ import annotations
import os
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from research import emit_stream_open_sign as states
from research import grade_stream_open_sign as grade
from research import train_stream_open_sign as fit
from research.stream_open_sign_data import verify, OUT, LOCAL, TARGET, read, write, sha
from research.stream_shelf import reader, PUBLIC
from research.emit_stream_inline import cpu, receipt
from radial import stream_example_bank as local
from radial import stream_drawing_book as global_sign
from radial.stream_shelf import normalized

SERVE = OUT / "serving.json"
MODULES = (
    "radial/stream_open_sign.py",
    "radial/glyph_line.py",
    "radial/glyph_pixels.py",
    "radial/glyph_sign.py",
    "radial/stream_example_bank.py",
    "radial/stream_drawing_book.py",
    "radial/stream_tape.py",
    "radial/stream_exchange.py",
    "radial/stream_folio.py",
    "radial/stream_shelf.py",
)
SOURCE = "research/release_stream_signs.py"
SHELF = "evidence/stream-v1/shelf/fit.json"


def match(choice, calibration):
    if not __debug__ or sha(states.FIRST) != choice or sha(states.CAL) != calibration:
        raise ValueError("Supply the sealed development receipts")
    first = read(states.FIRST)
    second = read(states.CAL)
    for phase, m in (("initial", first), ("deployment", second)):
        v = states.evidence(phase, m["states"])
        assert m["fits"] == v["fits"] and m["phase"] == phase and m["part"] == "dev"
        assert sha(grade.SOURCE) == m["implementation"]
    assert first["source"] == second["source"] == fit.INPUT and second["decision"] == choice
    verify(fit.INPUT)
    winner = first["chosen"]
    assert winner == max(fit.ARMS[:2], key=lambda k: first["correct"][k])
    small = fit.reviewed(winner, first["fits"][winner])
    big = fit.reviewed("all", second["fits"]["all"])
    assert big["decision"] == choice
    local_rule = first["measurements"][winner]["local"]["threshold"]
    global_rule = second["all"]["retained"]["threshold"]
    return (
        winner,
        dict(weights=small["weights"], threshold=local_rule),
        dict(weights=big["weights"], threshold=global_rule),
    )


def prepare(choice, calibration):
    t = perf_counter()
    cg = cpu()
    if SERVE.exists():
        raise ValueError("Already released")
    winner, a, b = match(choice, calibration)
    directory = OUT / "lookup" / "directory.json"
    if sha(directory) != "4fb40f02f2591253c51df9037250fb2bccf7abba41a0b35cfd6d1f71508fd02c":
        raise ValueError("Missing independent directory audit")
    audit = read(directory)
    assert all(sha(k) == v for k, v in audit["sources"].items())
    assert str(local.CLOSE) == str(SERVE)
    bank = np.load(states.BASE, allow_pickle=False)
    labels = read(TARGET / "alphabet.json")
    slots = [labels[i] for i in bank["classes"]]
    assert len(slots) == len(set(slots)) == 12480
    digits = np.load(LOCAL / "all-dictionary.npz", allow_pickle=False)["packedfull"]
    assert digits.shape == (len(slots), 48) and digits.dtype == np.uint8
    with reader() as s:
        assert s.identity == read(PUBLIC / "fit.json")["index"]
        links = global_sign.addresses(s, slots)
        from hashlib import sha256

        assert sha256(links).hexdigest() == audit["pointers_sha256"]
        payload = global_sign.fetch(s, links)
        n = 0
        same = 0
        for label, blob in zip(slots, payload, strict=True):
            q = s.lookup(label)
            if blob is None:
                assert q is None
            else:
                v = global_sign.Page.from_bytes(blob)
                assert q == v and normalized(v.head) == normalized(label)
                n += 1
                same += int(v.head == label)
        files = {}
        for k, raw in ((global_sign.TABLE, digits.tobytes()), (global_sign.ROWS, links)):
            path = LOCAL / k
            if path.exists() and path.read_bytes() != raw:
                raise ValueError("Would replace an existing dictionary")
            temp = path.with_suffix(".preparing")
            temp.write_bytes(raw)
            os.replace(temp, path)
            files[k] = sha(path)
        b.update(
            catalogue=s.identity,
            files=files,
            slots=len(slots),
            directions=digits.nbytes,
            addresses=len(links),
            article_slots=n,
            exact_names=same,
            compressed_records=sum(len(x) for x in payload if x is not None),
        )
        book = global_sign.Book(
            local.restore(Path.cwd(), "all", b), digits.tobytes(), b["threshold"], payload
        )
        assert all(book.page_at(i) == s.lookup(c) for i, c in enumerate(slots))
    a.update(examples=local.MAX_SUPPORTS, slots=local.MAX_SIGNS)
    assert sha(SHELF) == "22a5682db9ddd5c8e86d032b3d81c2679824e544545487446a95f1aec6c08cb6"
    record = dict(
        format=1,
        chosen=winner,
        choice=choice,
        calibration=calibration,
        generation=sha(SOURCE),
        directory=sha(directory),
        modules={k: sha(k) for k in MODULES},
        development=True,
        local=a,
        cost=receipt(cg, t),
    )
    record["global"] = b
    write(SERVE, record)
    print(sha(SERVE), winner, a, b, flush=True)


if __name__ == "__main__":
    prepare(*sys.argv[1:])
