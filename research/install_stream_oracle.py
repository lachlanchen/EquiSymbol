"""Install the selected local eye and a training-only display index."""

from __future__ import annotations

import time
from pathlib import Path
import sys
import os
from zipfile import ZipFile

import numpy as np

from radial.stream_sign_volume import INSTALL, BOOK
from research import (
    stream_oracle_release as panel,
    stream_oracle_data as data,
    stream_oracle_fit as work,
)
from research import (
    compile_stream_oracle as compiler,
    grade_stream_oracle as grade,
    verify_stream_oracle as check,
)
from research.stream_legend import sha, read, write

BASE = work.LOCAL / "interface"
DESIGN = work.PUBLIC / "interface-plan.md"
INDEX = BASE / "examples.npz"
NAMES = BASE / "names.json"
PROTOCOL = "e73b9e253f4db042c6c485df536daf6844002c39a0f2686447b940a66c041929"
SOURCES = (
    "research/install_stream_oracle.py",
    "radial/stream_sign_volume.py",
    "radial/match_drawing.py",
    "radial/stream_exchange.py",
    "radial/stream_tape.py",
    "radial/stream_sign_index.py",
    "radial/stream_ink_sheet.py",
    "radial/stream_folio.py",
    "radial/stream_open_sign.py",
    "radial/glyph_sign.py",
    "radial/glyph_line.py",
    "radial/stream_example_bank.py",
    "radial/stream_shelf.py",
    "radial/stream_selection_base.py",
)


def settings(pin, result, verification):
    if (
        not __debug__
        or sha(DESIGN) != PROTOCOL
        or sha(grade.RESULT) != result
        or sha(check.CHECK) != verification
    ):
        raise ValueError("Expected two published measurements")
    report, audit = read(grade.RESULT), read(check.CHECK)
    if audit["result"] != result or audit["answers"] != pin or report["answers"] != pin:
        raise ValueError("Different readings")
    data.check(audit["bindings"])
    answer, a, meta = panel.checked(pin)
    tag = grade.choose(report["scores"]["val"])
    out = grade.verdict(report["scores"], tag)
    if (
        out != report["decision"]
        or report["codes"] != answer["codes"]
        or report["source"] != panel.SOURCE
    ):
        raise ValueError("Different choice")
    t = "short" if out["compressed_table"] else "literal"
    cuts = {k: report["thresholds"][tag + "." + m] for k, m in (("image", "five"), ("letter", t))}
    return a, tag, t, cuts, meta


def addresses(a):
    train = list(data.records("train", panel.SOURCE))
    with ZipFile(BOOK) as z:
        entries = data.members(z)
        order = {k: i for i, k in enumerate(z.infolist())}
        ix = []
        for idx, code in zip(a["train"], a["source"], strict=True):
            item = train[int(idx)]
            f = entries[item["path"]]
            if (
                not item["eligible"]
                or item["index"] != idx
                or data.digest(z.read(f)) != item["sha256"]
                or item["sha256"] != bytes(code).hex()
            ):
                raise ValueError("Wrong training reference")
            ix.append(order[f])
    return np.asarray(ix, dtype=np.int32)


def main(pin, result, verification):
    if INSTALL.exists():
        raise FileExistsError(INSTALL)
    os.umask(0o077)
    start = time.perf_counter()
    a, tag, mode, cuts, meta = settings(pin, result, verification)
    BASE.mkdir(parents=True, exist_ok=True)
    with np.load(work.LOCAL / panel.bookname("val", tag)) as v:
        keys = v["support_features"].copy()
    idx, slots = compiler.mapping()
    alphabet = read(data.PREVIOUS / "alphabet.json")
    words = [alphabet[int(i)] for i in slots]
    if len(words) != 12480 or len(set(words)) != len(words) or any(len(x) != 1 for x in words):
        raise ValueError("Broken alphabet")
    _, eye, table = work.files(tag)
    blob = dict(
        features=keys, source=a["source"], sizes=a["sizes"], ordinal=addresses(a), class_order=idx
    )
    if keys.shape != (len(a["source"]), 128) or len(np.unique(blob["ordinal"])) != len(keys):
        raise ValueError("Unexpected examples")
    tmp = INDEX.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **blob)
    with np.load(tmp, allow_pickle=False) as r:
        assert set(r.files) == set(blob) and all(np.array_equal(r[k], x) for k, x in blob.items())
    os.replace(tmp, INDEX)
    write(NAMES, words)
    paths = dict(
        eye=eye,
        index=INDEX,
        names=NAMES,
        directions=compiler.path(tag) if mode == "short" else table,
        archive=BOOK,
    )
    files = {k: dict(file=str(p), sha256=sha(p), bytes=p.stat().st_size) for k, p in paths.items()}
    assert files["archive"]["sha256"] == meta["inputs"][str(BOOK)]
    work.publish(
        INSTALL,
        dict(
            schema=1,
            protocol=PROTOCOL,
            answers=pin,
            result=result,
            verification=verification,
            selection=tag,
            mode=mode,
            cuts=cuts,
            files=files,
            categories=len(a["sizes"]),
            pictures=len(keys),
            bindings={p: sha(Path(p)) for p in SOURCES},
            elapsed=time.perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
