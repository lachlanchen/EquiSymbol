"""Authenticate complete returned pictures and the preceding releases before scoring."""

from base64 import b64decode
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys
from zipfile import ZipFile

import numpy as np
from radial.stream_scroll import Address
from research import emit_continuous_page as run, emit_stream_votes as narrow
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt
from research.grade_stream_glance import picture

OUT = run.PUB / "verified.json"
ARMS = run.window.WINDOWS
VOTES = "33d6433d857dcf0e3331d1da4511cb12da00256edb44f026ca7c13dcb0b76622"
FIRST = "34f852733b1b44649430dfcc379465fc2859186f1c70b48f915a189efd9d66b5"
BINDINGS = (Path(__file__), "research/grade_stream_glance.py", "research/emit_stream_votes.py")


def previous():
    _, old = narrow.recorded(VOTES)
    extra = {}
    for r in old:
        if r["section"] not in ("en", "zh"):
            continue
        uid = r["section"], r["view"], r["q_pixels"], r["p_pixels"]
        mark = r["arms"]["together"]
        if uid in extra:
            assert all(extra[uid][k] == mark[k] for k in ("left", "right", "picture"))
        extra[uid] = mark
    assert sum(r["section"] in ("en", "zh") for r in old) == 4060
    return extra


def compare(totals, expected, answer):
    totals["n"] += 1
    totals["same_location"] += int(
        (expected["left"], expected["right"]) == (answer["left"], answer["right"])
    )
    totals["same_pixels"] += int(expected["picture"] == answer["picture"])


def validate(pin):
    _, info, rows = run.frozen(pin)
    old = run.original
    assert sha(old.FREEZE) == FIRST
    actual = load_rows(old.DEST / "rows.gz", read(old.FREEZE)["files"]["rows.gz"])
    short = previous()
    tally = defaultdict(Counter)
    used = set()
    count = 0
    with ZipFile(run.OUT / "images.zip") as z:
        for r, a, (m, q, page) in zip(rows, actual, old.sources(info), strict=True):
            assert all(r[k] == a[k] == v for k, v in m.items())
            assert list(r["methods"]) == list(run.VERSIONS)
            spans = run.window.windows(len(q), len(page))
            for k, out in r["methods"].items():
                assert [(i, j) for i, j, h in out["bands"]] == list(spans)
                assert all(len(bytes.fromhex(h)) == 32 for _, _, h in out["bands"])
                assert list(out["responses"]) == list(ARMS)
                single = set()
                for arm, b in out["responses"].items():
                    key, errors = Address.receive(b64decode(b["packet"], validate=True))
                    assert b["stop"] == "edge" and not any(errors) and np.isfinite(b["score"])
                    assert [key.left, key.right] == [b["left"], b["right"]]
                    name = b["rgba"]
                    data = z.read(name)
                    assert sha256(data).hexdigest() == name
                    returned = picture(data)
                    assert returned.fingerprint == b["picture"]
                    assert returned == key.cells(page)
                    used.add(name)
                    single.add(b["packet"])
                    count += 1
                    if k == "original":
                        compare(tally["shift/" + r["condition"] + "/" + arm], a["arms"][arm], b)
                if len(spans) == 1:
                    assert len(single) == 1
            if r["view"] == "paragraph":
                left = short.get((r["lang"], r["condition"], r["question"], r["page"]))
                if left is not None:
                    right = r["methods"]["together"]["responses"]["aligned"]
                    compare(tally["together/" + r["condition"] + "/" + r["lang"]], left, right)
        assert used == set(z.namelist()) and len(used) == len(z.namelist())
    assert count == 142800 and sum(v["n"] for k, v in tally.items() if k.startswith("shift/")) == 47600
    for c in ("intact", "erased"):
        for lang, n in (("en", 850), ("zh", 1180)):
            assert tally["together/" + c + "/" + lang]["n"] == n
    return count, tally


def main(pin):
    start = perf_counter()
    cg = cpu()
    if OUT.exists() or not __debug__:
        raise FileExistsError(OUT)
    n, tally = validate(pin)
    ready = all(t["same_pixels"] == t["same_location"] == t["n"] for t in tally.values())
    write(
        OUT,
        dict(
            program={str(Path(path).resolve().relative_to(Path.cwd())): sha(path) for path in BINDINGS},
            inputs=dict(original=FIRST, votes=VOTES),
            freeze=pin,
            physical=n,
            comparisons=tally,
            exact_replay=ready,
            cost=receipt(cg, start),
        ),
    )
    print(sha(OUT), n, ready, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
