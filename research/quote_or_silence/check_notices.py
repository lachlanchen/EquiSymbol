"""Apply the fitted refusal decision to all previously published public notices."""

from __future__ import annotations
from time import perf_counter
import sys
from hashlib import sha256

import torch
from . import source as c, desk, train
from .desk import app


def main(calibration, recount):
    start = perf_counter()
    root = c.bounds(8, False)
    out = c.OUT / "decisions.json"
    if out.exists():
        raise FileExistsError(out)
    c.admit(c.OUT / "recount.json", recount)
    pin = "3a28177d0d90c544925c7862c395a7a229dcff5d3c613ed2bece745307ec61c0"
    old = c.admit(desk.DESK / "results.json", pin)
    assert old["examples_sha256"] == c.sha(desk.QUESTIONS)
    assert old["method"] == c.sha(app.__file__) and old["exercise"] == c.sha(
        desk.__file__
    )
    for path, digest in old["files"].items():
        assert c.sha(desk.DESK / path) == digest
    model = app.s.Reader.load(
        train.MODELS / "calibration.json", calibration, device="cpu", capture=False
    )
    rows = []
    queries = {
        (v["id"], i): (v["language"], v["page"], a)
        for v in c.read(desk.QUESTIONS)
        for i, a in enumerate(v["items"])
    }
    for r in old["cases"]:
        k, i, m = r["id"], r["question_index"], r["mode"]
        lang, p, entry = queries[k, i]
        q = entry["question"]
        if m in ("photo", "both", "jpeg"):
            printer = desk.Print(lang)
            page = desk.encode(printer.print(p)[0], "jpeg" if m == "jpeg" else "clean")
            if m != "jpeg":
                assert page == (desk.DESK / k / "page.png").read_bytes()
            if m == "both":
                q = desk.encode(printer.print(q)[0], "clean")
        elif m == "typed":
            page = p
        elif m == "native":
            q, page = desk.packed(q), desk.packed(p)
        else:
            assert m == "glyph"
            page = desk.readback((desk.DESK / k / "page.eqg").read_bytes())
        with torch.inference_mode():
            v = model.read(q, page)
            proposal, raw = app.prepare(v.proposal)
            answer, files = app.prepare(v.proposal, v)
        assert proposal["text"] == r["text"] and proposal["interval"] == r["interval"]
        assert all(
            sha256(raw[key]).hexdigest() == value
            for key, value in r["output_sha256"].items()
        )
        release = v.score >= v.cutoff
        assert release == bool(v.accepted)
        if release:
            assert answer["status"] == "released" and files == raw
        else:
            assert answer["status"] == "withheld"
            assert not any(t.startswith(("answer.", "spelling.")) for t in files)
            assert answer["text"] is None and answer["interval"] is None
        rows.append(
            dict(
                id=k,
                question=i,
                mode=m,
                released=release,
                score=float(v.score),
                cutoff=float(v.cutoff),
                location=r["location"],
                spelling=r["spelling"],
            )
        )
    assert len(rows) == 72 and len({y["cutoff"] for y in rows}) == 1
    counts = {}
    for m in sorted({x["mode"] for x in rows}):
        group = [x for x in rows if x["mode"] == m]
        counts[m] = dict(
            retained=sum(1 for r in group if r["location"] and r["released"]),
            spelled=sum(1 for r in group if r["spelling"] and r["released"]),
            refused=sum(
                1 for r in group if r["location"] is None and not r["released"]
            ),
            wrongly_withheld=sum(
                1 for r in group if r["location"] and not r["released"]
            ),
        )
    c.write(
        out,
        dict(
            code=c.sha(__file__),
            proposals=pin,
            calibration=calibration,
            recount=recount,
            rows=rows,
            counts=counts,
            cost=c.receipt(root, start),
        ),
    )
    print(counts, c.sha(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
