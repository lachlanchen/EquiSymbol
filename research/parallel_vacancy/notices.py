"""Audit the service on the same multilingual public notices, including silence."""

from collections import Counter
from time import perf_counter
import sys
from hashlib import sha256

import torch
from research.quote_or_silence import desk
from equisymbol import read_matched as cli
from equisymbol import read_quote as app
from . import grade, seal, recount
from research.unbound_ink.scale import c, s, f, job, train, energy
from .source import OUT as ROOT, HERE

PUBLIC = ROOT / "decisions.json"


def main(pin, previous):
    cli.u.strict.prepare()
    start = perf_counter()
    cg = c.bounds(20, True)
    if PUBLIC.exists():
        raise FileExistsError(PUBLIC)
    audit = c.admit(recount.PUBLIC, pin)
    report = c.admit(grade.OUT, audit["grade"])
    bound = seal.release(report["seal"])["release"]["bindings"]
    fit = bound["fit"]
    old, b = s.read("product", previous)
    assert old["fit"] == bound["inputs"]["fit"] and old["law"] == "conserve"
    assert old["examples_sha256"] == c.sha(desk.QUESTIONS)
    assert old["method"] == c.sha(app.__file__) and old["exercise"] == c.sha(
        desk.__file__
    )
    for k, v in old["files"].items():
        c.PIN(s.A / "examples" / k, v)
    code = c.ENGINE(
        HERE / "notices.py",
        HERE / "recount.py",
        "equisymbol/read_selectively.py",
        "equisymbol/read_matched.py",
    )
    with job(0.94) as owner:
        initial = energy(owner.gpus)
        model = cli.load(fit, device=owner.device, capture=True)
        rows = collect(model, old)
        cost = train.usage(cg, start, owner, initial)
    counts = {}
    assert len(rows) == len(old["cases"]) == 72
    for row in rows:
        for k in ("native", "glyph"):
            if row["mode"] == k:
                reference = next(
                    r
                    for r in rows
                    if r["id"] == row["id"]
                    and r["question_index"] == row["question_index"]
                    and r["mode"] == "typed"
                )
                assert row["decision"] == reference["decision"]
        z = counts.setdefault(row["mode"], Counter())
        z["actions"] += 1
        allowed = row["decision"]["status"] == "released"
        if row["location"] is None:
            z["unsupported"] += 1
            z["refused"] += int(not allowed)
        else:
            z["supported"] += 1
            z["located"] += int(allowed and row["location"])
            z["spelled"] += int(allowed and row["spelling"])
    assert all(v["actions"] == 12 for v in counts.values()) and len(counts) == 6
    c.write(
        PUBLIC,
        dict(
            recount=pin,
            fit=fit,
            previous=previous,
            rows=rows,
            counts=counts,
            cost=cost,
            code=code,
        ),
    )
    print(f.sha(PUBLIC), counts, flush=True)


def collect(model, old):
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
            result = model.read(q, page)
            v = result.verdict
            proposal, raw = app.prepare(v.proposal)
            answer, files = cli.present(result)
        assert proposal["text"] == r["text"] and proposal["interval"] == r["interval"]
        assert all(
            sha256(raw[key]).hexdigest() == value
            for key, value in r["output_sha256"].items()
        )
        release = v.cutoff is None or v.score >= v.cutoff
        assert (
            release == bool(v.accepted) == (result.answer is not None)
            and answer["group"] == result.group
        )
        if release:
            assert answer["status"] == "released" and files == raw
        else:
            assert answer["status"] == "withheld"
            assert not any(t.startswith(("answer.", "spelling.")) for t in files)
            assert answer["text"] is None and answer["interval"] is None

        rows.append(
            dict(
                id=k,
                mode=m,
                question_index=i,
                location=r["location"],
                spelling=r["spelling"],
                decision={
                    k: answer[k]
                    for k in ("status", "text", "interval", "score", "cutoff", "group")
                },
                output_sha256=r["output_sha256"] if release else {},
            )
        )
    return rows


if __name__ == "__main__":
    main(*sys.argv[1:])
