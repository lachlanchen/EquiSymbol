"""Certify every anonymous query without loading passages or answer keys."""

from collections import Counter
from hashlib import sha256
from statistics import median
import gzip
import json
import sys
import subprocess

from equisymbol.visual_dialogue import glyph_concordance as g
from equisymbol.visual_dialogue.compact_runs import Compact
from research.visual_dialogue import common as c
from . import rank, footprint, study as s

PLAN = "331069d0d9a4a039122a60a59ec154711bf18d1fd7dfd491c2bca11c3014db79"


def list_inputs(record):
    words = rank.items(s.read("channels", record["channels"]))
    ledger = rank.records()
    groups = rank.pages(ledger)
    inputs = {}
    keys = []
    for lib, ids in groups.items():

        def marks(i, j):
            return [k.hex() for k in words[i, j]["keys"]]

        keys.extend((i, j) for i in ids for j in (0, 1))
        inputs[lib] = dict(
            pages=[marks(i, -1) for i in ids],
            queries=[
                [marks(i, j), ledger[i, j]["adjusted"]["scores"]]
                for i in ids
                for j in (0, 1)
            ],
        )
    assert len(keys) == len(set(keys)) == 640
    return inputs, keys


def verify(pages, queries, reference):
    full = g.Concordance(pages)
    small = Compact(pages)
    hashes = []
    tally = Counter()
    for (q, v), saved in zip(queries, reference, strict=True):
        for key in ("hybrid", "single"):
            a = rank.score(full, q, v, key)
            b = rank.score(small, q, v, key)
            assert a == b and json.loads(json.dumps(b.record())) == saved["votes"][key]
            tally[key] += 1
            if key == "hybrid":
                hashes.append(b)
        for j in range(1, len(q) + 1):
            for k in range(1, min(j, g.ORDER) + 1):
                run = q[j - k : j]
                old = full.posts.get(run, {})
                new = small.posts.first(run)
                assert old == ({} if new is None else dict(zip(*new, strict=True)))
                tally["intervals"] += 1
                tally["first_offsets"] += len(old)
    p = small.posts
    # Independently check the order, including boundaries and long repeated runs.
    seq = [x for page in pages for x in [*(p.dictionary[k] for k in page), 0]]
    raw = tuple(i for i, n in enumerate(seq) if n)
    positions = sorted(raw, key=lambda i: seq[i : i + g.ORDER])
    assert positions == p.offsets.tolist()
    assert p.text == b"".join(
        t.to_bytes(p.size, "big") for t in seq + [0] * (g.ORDER - 1)
    )
    return hashes, dict(
        tally,
        marks=len(positions),
        distinct=len(p.dictionary),
        width=p.size,
        encoded_bytes=p.encoded_bytes,
        documents=len(pages),
        postings=full.postings,
    )


def run(path, pin, method):
    args = [
        sys.executable,
        "-m",
        "research.glyph_concordance.footprint",
        str(path),
        pin,
        method,
    ]
    return json.loads(subprocess.check_output(args, timeout=600))


def main(last):
    t = s.begin("compact")
    c.check(s.A / "index.md", PLAN)
    check = s.read("recount", last)
    assert check["passed"] and check["cases"] == 640
    scores = s.read("result", check["result"])
    sealed = s.read("sealed", scores["sealed"])
    record = s.read("rank", sealed["rank"])
    inputs, keys = list_inputs(record)
    binary = gzip.compress(json.dumps(inputs, separators=(",", ":")).encode(), mtime=0)
    file = s.W / "compact_inputs.json.gz"
    if file.exists():
        assert file.read_bytes() == binary
    else:
        with file.open("xb") as f:
            f.write(binary)
    pin = sha256(binary).hexdigest()
    ref = {(r["pair"], r["slot"]): r for r in c.consume(s.RANK, record["ledger"])}
    assert len(ref) == 640
    readings = []
    results = {}
    cursor = 0
    for name, (pages, queries) in footprint.read(file, pin).items():
        stop = cursor + len(queries)
        compare = [ref[k] for k in keys[cursor:stop]]
        assert all(m["library"] == name for m in compare)
        answers, meta = verify(pages, queries, compare)
        readings += answers
        results[name] = meta
        cursor = stop
    expected = footprint.canonical(readings)
    assert len(readings) == cursor == 640
    budget = sum(v["encoded_bytes"] for v in results.values())
    trials = []
    for i in range(5):
        for model in ("compact", "full") if i % 2 else ("full", "compact"):
            u = run(file, pin, model)
            assert u["mode"] == model and u["pin"] == pin and u["calls"] == 640
            assert u["result"] == expected and u["encoded_bytes"] == (
                budget if model == "compact" else None
            )
            trials.append(u)
            print(
                i,
                model,
                round(u["build_s"], 3),
                round(u["lookup_s"], 3),
                u["after"]["VmHWM"],
                flush=True,
            )
    summary = {}
    for method in ("full", "compact"):
        samples = [r for r in trials if r["mode"] == method]
        summary[method] = dict(
            build_s=median(r["build_s"] for r in samples),
            lookup_s=median(r["lookup_s"] for r in samples),
            combined_s=median(r["lookup_s"] + r["build_s"] for r in samples),
            peak_bytes=median(r["after"]["VmHWM"] for r in samples),
            additional_peak=median(
                r["after"]["VmHWM"] - r["input"]["VmHWM"] for r in samples
            ),
        )
    assert c.sha(file) == pin
    b = check["bindings"] | s.bind(
        s.path("recount"),
        s.R / "compact.py",
        s.R / "footprint.py",
        c.M / "compact_runs.py",
        s.A / "index.md",
    )
    s.publish(
        "compact",
        t,
        b,
        recount=last,
        inputs=pin,
        checks=results,
        queries=cursor,
        passed=True,
        hash_choices=expected,
        measurements=trials,
        medians=summary,
        encoded_bytes=budget,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
