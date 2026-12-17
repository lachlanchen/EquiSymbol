"""Verify original images, both glyph streams, all addresses and timing repetitions."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
import sys
import gc

from research.one_field import grade as control, records, common as c
from research.one_field.seal import check_clock, bind_camera
from research.stream_legend import read, sha, write
from research.question_change import paths as checked
from . import prepare as a, documents as d, prints as p, release

OUT = a.PUBLIC / "freeze.json"
CODE = (
    "research/page_memory/seal.py",
    "research/one_field/seal.py",
    "research/one_field/grade.py",
    *p.CODE,
    *d.SOURCES,
)


def binding(documents, paragraphs, baseline):
    prior = checked.read(control.OUT, baseline)
    old = control.seal.verified(prior["bindings"]["freeze"])
    assert prior["complete"] and prior["bindings"]["plan"] == c.RULE
    assert sha(control.PAGES) == prior["files"]["documents"]
    assert sha(control.LINES) == prior["files"]["paragraphs"]
    model = checked.read(d.OUT, documents)["bindings"]["model"]
    new = release.verify(model)
    camera = new["bindings"]["inputs"][1]
    assert old["model"] == camera and checked.read(p.OUT, paragraphs)["bindings"]["compiled"] == model
    assert sha(a.PUBLIC / "protocol.md") == a.RULE
    return dict(
        documents=documents,
        paragraphs=paragraphs,
        baseline=baseline,
        model=model,
        camera=camera,
        plan=a.RULE,
        code={k: sha(k) for k in CODE},
    )


def scans(receipt, cases, clocks, loaded):
    source, encoded, observations = loaded[:3]
    layouts = {}
    counts = Counter()
    with d.witness.Store(d.IMAGES) as store:
        for i, (pid, xs) in enumerate(d.doc.index(source).items(), 1):
            donor = xs[0]["donor"]
            assert pid != donor
            sheets = {k: d.doc.reconstruct(encoded[k], observations[k]) for k in (pid, donor)}
            for x in xs:
                r = cases[x["index"]]
                assert all(r[k] == x[k] for k in ("id", "index", "page", "donor"))
                assert r["page"] == pid and r["donor"] == donor
                assert x["query"] == d.doc.plane.signature(d.doc.plane.picture_query(x["question"]))
                for name, result in r["outputs"].items():
                    k = donor if name == "exchange" else pid
                    bind_camera(layouts, k, result["auto"])
                    row = records.programmed(result)
                    assert row["camera"] == "scan" and row["logit"] == layouts[k]["logit"]
                    assert set(result) == (
                        {"auto", "prescribed"} if layouts[k]["camera"] == "lines" else {"auto"}
                    )
                    if "prescribed" in result:
                        records.verify(store, result["auto"])
                        counts["layout_misses"] += 1
                    fields = {key: v for key, v in row.items() if key not in ("camera", "logit")}
                    store.replay(fields, sheets[k], x["length"])
                    counts["answers"] += 1
            if i % 256 == 0:
                print("reconstructed scan pages", i, flush=True)
        for clock, (sweep, x) in zip(
            clocks, ((j, x) for j in range(3) for x in d.e.selected(source)), strict=True
        ):
            assert (clock["sweep"], clock["index"], clock["timing"]) == (sweep, x["index"], x["timing"])
            records.verify(store, clock["reply"])
            counts["timed"] += 1
            counts["same"] += check_clock(clock, cases[x["index"]]["outputs"]["page"]["auto"])
    assert receipt["layout"] == d.measures(source, layouts)
    assert counts["answers"] == 4 * d.e.N and counts["timed"] == 3 * d.e.PANELS
    return dict(counts)


def prints(receipt, cases, clocks, loaded):
    rows, docs, pages, earlier = loaded
    layouts = {}
    counts = Counter()
    with d.witness.Store(p.IMAGES) as store:
        for r, (meta, q), old in zip(cases, p.earlier.release_cases(rows, docs), earlier, strict=True):
            assert meta == {k: v for k, v in r.items() if k != "reply"}
            assert sha256(pages[meta["page"]]).hexdigest() == meta["page"]
            assert sha256(q.encode()).hexdigest() == meta["question"]
            reply = r["reply"]
            bind_camera(layouts, r["page"], reply["auto"])
            programmed = records.programmed(reply)
            assert programmed["logit"] == reply["auto"]["logit"] and programmed["camera"] == "lines"
            assert set(reply) == (
                {"auto", "prescribed"} if reply["auto"]["camera"] == "scan" else {"auto"}
            )
            for answer in reply.values():
                records.verify(store, answer)
            counts["answers"] += 1
            counts["layout_misses"] += int("prescribed" in reply)
            counts["prior_calls"] += 1
            counts["prior_matches"] += int(records.old_match(programmed, old["reply"]))
        for clock, (step, i) in zip(clocks, p.emit.dev.sweeps(rows), strict=True):
            assert (
                clock["index"] == i and clock["sweep"] == step and clock["format"] == rows[i]["format"]
            )
            records.verify(store, clock["reply"])
            counts["timed"] += 1
            counts["same"] += check_clock(clock, cases[i]["reply"]["auto"])
    assert len(layouts) == len(pages) and counts["prior_calls"] == len(rows)
    assert counts["answers"] == 3080 and counts["timed"] == 768
    assert counts["layout_misses"] == 4 * sum(v["camera"] != "lines" for v in layouts.values())
    assert counts["same"] >= sum(v["same"] for v in receipt["stats"].values())
    return dict(counts)


def verified(pin):
    if not __debug__ or not pin:
        raise ValueError("A complete release is required")
    r = checked.read(OUT, pin)
    assert r["complete"] and r["bindings"] == binding(*r["inputs"])
    assert r["scans"]["answers"] == 4 * d.e.N and r["prints"]["answers"] == 3080
    for mod in (d, p):
        assert read(mod.OUT)["files"] == {f.name: sha(f) for f in mod.FILES}
    return r


def main(documents, paragraphs, baseline):
    cg, t = c.setup([OUT], cpu=True)
    pins = [documents, paragraphs, baseline]
    b = binding(*pins)
    x, rows, clock = d.saved(documents)
    orig = d.seal.check(x["bindings"]["prior"])
    first = scans(x, rows, clock, d.seal.products(orig["binding"]))
    del rows, clock, x
    gc.collect()
    y, rows, clock = p.saved(paragraphs)
    second = prints(y, rows, clock, p.originals(y["bindings"]))
    write(
        OUT,
        dict(bindings=b, inputs=pins, scans=first, prints=second, complete=True, cost=c.cpu_cost(cg, t)),
    )
    print("verified", first, second, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
