"""Close both image streams before opening any new document answers."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
import math
import sys

from research.context_words import drawing
from research.stream_legend import read, sha, write

from . import common as c, documents as d, paragraphs as p, records, continuity, warm

OUT = c.PUBLIC / "freeze.json"
CODE = tuple(
    str(Path(file).resolve().relative_to(Path.cwd()))
    for file in (__file__, continuity.__file__, drawing.__file__, warm.__file__)
)


def signature(documents, paragraphs, drawings, continuity, control):
    return dict(
        **c.bind(c.RULE, *CODE),
        documents=documents,
        paragraphs=paragraphs,
        drawings=drawings,
        continuity=continuity,
        control=control,
    )


def bind_camera(log, image, result):
    # One prediction from the image, regardless of question, weights or erasure.
    key = result["camera"]
    mark = dict(camera=key, logit=result["logit"])
    if (
        key not in ("scan", "lines")
        or not math.isfinite(mark["logit"])
        or (key == "scan") != (mark["logit"] > 0)
        or log.setdefault(image, mark) != mark
    ):
        raise ValueError("Inconsistent layout decision")


def check_clock(clock, answer):
    if not isinstance(clock["ns"], int) or isinstance(clock["ns"], bool) or clock["ns"] <= 0:
        raise ValueError("Elapsed time")
    fields = [
        "camera",
        "status",
        "stop",
        "original",
        "visual",
        "text",
        "locations",
        "unknown",
        "start",
        "end",
    ]
    return all(clock["reply"].get(key) == answer.get(key) for key in fields)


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
            counts["same"] += check_clock(clock, cases[x["index"]]["outputs"]["aligned"]["auto"])
    assert receipt["layout"] == d.measures(source, layouts)
    assert counts["answers"] == 5 * d.e.N and counts["timed"] == 3 * d.e.PANELS
    return dict(counts)


def prints(receipt, cases, clocks, loaded):
    rows, docs, pages, earlier = loaded
    layouts = {}
    counts = Counter()
    nominee = receipt["bindings"]["nominee"]
    with d.witness.Store(p.IMAGES) as store:
        for r, (meta, q), old in zip(cases, p.release_cases(rows, docs), earlier, strict=True):
            assert meta == {k: v for k, v in r.items() if k != "outputs"}
            assert sha256(pages[meta["page"]]).hexdigest() == meta["page"]
            assert sha256(q.encode()).hexdigest() == meta["question"]
            for arm, reply in r["outputs"].items():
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
                if arm == nominee:
                    counts["prior_calls"] += 1
                    counts["prior_matches"] += records.old_match(programmed, old["reply"])
        for clock in clocks:
            records.verify(store, clock["reply"])
            counts["timed"] += 1
            counts["same"] += check_clock(clock, cases[clock["index"]]["outputs"]["aligned"]["auto"])
    assert len(layouts) == len(pages) and counts["prior_calls"] == len(rows)
    assert counts["prior_matches"] == receipt["models"][nominee]["matches"]
    return dict(counts)


def verified(pin):
    if not pin or not __debug__ or sha(OUT) != pin:
        raise ValueError("Both original answer collections must be frozen before scoring")
    record = read(OUT)
    b = record["bindings"]
    assert record["complete"] and b == signature(*record["inputs"])
    assert record["scans"]["answers"] == 5 * d.e.N
    assert sha(d.OUT) == b["documents"] and sha(p.PUBLIC) == b["paragraphs"]
    assert sha(continuity.OUT) == b["continuity"] and sha(drawing.OUT) == b["drawings"]
    assert sha(warm.OUT) == b["control"] and sha(warm.LEDGER) == read(warm.OUT)["answers"]
    for module, at in [(d, d.OUT), (p, p.PUBLIC)]:
        x = read(at)
        assert x["bindings"]["model"] == record["model"]
        assert x["files"] == {file.name: sha(file) for file in module.FILES}
    return record


def main(documents, paragraphs, drawings, checked, control):
    cg, t = c.setup([OUT], cpu=True)
    pins = [documents, paragraphs, drawings, checked, control]
    b = signature(*pins)
    x, a, h = d.saved(documents)
    model = x["bindings"]["model"]
    continuity.verified(checked, model, drawings)
    original = d.seal.check(x["bindings"]["prior"])
    clock, _ = warm.saved(control)
    assert clock["bindings"]["control"] == original["binding"]["pins"][2]
    assert clock["bindings"]["roster"] == x["bindings"]["pages"]
    verified_scans = scans(x, a, h, d.seal.products(original["binding"]))
    del a, h
    y, a, h = p.saved(paragraphs)
    assert y["bindings"]["model"] == model
    verified_prints = prints(y, a, h, p.originals(y["bindings"]))
    write(
        OUT,
        dict(
            bindings=b,
            inputs=pins,
            model=model,
            scans=verified_scans,
            prints=verified_prints,
            complete=True,
            cost=c.cpu_cost(cg, t),
        ),
    )
    print("terminal joint freeze", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
