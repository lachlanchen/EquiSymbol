"""Bind one eligible model to a private application manifest."""

import sys
from time import perf_counter

import torch
from . import study as s, seal, emit as e
from .study import c

PLAN = "509adef03ff0aca55255dad2f6d055fc2a6f2736d0cb4df64038ed061a50bc60"
TABLE = "selected.gz"


def inputs(pin):
    score = s.read("check", pin)
    assert score["verified"] and score["review"]["preferred"] in e.ARMS
    decision = s.read("result", score["result"])
    assert score["review"]["preferred"] == decision["decision"]["preferred"]
    seal_record = s.read("seal", decision["seal"])
    chosen = score["review"]["preferred"]
    return seal.sources(seal_record["runs"])[chosen]


def select(net):
    seen = set()
    for view in e.ORIGINAL:
        last = None
        for r in seal.scan(net, "input", view):
            if r["failure"] or not r["turn"] or r["scope"] == "zh":
                last = None
            if r["failure"]:
                continue
            category = e.panel(view, r["scope"])
            tests = ["first"]
            if r["reject"]:
                tests.append("declined")
            if last is not None and r["route"] != last:
                tests.append("to_" + r["route"])
            last = r["route"]
            uses = [task for task in tests if (category, task) not in seen]
            if uses:
                seen.update((category, x) for x in uses)
                yield dict(
                    panel=category,
                    mode=view,
                    i=r["i"],
                    turn=r["turn"],
                    types=uses,
                    media=r["media"],
                )


def main(pin, extra):
    t, b = s.begin(
        "release",
        s.path("check"),
        s.path("switch"),
        s.R / "release.py",
        s.R / "seal.py",
        e.CODE,
        e.pack.fit.project.CODE,
        c.check(s.A / "application.md", PLAN),
    )
    audit = s.read("switch", extra)
    assert audit["check"] == pin and audit["verified"]
    doc = inputs(pin)
    package = dict(
        format="EquiSymbol/ConditionalReader/1",
        parameters=doc["parameters"],
        arm=doc["arm"],
    )
    file = e.u.MODEL
    h = c.save(s.W / file, package)
    torch.set_num_threads(1)
    at = perf_counter()
    model = e.u.Reader.load(sha256=h, device="cpu")
    init = perf_counter() - at
    assert len(model.motion.words) == 8 and model.joint.mode == "joint"
    raw = list(select(doc))
    assert {x["panel"] for x in raw} == {"en", "zh", "coqa"}
    files = {file: h, TABLE: c.rows(s.W / TABLE, raw)}
    cases = {
        name: [t for row in raw if row["panel"] == name for t in row["types"]]
        for name in ("en", "zh", "coqa")
    }
    s.finish(
        "release",
        t,
        b,
        arm=doc["arm"],
        check=pin,
        switch=extra,
        reader=h,
        files=files,
        counts=cases,
        init=init,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
