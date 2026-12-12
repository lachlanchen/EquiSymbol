"""Verify actual routing and unchanged pixels against every archived prediction."""

from __future__ import annotations
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from collections import Counter, defaultdict
import json
import sys
import time
import numpy as np
import cv2
from radial.stream_script_switch import Switch
from research.train_stream_script_switch import (
    paths,
    PLAN,
    FIT,
    PUBLIC,
    LOCAL,
    read,
    sha,
    write,
    admit,
    receipt,
)
from research import grade_stream_regions as previous
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_print import record

GRADE = "bf1f267aae8e5ad4d6e25b8856b36da8cd501054e008045e965895079f8034db"
PRED = "556bcb3bc89abd08e00424c39cce8b1ec7540032cded417b982d717ccb40ec22"
PIN = "23e4a6c87ee303f703c59d8c0f2fb27dbea4a787c76ef5bb2bbcb5bd6847c0c0"


def restore(pin):
    if pin != PIN or sha(FIT) != pin:
        raise ValueError("Wrong gate")
    meta = read(FIT)
    if meta["study"] != PLAN or meta["inputs"] != paths():
        raise ValueError("Changed training data or implementation")
    return Switch.attach(SimpleNamespace(guard=nullcontext()), root=Path.cwd(), expected=pin)


def main(pin):
    start = time.perf_counter()
    cg = admit()
    cv2.setNumThreads(1)
    out = PUBLIC / "replay.json"
    if sha(previous.OUT) != GRADE or out.exists():
        raise ValueError("wrong external release")
    h, _, _ = previous.authenticate(PRED)
    switch = restore(pin)
    _, joint = previous.language()
    activation = []
    for part in previous.PARTS:
        trials = load_rows(previous.archive(part), h["files"][part])
        for i, ((addr, pic), r) in enumerate(zip(previous.source(part, h["book"]), trials, strict=True)):
            if not i == r["id"] == addr["id"] or addr["source"] != r["source"]:
                raise ValueError("address mismatch")
            before = time.perf_counter()
            name, prob = switch.gate.route(pic)
            mid = time.perf_counter()
            found = switch.experts[name].candidates(pic)
            elapsed = time.perf_counter() - before
            predicted = record(pic, found, joint)
            if json.loads(json.dumps(predicted)) != r["arms"][name]:
                raise ValueError(f"changed detections {part} {i}")
            activation.append(
                dict(
                    part=part,
                    id=i,
                    source=r["source"],
                    name=name,
                    p=prob,
                    gate=mid - before,
                    total=elapsed,
                    rectangles=len(found),
                )
            )
            if len(activation) % 100 == 0:
                print(part, len(activation), round(time.perf_counter() - start, 1))
    frozen = save_rows(LOCAL / "replay.jsonl.gz", activation)
    old = read(previous.OUT)
    assert old["frozen"] == PRED and len(activation) == old["scored"]
    index = {(a["part"], a["id"]): a for a in activation}
    observed = defaultdict(list)
    seen = set()
    for r in load_rows(previous.SCORES, old["joins"]):
        part = {"outside": "outside", "new": "new", "earlier": "fresh"}.get(r["split"], "repeat")
        key = part, r["id"]
        if key in seen:
            raise ValueError("repeated page")
        seen.add(key)
        a = index[key]
        v = r["arms"][a["name"]]
        if v["pred"] != a["rectangles"]:
            raise ValueError("wrong prediction")
        record_name = r["split"] + "." + r["view"]
        r["arms"]["gate"] = v
        r["route"] = a["name"]
        observed[record_name].append(r)
    assert set(index) == seen and set(observed) == set(old["scores"])
    summary = {}
    for name, rows in observed.items():
        result = {k: previous.summary(rows, k) for k in ("gate", "regions", "contrast")}
        for expert in ("regions", "contrast"):
            assert result[expert] == old["scores"][name]["arms"][expert]
        summary[name] = dict(decisions=Counter(r["route"] for r in rows), arms=result)
    tests = {"validation_" + k: group["accuracy"] >= 0.95 for k, group in read(FIT)["dev"].items()}
    for name, method in (
        ("outside.serif", "regions"),
        ("outside.sans", "regions"),
        ("outside.binary", "regions"),
        ("test.flow", "contrast"),
    ):
        values = summary[name]["arms"]
        tests[name] = values["gate"]["f1"] >= values[method]["f1"] - 0.02
    timing = {
        k: dict(
            median=float(np.median([a[k] for a in activation])), seconds=sum(a[k] for a in activation)
        )
        for k in ("gate", "total")
    }
    write(
        out,
        dict(
            fit=pin,
            prior_predictions=PRED,
            prior_scores=GRADE,
            unchanged_outputs=len(seen),
            observations=frozen,
            tests=tests,
            qualified=all(tests.values()),
            script=sha(__file__),
            groups=summary,
            timing=timing,
            cost=receipt(cg, start),
        ),
    )
    print("verified", sha(out), tests, timing)


if __name__ == "__main__":
    main(sys.argv[1])
