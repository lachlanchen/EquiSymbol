"""Reproduce the Predict scorer and the raw photo path in JS, preserving source addresses."""

from __future__ import annotations
from collections import Counter, defaultdict
import json
import struct
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from radial.ilm import paper
from radial import build_address as device
from research import emit_book_point as run
from research.emit_book_point import check

PUB = run.HOME / "portable"
HERE = Path(__file__)
RESULT = PUB / "numerical.json"


def blobs():
    js, filter_kernel, state = paper.assets()
    program = "\n".join(
        [
            js.removesuffix(paper.PROGRAM),
            *(device.HOME.joinpath(f).read_text() for f in ("book_score.js", "address.js")),
            HERE.with_suffix(".js").read_text(),
        ]
    )
    return program.encode(), (filter_kernel, state, device.kernel(), device.compact())


def wire(image, weights, source):
    w, h = image.size
    reduced = None
    if w * h > 5000000:
        f = (5000000 / (w * h)) ** 0.5
        reduced = image.resize((int(w * f), int(h * f)), Image.Resampling.LANCZOS)
    a, b = (w, h) if reduced is None else reduced.size
    n = len(source["phase"])
    questions = source["query"]
    keys = [
        k[f, :length].astype("u1").tobytes()
        for f in range(2)
        for k, length in zip(questions, source["length"], strict=True)
    ]

    def part(by):
        return struct.pack("<I", len(by)) + by

    header = struct.pack("<6I", w, h, a, b, n, len(keys))
    return b"".join(
        [
            header,
            *map(part, weights),
            image.tobytes(),
            reduced.tobytes() if reduced else b"",
            source["phase"].astype("u1").tobytes(),
            source["phase_lines"].astype("<i4").tobytes(),
            source["phase_boxes"].astype("<i4").tobytes(),
            *map(part, keys),
        ]
    ), (w, h) != (a, b)


def compare(observed, truth, stats):
    for row, t in zip(observed, truth, strict=True):
        for answers, tag in zip(row, ("predict", "predict-blind"), strict=True):
            a = t["arms"][tag]
            data = stats[(t["face"], t["positive"], tag)]
            data["pairs"] += 1
            data["exact_pairs"] += int(a["index"] == [z["code"] for z in answers])
            for j, z in enumerate(answers):
                data["addresses"] += 1
                data["same_address"] += int(z["code"] == a["index"][j])
                data["decline_disagreement"] += int((z["code"] == -2) != (a["index"][j] == -2))
                data["declined"] += int(z["code"] == -2)
                if z["code"] >= 0:
                    data["same_physical"] += int(z["part"] == a["parts"][j])
                for k, u in [("p", "posterior"), ("absent", "absent")]:
                    d = abs(z[k] - a[u][j])
                    data[k + "_max"] = max(data[k + "_max"], d)
                    data[k + "_changes"] += int(d != 0)
                    data[k + "_over_1e-4"] += int(d > 1e-4)


def main(pin):
    start = run.begin()
    check(not RESULT.exists(), "existing result")
    frozen, ports = run.emitted(pin)
    check(frozen["bindings"]["cards"]["predict"]["weights"] == device.PIN, "different model")
    allocation = run.plan.inputs(run.read(run.plan.REG)["ledger"])
    js, weights = blobs()
    check(len(js) < 131000, "script argument length")
    rows = []
    with run.fitz.open(run.AYTO) as doc:
        for label in run.COHORT:
            originals = run.roster(run.sha(run.PREPARE), label)
            files = [q for q in allocation["pages"] if q["part"] == label]
            for page, row in zip(originals, files, strict=True):
                leaf = page["pdf_page"]
                check(row["page"] == leaf and row["source"] == page["source"], "page")
                image = run.render(doc[leaf - 1], page).convert("RGBA")
                with np.load(run.plan.data_path(row), allow_pickle=False) as f:
                    data, small = wire(image, weights, f)
                    n = len(f["phase"])
                before = perf_counter()
                out = subprocess.run(
                    ["node", "-e", js.decode()],
                    input=data,
                    check=True,
                    capture_output=False,
                    stdout=subprocess.PIPE,
                    timeout=120,
                )
                wall = perf_counter() - before
                log = json.loads(out.stdout)
                truth = list(run.unpack(ports[leaf]))
                for route in ("measured", "photo"):
                    value = log[route] or log["measured"]
                    stats = defaultdict(Counter)
                    compare(value["answers"], truth, stats)
                    rows.append(
                        dict(
                            source=row["source"],
                            split=label,
                            route=route,
                            questions=len(truth),
                            wire=run.digest(data),
                            subsampled=small,
                            matched_crops=n,
                            feature_diff={k: log[k] for k in ("diff", "rows", "high")},
                            distinct_forward=log[route] is not None,
                            milliseconds=dict(
                                start=log["load"],
                                locate=log["scan"],
                                extract=log["cut"],
                                install=value["init"],
                                paired_inference=value["infer"],
                                process=wall * 1000,
                            ),
                            counts=[
                                dict(face=k[0], positive=k[1], arm=k[2], **v) for k, v in stats.items()
                            ],
                        )
                    )
                print(label, len(rows) // 2, log["diff"], round(wall, 3), flush=True)
    groups = {}
    for route in ("measured", "photo"):
        sub = [p for p in rows if p["route"] == route]
        total = Counter()
        for r in sub:
            for v in r["counts"]:
                for k, z in v.items():
                    if k in ("face", "positive", "arm"):
                        continue
                    if k.endswith("_max"):
                        total[k] = max(total[k], z)
                    else:
                        total[k] += z
        timing = {k: sum(a["milliseconds"][k] for a in sub) for k in sub[0]["milliseconds"]}
        groups[route] = dict(
            counts=total,
            milliseconds=timing,
            ms_per_query=timing["paired_inference"] / total["pairs"],
            cells=sum(p["matched_crops"] for p in sub),
            subsampled=sum(p["subsampled"] for p in sub),
            pages_with_feature_change=sum(p["feature_diff"]["diff"] > 0 for p in sub),
            changed_features=sum(p["feature_diff"]["diff"] for p in sub),
            affected_cells=sum(p["feature_diff"]["rows"] for p in sub),
            max_abs_feature_change=max(p["feature_diff"]["high"] for p in sub),
        )
    check(run.sha(run.FREEZE) == pin, "changed reference")
    ledger = PUB / "pages.jsonl.gz"
    run.pack(ledger, rows)
    run.write(
        RESULT,
        dict(
            native=pin,
            plan=run.sha(PUB / "plan.md"),
            rows=run.sha(ledger),
            weights=device.PIN,
            host=run.sha(HERE),
            node=subprocess.check_output(["node", "--version"], text=True).strip(),
            script=run.digest(js),
            assets=[dict(bytes=len(a), sha256=run.digest(a)) for a in weights],
            cost=run.cost(start),
            groups=groups,
        ),
    )
    print(run.sha(RESULT), groups)


if __name__ == "__main__":
    main(*sys.argv[1:])
