"""Check closed answers against the deployable reader that never sees the sign name."""

from __future__ import annotations

import hashlib
import json
import sys
import gzip
import subprocess
import time
from collections import Counter
from zipfile import ZipFile
import numpy as np
from radial.stream_sign_readings import native, readings, RecurrentSign, PIN, WEIGHTS, load_input
from radial.stream_exchange import loads
from research.stream_bronze import LOCAL, PUBLIC, read, write, safe, sha, receipt
from research.stream_recurring_trials import ARCHIVE


def verify(p, pin):
    assert sha(p) == pin
    return read(p)


def rows(file, expected):
    p = LOCAL / file
    assert sha(p) == expected
    return [json.loads(x) for x in gzip.open(p)]


def fresh(work, idx, joint, files, glyph):
    dest = work / f"app-{idx}"
    run = [sys.executable, "-m", "radial.stream_sign_readings"]
    doc = []
    for i, payload in enumerate(files):
        path = work / f"{idx}-{i}.eqg"
        path.write_bytes(payload)
        run.append(str(path))
        doc.append(load_input(joint, path))
    t = time.perf_counter()
    subprocess.run(run + ["--output", str(dest)], check=True)
    elapsed = time.perf_counter() - t
    h = read(dest / "readings.json")
    for k, v in h["files"].items():
        assert sha(dest / k) == v
    for i, d in enumerate(doc):
        assert d == load_input(joint, dest / f"input-{i}.eqg")
    j, reply = next((i, r) for i, r in enumerate(h["suggestions"]) if r["shape"] == glyph)
    if reply["answers"]:
        sheet = load_input(joint, dest / f"options-{j}.png")
        assert sheet == load_input(joint, dest / f"options-{j}.eqg")
        assert [joint.known(g) for g in sheet.cells] == [x["letter"] for x in reply["answers"]]
    return dict(id=idx, documents=len(doc), seconds=elapsed, manifest=sha(dest / "readings.json"))


def recount(details, report):
    rep = [a for a, n in details if n > 1]
    for label, items in [("all_types", [a for a, n in details]), ("repeated", rep)]:
        assert len(items) == report[label]["types"]
        for arm in items[0]:
            actual = np.sum([s[arm] for s in items], axis=0)
            assert tuple(actual) == tuple(report[label]["arms"][arm][s] for s in ("one", "five", "tie"))
    stats = report["bootstrap"]
    rng = np.random.Generator(np.random.PCG64(stats["seed"]))
    indexes = rng.integers(len(rep), size=(stats["draws"], len(rep)), dtype=np.int64)
    for method, rec in stats["pairs"].items():
        delta = np.array([t["pooled"][0] - t[method][0] for t in rep])
        assert int((delta > 0).sum()) == rec["improved"] and int((delta < 0).sum()) == rec["lost"]
        assert list(np.percentile(delta[indexes].mean(axis=1), [2.5, 97.5])) == rec["interval"]
    return dict(types=len(details), repeated=len(rep), intervals=len(stats["pairs"]), arms=len(rep[0]))


def main(pin, directory):
    t = time.perf_counter()
    cg = safe()
    out = PUBLIC / "replay.json"
    assert directory.isidentifier() and not out.exists()
    work = LOCAL / directory
    work.mkdir(exist_ok=False)
    report = verify(PUBLIC / "result.json", pin)
    frozen = verify(PUBLIC / "freeze.json", report["freeze"])
    fit = verify(PUBLIC / "fit.json", frozen["fit"])
    assert fit["model"] == PIN
    panel = verify(PUBLIC / "episodes.json", frozen["panel"])
    data = rows("requests.jsonl.gz", panel["queries"])
    answers = rows("rankings.jsonl.gz", frozen["files"]["rankings.jsonl.gz"])
    assert sha(ARCHIVE) == panel["zip"]
    joint = native()
    tic = time.perf_counter()
    model = RecurrentSign.load(WEIGHTS, PIN)
    restore = time.perf_counter() - tic
    panels = []
    cli = []
    counts = Counter()
    clock = []
    with ZipFile(ARCHIVE) as packed:
        for x in data:
            docs = []
            raw = []
            for entry in x["cases"]:
                blob = packed.read(entry["member"] + ".eqg")
                assert hashlib.sha256(blob).hexdigest() == entry["member"]
                frame = joint.read(loads(blob, joint)).cells.strip_labels()
                assert frame.fingerprint == entry["surface"]
                docs.append(frame)
                raw.append(blob)
            tic = time.perf_counter()
            predicted = readings(model, joint, docs)
            duration = time.perf_counter() - tic
            clock.append(duration)
            counts["groups"] += len(predicted)
            need = next(r for r in predicted if r.glyph.digest == x["shape"])
            assert all(docs[i].cells[j] == need.glyph for i, j in need.locations)
            panels.append(need)
            if len(docs) > 1 and not cli or len(docs) == 1 and len(cli) == 1:
                cli.append(fresh(work, x["id"], joint, raw, x["shape"]))
            counts["documents"] += len(docs)
            counts["proposed" if need.answer else "no_neighbours"] += 1
            counts["positions"] += len(need.locations)
            if (x["id"] + 1) % 200 == 0:
                print("verified", x["id"] + 1)
    keys = rows("targets.jsonl.gz", panel["private_targets"])
    details = []
    for u, x, y, ans in zip(panels, data, keys, answers, strict=True):
        assert x["id"] == y["id"] == ans["id"]
        assert list(u.locations) == [(i, j) for i, v in enumerate(y["source"]) for j in v["slots"]]
        if u.answer:
            c = ans["arms"]["pooled"]
            assert "".join(u.answer.ranked) == c["text"] and u.answer.paths.hex() == c["carrier"]
            counts["identical"] += 1
            counts["top1"] += int(u.answer.ranked[0] == y["answer"])
            if len(y["source"]) > 1:
                counts["repeated_top1"] += int(u.answer.ranked[0] == y["answer"])
                counts["repeated_proposed"] += 1
        detail = {}
        for arm, item in ans["arms"].items():
            best = item["text"]
            idlist = model.code.recover(bytes.fromhex(item["carrier"])).ids
            assert len(best) == 5 and best == "".join(model.labels[i] for i in idlist)
            detail[arm] = (
                int(best.startswith(y["answer"])),
                int(y["answer"] in best),
                int(item["ties"] != 1),
            )
        details.append((detail, len(x["cases"])))
    check = recount(details, report)
    timing = dict(median_s=float(np.median(clock)), total_s=sum(clock), restore_s=restore)
    write(
        out,
        dict(
            result=pin,
            software={
                s: sha(s)
                for s in (__file__, "radial/stream_sign_readings.py", "radial/stream_recurrence.py")
            },
            check=check,
            automatic=counts,
            command=cli,
            timing=timing,
            cost=receipt(cg, t),
        ),
    )
    print("closed", sha(out), counts, timing)


if __name__ == "__main__":
    main(*sys.argv[1:])
