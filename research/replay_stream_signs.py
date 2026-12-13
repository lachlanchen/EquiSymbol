"""Replay actual sign banks outside GPU batches after all official decisions are fixed."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from pathlib import Path
import gzip
import json
import subprocess
import sys
from time import perf_counter

import numpy as np
import orjson
from radial.stream_drawing_book import Book
from radial.stream_example_bank import Learner, Bank, manifest, one
from radial.stream_exchange import dumps
from radial.stream_folio import Folio, png
from radial.stream_sign_readings import native
from research import audit_stream_open_sign as check
from research.emit_stream_inline import cpu, receipt
from research.stream_heritage import TARGET, sha, write, original, roster
from research.stream_open_sign_data import OUT, LOCAL
from research.stream_shelf import reader

PLAN = "630ce1def4bd4eea6fccc1e72edb346b80a499079a2c3e09f0c91d7cc0195e77"
DEST = OUT / "runtime.json"
HERE = LOCAL / "runtime"


def timing(ts):
    return dict(
        median=float(np.median(ts)), p95=float(np.quantile(ts, 0.95)), total=float(sum(ts)), n=len(ts)
    )


def grade(y, prior, mask, runtime, admitted, available):
    # y is always the opaque global address, including -1 for an absent class.
    ok = runtime == y
    old = prior == y
    assert len(y) and (runtime >= 0).all()
    return dict(
        n=len(y),
        correct=int(ok.sum()),
        previous=int(old.sum()),
        changed_slot=int((prior != runtime).sum()),
        gains=int((ok & ~old).sum()),
        losses=int((~ok & old).sum()),
        decisions_changed=int((admitted != mask).sum()),
        accepted=int(admitted.sum()),
        correct_accepted=int((admitted & ok).sum()),
        wrong_accepted=int((admitted & ~ok).sum()),
        absent=int((~available).sum()),
        absent_accepted=int((admitted & ~available).sum()),
    )


def slot_probe(inputs, query, expected, result, release, joint):
    root = HERE / "first"
    root.mkdir()
    group = []
    for k, imgs in enumerate(inputs):
        group.append("--sign")
        for j, x in enumerate(imgs):
            p = root / f"s{k}_{j}.png"
            p.write_bytes(x)
            group.append(str(p))
    image = root / "q.png"
    image.write_bytes(query)
    command = [sys.executable, "-m", "radial.stream_example_bank", "--release", release]
    runs = []
    for name, arguments in (
        ("pictures", group),
        ("restored", ["--bank", str(root / "pictures" / "vocabulary.eqb")]),
    ):
        folder = root / name
        start = perf_counter()
        proc = subprocess.run(
            [*command, *arguments, "--query", str(image), "--out", str(folder)],
            capture_output=True,
            check=True,
            timeout=120,
        )
        wall = perf_counter() - start
        entry = json.loads(proc.stdout)
        assert entry == json.loads((folder / "report.json").read_bytes())
        for k, v in result.report().items():
            assert entry[k] == json.loads(json.dumps(v))
        assert (folder / "vocabulary.eqb").read_bytes() == expected
        for k, cell in [("source", result.observation.original), ("answer", result.reply)]:
            for ext in (".eqg", ".png"):
                assert one((folder / (k + ext)).read_bytes(), joint) == cell
        runs.append(dict(mode=name, seconds=wall, report=sha(folder / "report.json")))
    return runs


def verify_query(raw, answer, joint, bank):
    seen, reply = answer.observation.original, answer.reply
    original = one(raw)
    assert original == seen
    held = bank.samples.cells[answer.match.slot] if answer.accepted else original
    assert reply == held
    wires = []
    for cell in [seen, reply]:
        stream = dumps(joint.encode(Folio((cell,))))
        assert one(stream, joint) == cell
        wires.append(sha256(stream).hexdigest())
    return wires


def regional(mount, release, joint, log, groups, examples, test, local):
    tag = mount["chosen"]
    areas = log["group"]
    tag5 = tag + "_5_"
    chosen = log[tag5 + "packed_local"][:, 0]
    seen = log[tag5 + "local_accepted"]
    gpu = np.load(LOCAL / (tag + "-dictionary.npz"))["packed5"]
    slots = np.full(len(test), -1)
    accepted = np.zeros(len(test), bool)
    seconds = []
    enrol = []
    sizes = []
    changes = 0
    source_count = 0
    gap = 0
    first = None
    fixed = min(np.flatnonzero(areas >= 0))
    which = set()
    train = list(roster("fit"))
    with (TARGET / "fit.bits").open("rb") as a, (TARGET / "test.bits").open("rb") as b, gzip.open(
        HERE / "examples.jsonl.gz", "wb"
    ) as f:
        for k, ids in enumerate(groups):
            images = [[png(original(a, train[j])) for j in examples[h][:5]] for h in ids]
            source_count += sum(map(len, images))
            start = perf_counter()
            bank = local.enroll(images)
            data = bank.serialize(joint)
            bank = Bank.deserialize(joint, data)
            assert data == bank.serialize(joint)
            enrol.append(perf_counter() - start)
            sizes.append(len(data))
            (HERE / ("examples-" + str(k) + ".eqb")).write_bytes(data)
            current = np.frombuffer(bank.code, "u1").reshape(-1, 48)
            changes += int(np.any(current != gpu[ids], axis=1).sum())
            assert all(bank.samples.cells[i] == one(v[0]) for i, v in enumerate(images))
            for j in np.flatnonzero(areas == k):
                assert int(j) not in which and log["label"][j] in ids
                which.add(int(j))
                raw = png(original(b, test[j]))
                start = perf_counter()
                r = local.apply(bank, raw)
                seconds.append(perf_counter() - start)
                wires = verify_query(raw, r, joint, bank)
                slots[j] = ids[r.match.slot]
                accepted[j] = r.accepted
                gap = max(gap, abs(float(r.match.probability - log[tag5 + "packed_confidence"][j])))
                f.write(orjson.dumps(dict(row=int(j), group=k, files=wires, **r.report())) + b"\n")
                if j == fixed:
                    first = slot_probe(images, raw, data, r, release, joint)
    q = areas >= 0
    assert first and np.array_equal(q, log["novel"]) and len(which) == q.sum()
    scores = grade(log["label"][q], chosen[q], seen[q], slots[q], accepted[q], np.ones(q.sum(), bool))
    return dict(
        model=tag,
        groups=len(groups),
        pictures=source_count,
        slots=sum(map(len, groups)),
        changed_directions=changes,
        bytes=sum(sizes),
        code_bytes=48 * sum(map(len, groups)),
        maximum_confidence_change=gap,
        bank_seconds=timing(enrol),
        seconds=timing(seconds),
        scores=scores,
        cli=first,
    )


def global_index(book, test, log):
    statuses = Counter()
    elapsed = []
    choices = []
    keep = []
    delta = 0
    with (TARGET / "test.bits").open("rb") as buf, gzip.open(HERE / "readings.jsonl.gz", "wb") as f:
        for j, r in enumerate(test):
            im = original(buf, r)
            raw = png(im)
            start = perf_counter()
            s = book.read(raw)
            elapsed.append(perf_counter() - start)
            assert s.source.original == one(im)
            assert s.match is not None
            assert s.accepted == (s.page is not None)
            statuses[s.status] += 1
            choices.append(s.match.slot)
            keep.append(s.accepted)
            delta = max(delta, abs(float(log["full_prob"][j] - s.confidence)))
            f.write(orjson.dumps(dict(row=j, **s.report())) + b"\n")
            if j and j % 2048 == 0:
                print("read", j, flush=True)
    scores = grade(
        log["label"],
        log["full_packed"][:, 0],
        log["full_retained"],
        np.array(choices),
        np.asarray(keep),
        ~log["missing"],
    )
    return dict(
        scores=scores, status=dict(statuses), seconds=timing(elapsed), maximum_confidence_change=delta
    )


def main(score, release, verified):
    t = perf_counter()
    cg = cpu()
    if DEST.exists() or not __debug__ or sha(OUT / "serving-check.md") != PLAN:
        raise ValueError("Invalid protocol")
    check_record = check.checked(check.DEST, verified)
    assert check_record["score"] == score and check_record["release"] == release
    (a, b, x), ledgers = check.bind(score, release)
    log = ledgers["test"]
    mount = manifest(Path.cwd(), release)
    assert mount["choice"] == x["decision"] and mount["calibration"] == x["calibration"]
    names, examples, novel, groups, _ = check.catalogue()
    test = list(roster("test"))
    assert [names.get(r["c"], -1) for r in test] == log["label"].tolist()
    assert len(test) == 13701 and sum(map(len, groups)) == 2477
    HERE.mkdir()
    t0 = perf_counter()
    joint = native()
    t1 = perf_counter()
    local = Learner.load(release)
    t2 = perf_counter()
    with reader() as shelf:
        book = Book.load(shelf, release)
    t3 = perf_counter()
    regional_report = regional(mount, release, joint, log, groups, examples, test, local)
    print("local", regional_report, flush=True)
    full = global_index(book, test, log)
    print("full", full, flush=True)
    time = receipt(cg, t)
    assert time["swap_bytes"] == 0
    files = {str(k.relative_to(HERE)): sha(k) for k in sorted(HERE.glob("**/*")) if k.is_file()}
    index = orjson.dumps(files, option=orjson.OPT_SORT_KEYS)
    (HERE / "inventory.json").write_bytes(index)
    write(
        DEST,
        dict(
            source=sha("research/replay_stream_signs.py"),
            protocol=PLAN,
            verified=verified,
            score=score,
            release=release,
            files=len(files),
            inventory=sha256(index).hexdigest(),
            load=dict(alphabet=t1 - t0, local=t2 - t1, book=t3 - t2),
            local=regional_report,
            all=full,
            cost=time,
        ),
    )
    print("verified", sha(DEST), time, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
