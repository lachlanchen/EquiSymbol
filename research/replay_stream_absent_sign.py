"""Restore each anonymous bank and replay every score against the actual test image on CPU."""

from collections import Counter
from dataclasses import asdict
import math
import sys
import gzip
import orjson
from time import perf_counter

from radial.stream_absent_sign import Keep
from radial.stream_example_bank import Learner, Bank
from radial.stream_sign_readings import native
from radial.stream_folio import png
from research.stream_heritage import TARGET, roster, original
from research.replay_stream_signs import HERE, DEST, timing, verify_query
from research.check_stream_absent_sign import DEST as PUBLIC, RECORDS, table, group
from research import emit_stream_open_sign as optical
from research.stream_open_sign_data import read, write, sha
from research.emit_stream_inline import cpu, receipt
import numpy as np

OUTPUT = PUBLIC / "runtime.json"
TRACE = RECORDS / "cpu.jsonl.gz"


def replay(seal, verified, earlier):
    start = perf_counter()
    job = cpu()
    assert __debug__ and not OUTPUT.exists() and not TRACE.exists()
    assert (
        sha(DEST) == earlier
        and sha(PUBLIC / "recount.json") == verified
        and sha(PUBLIC / "result.json") == seal
    )
    model = read(PUBLIC / "result.json")
    assert read(PUBLIC / "recount.json")["result"] == seal and read(DEST)["score"] == model["previous"]
    assert sha(HERE / "inventory.json") == read(DEST)["inventory"]
    assert sha(RECORDS / "test.json") == model["ledger"]
    assert sha("radial/stream_absent_sign.py") == model["bindings"]["radial/stream_absent_sign.py"]
    saved = read(RECORDS / "test.json")
    files = read(HERE / "inventory.json")
    joint = native()
    reader = Learner.load(read(DEST)["release"])
    law = Keep(model["offset"], model["cutoffs"]["keep"])
    rows = list(roster("test"))
    archives = optical.groups(np.load(optical.BASE)["novel"])
    mapping, parents, labels, _, _ = table("test")
    bank = []
    for ids in mapping:
        (i,) = [j for j, g in enumerate(archives) if list(g) == ids]
        f = f"examples-{i}.eqb"
        assert sha(HERE / f) == files[f]
        bank.append(Bank.deserialize(joint, (HERE / f).read_bytes()))
    once = [reader.enroll([[g] for g in v.samples.cells]) for v in bank]
    details = {}
    with (TARGET / "test.bits").open("rb") as source, gzip.open(TRACE, "wb") as ledger:
        for name, comparisons in saved.items():
            times = []
            score = Counter()
            for case in comparisons:
                i = case["row"]
                y = labels[i]
                g = case["library"]
                field = once[g] if name == "one" else bank[g]
                columns = mapping[g]
                if name.isdigit():
                    (columns,) = [
                        v
                        for k, role, v in group(name, i, y, mapping, parents)
                        if k == g and role == case["role"]
                    ]
                    field = field.select([mapping[g].index(x) for x in columns])
                raw = png(original(source, rows[i]))
                t = perf_counter()
                r, p = law.apply(reader, field, raw)
                times.append(perf_counter() - t)
                files_out = verify_query(raw, r, joint, field)
                addr = columns[r.match.slot]
                ok = (
                    case["second"] < case["similarity"]
                    and law.minimum is not None
                    and 1
                    / (
                        1 / case["relative"]
                        + len(columns) * math.exp(36 * (law.offset - case["similarity"]))
                    )
                    >= law.minimum
                )
                score["different_winner"] += int(addr != case["best"])
                score["different_decision"] += int(bool(ok) != r.accepted)
                score["different_return"] += int(
                    (addr if r.accepted else None) != (case["best"] if ok else None)
                )
                if r.accepted:
                    score[
                        "correct" if addr == y else ("false" if case["role"] != "own" else "wrong")
                    ] += 1
                else:
                    score["preserved"] += 1
                ledger.write(
                    orjson.dumps(
                        dict(
                            group=g,
                            row=i,
                            scenario=name,
                            returned=addr if r.accepted else None,
                            law=asdict(p),
                            files=files_out,
                            **r.report(),
                        )
                    )
                    + b"\n"
                )
            details[name] = dict(timing=timing(times), metrics=dict(score))
            print(name, details[name], flush=True)
    write(
        OUTPUT,
        dict(
            score=seal,
            verified=verified,
            earlier=earlier,
            implementation=sha(__file__),
            details=details,
            ledger=sha(TRACE),
            cost=receipt(job, start),
        ),
    )
    print(sha(OUTPUT), flush=True)


if __name__ == "__main__":
    replay(*sys.argv[1:])
