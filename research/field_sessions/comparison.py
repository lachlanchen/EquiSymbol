"""Recount committed session identities without opening any grade labels."""

from collections import Counter
import json
import gzip
from hashlib import sha256
from pathlib import Path


def table(study: str, receipt: str):
    summary = Path("evidence/stream-v1") / study / "result.json"
    raw = summary.read_bytes()
    assert sha256(raw).hexdigest() == receipt
    saved = json.loads(raw)
    log = Path(".local/stream-v1") / study / "sessions.jsonl.gz"
    raw = log.read_bytes()
    assert sha256(raw).hexdigest() == saved["log"]
    rows = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
    assert len(rows) == 512 == len({r["address"] for r in rows})
    by_group = {}
    for k, w in (("scans", 256), ("sans", 128), ("serif", 128)):
        group = [r for r in rows if r["group"] == k]
        assert len(group) == w
        repeat = 0
        complete = 0
        fields = Counter()
        attempts = ("initial", "anonymous", "repeat")
        for row in group:
            packets = {row[a]["digest"] for a in attempts}
            repeat += len(packets) == 1
            complete += packets == {row["earlier"]}
            for key in attempts:
                d = row[key]
                assert (
                    d["same"] == (d["digest"] == row["earlier"]) == (not d["different"])
                )
                fields.update(d["different"])
        for key in attempts:
            condition = saved["groups"][k][key]
            assert condition["unchanged"] == sum(row[key]["same"] for row in group)
            assert condition["coverage_errors"] == sum(
                row[key]["printed"] and not row[key]["correct_interval"]
                for row in group
            )
        by_group[k] = dict(
            sessions=w, within=repeat, also_original=complete, differences=dict(fields)
        )
    return dict(
        receipt=receipt,
        log=saved["log"],
        summary=by_group,
        verification=sha256(Path(__file__).read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    results = table(
        "field-sessions",
        "71e70385ef6e2500c57c190cb1f92b3ec0b30e1cf86ccf6ecddb7ae4db21da7d",
    )
    with Path("evidence/stream-v1/field-sessions/comparison.json").open("x") as fp:
        json.dump(results, fp, indent=2, sort_keys=True)
        fp.write("\n")
    print(results["summary"])
