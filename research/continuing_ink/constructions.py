"""Post-hoc literal construction counts from the unchanged, checked writer ledger."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

ID = Path("stream-v1/continuing-ink")
PUBLIC = Path("evidence") / ID
CHECKED = "826dcf6334605ceee88bb57dc2160e8280d31d61e68e23f4b58cf9439252ec82"
OUTPUT = "constructions.json"


def load(path, checksum):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError(path)
    return raw


def recount(rows, key, parent):
    counts = Counter()
    for item in rows:
        record, base = (item["scores"][k] for k in (key, parent))
        for metric in ("exact", "literal"):
            counts[metric] += record[metric]
            counts[metric + "_gain"] += int(record[metric] > base[metric])
            counts[metric + "_loss"] += int(record[metric] < base[metric])
        counts["exact_only"] += int(record["exact"] and not record["literal"])
        counts["literal_only"] += int(record["literal"] and not record["exact"])
        counts["raw_absent"] += record["novel"]
        counts["long"] += int(record["words"] >= 3)
        counts["literal_long"] += int(record["literal"] and record["words"] >= 3)
        for name in ("literal", "exact"):
            hit = record[name] and record["novel"]
            counts["constructed_" + name] += int(hit)
            counts["constructed_long_" + name] += int(hit and record["words"] >= 3)
    return counts


def selection(rows, parent):
    return dict(
        n=len(rows),
        stories=len({row["title"] for row in rows}),
        methods={k: recount(rows, k, parent) for k in rows[0]["scores"]}
        if rows
        else {},
    )


def main():
    authorization = json.loads(load(PUBLIC / "check.json", CHECKED))
    assert authorization["verified"]
    grades = json.loads(load(PUBLIC / "result.json", authorization["result"]))
    scores = "scores.jsonl.gz"
    raw = load(Path(".local") / ID / scores, grades["files"][scores])
    data = [json.loads(row) for row in gzip.decompress(raw).splitlines()]
    assert len(data) == authorization["questions"]
    counts = {}
    parent = "stream_root"
    for group, report in grades["groups"].items():
        rows = [x for x in data if x["group"] == group]
        assert len(rows) == report["all"]["questions"]
        groups = {}
        for part in (
            "all",
            "new",
            "no_span",
            "neither",
            "new_wording",
            "absent",
            "fresh_absent",
        ):

            def keep(flags, part=part):
                if part in ("absent", "fresh_absent"):
                    return (
                        flags["neither"]
                        and flags["new_wording"]
                        and (part == "absent" or flags["new"])
                    )
                return flags[part]

            sub = [x for x in rows if keep(x["eligible"])]
            record = selection(sub, parent)
            groups[part] = record
            for k, v in record["methods"].items():
                for m in ("literal", "exact"):
                    assert (
                        v[m] - record["methods"][parent][m]
                        == v[m + "_gain"] - v[m + "_loss"]
                    )
                if part in ("absent", "fresh_absent") and k != "displaced":
                    assert v["literal"] == v["constructed_literal"]
                if part in report and report[part]["questions"]:
                    totals = report[part]["methods"][k]["totals"]
                    assert all(v[m] == totals[m] for m in ("literal", "exact"))
                    assert v["raw_absent"] == totals["novel"]
        counts[group] = groups
    result = dict(
        exploratory=True,
        check=CHECKED,
        grades=authorization["result"],
        scores=grades["files"][scores],
        parent=parent,
        long_min_normalized_words=3,
        counts=counts,
    )
    content = (json.dumps(result, sort_keys=True, indent=2) + "\n").encode()
    path = PUBLIC / OUTPUT
    if path.exists() and content != path.read_bytes():
        raise ValueError(f"changed output {path}")
    path.write_bytes(content)
    print(sha256(content).hexdigest())


if __name__ == "__main__":
    main()
