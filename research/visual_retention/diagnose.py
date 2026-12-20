"""Post hoc answer form check. No generation or changes to the primary scores."""

import csv
from collections import Counter
from decimal import Decimal
import gzip
import json
from hashlib import sha256
from pathlib import Path
import re
import unicodedata

import pyarrow.parquet as pq

PUBLIC = Path("evidence/stream-v1/visual-retention")
LOCAL = Path(".local/stream-v1/visual-retention")
ORIGINAL = "0c5ab886e64e679c7479cf83316ef087ca01a53e7b5162f9fddd94e3a5df0b46"
RAW = Path(".local/public-qa-v1/raw")
NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
CHOICE = re.compile(r"([A-Z0-9])(?=$|[\s.,:;)\-])")


def read(f, h):
    buf = Path(f).read_bytes()
    if sha256(buf).hexdigest() != h:
        raise ValueError(f"Changed file {f}")
    return buf


def rows(f, h):
    return [json.loads(x) for x in gzip.decompress(read(f, h)).splitlines()]


def test_arc(s, gold, labels):
    t = unicodedata.normalize("NFKC", s.strip()).upper()
    prefix = CHOICE.match(t)
    return t == gold, t in labels, bool(prefix and prefix[1] == gold)


def test_math(s, gold):
    t = unicodedata.normalize("NFKC", s.strip())
    last = t.splitlines()[-1].strip() if t else ""
    valid = bool(NUMBER.fullmatch(last))
    goal = Decimal(gold.replace(",", ""))
    nums = NUMBER.findall(s)
    return (
        valid and Decimal(last.replace(",", "")) == goal,
        valid,
        bool(nums and Decimal(nums[-1].replace(",", "")) == goal),
    )


def main():
    primary = json.loads(read(PUBLIC / "result.json", ORIGINAL))
    joined = json.loads(read(PUBLIC / "freeze.json", primary["freeze"]))
    roster = json.loads(read(PUBLIC / "sources.json", joined["src"]))
    for f in [RAW / "arc.parquet", RAW / "mgsm_zh.tsv"]:
        read(f, roster["bindings"][str(f)])
    arc = {
        "arc/" + r["id"]: (r["answerKey"], set(r["choices"]["label"]))
        for r in pq.read_table(
            RAW / "arc.parquet",
            columns=["id", "answerKey", "choices"],
            use_threads=False,
        ).to_pylist()
    }
    with (RAW / "mgsm_zh.tsv").open() as src:
        keys = {
            "mgsm/" + str(i): r[1]
            for i, r in enumerate(csv.reader(src, delimiter="\t"))
        }
    grades = {x["id"]: x for x in rows(LOCAL / "grades.jsonl.gz", primary["rows"])}
    assert len(grades) == 1484
    groups = {}
    for arm, h in joined["arms"].items():
        meta = json.loads(read(PUBLIC / (arm + ".json"), h))
        name = "responses.jsonl.gz"
        seen = set()
        for item in rows(LOCAL / arm / name, meta["files"][name]):
            key = item["id"]
            group = grades[key]
            if group["task"] == "ifeval":
                continue
            v = item["view"]
            assert (key, v) not in seen
            seen.add((key, v))
            q = group["scores"][arm][v]
            r = item["record"]
            stopped = r["stop"] == "close" and r["valid"] and r["text"] is not None
            assert stopped == q["readable"]
            text = r["text"] if stopped else ""
            if key in arc:
                hit, valid, other = test_arc(text, *arc[key])
            else:
                hit, valid, other = test_math(text, keys[key])
                assert other == q["last_number_correct"]
            assert hit == q["hit"] and (not hit or valid)
            counts = (
                groups.setdefault(group["task"], {})
                .setdefault(arm, {})
                .setdefault(v, Counter())
            )
            counts.update(
                dict(
                    n=1,
                    stopped=stopped,
                    requested_form=valid,
                    correct=hit,
                    alternative=other,
                    only_alternative=other and not hit,
                )
            )
        assert len(seen) == 2 * (1170 + 250)
    out = dict(
        original=ORIGINAL,
        program=sha256(Path(__file__).read_bytes()).hexdigest(),
        task=groups,
    )
    blob = json.dumps(out, indent=2, sort_keys=True) + "\n"
    with (PUBLIC / "form.json").open("x") as f:
        f.write(blob)
    print(sha256(blob.encode()).hexdigest())


if __name__ == "__main__":
    main()
