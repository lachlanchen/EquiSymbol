"""Count bare and embedded answers from four immutable writer ledgers. No model."""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import re
import time

PUBLIC = Path("evidence/stream-v1/page-encoder/writing/glyph-law/agreement/")
PRIVATE = Path(".local/stream-v1/page-encoder/writing/glyph-law/readback")
ROOT = Path("evidence/stream-v1")
LOCAL = Path(".local/stream-v1")
DEST = PUBLIC / "diagnosis.json"
RETENTION = "ed37e563cf65c57d9a26ffa85ea89b7ea5c6e20bf3df8267edf820562a0a85c1"
PROTOCOL = "4c193a114efab48f96e76c067a3e997d8ecc8ed2783a71b3f7bef445c7196250"
ROSTER = "000cb567e79794fe71b2ca89e5270b9ab7d961d01bafe2431b988ceb43b61319"
MARKS = ("exact", "bad_end", "wrong_number", "contains", "other")


def digest(f):
    with open(f, "rb") as stream:
        h = sha256()
        for part in iter(lambda: stream.read(1048576), b""):
            h.update(part)
        return h.hexdigest()


def check(f, pin):
    if not __debug__ or digest(f) != pin:
        raise ValueError(f"Changed evidence {f}")
    return json.loads(f.read_bytes())


def subset(f, pin):
    if digest(f) != pin:
        raise ValueError("Bad answer ledger")
    with gzip.open(f, "rb") as stream:
        return [json.loads(x) for x in islice(stream, 1280)]


def classify(answer, target):
    s = answer["raw"].strip()
    if not answer["valid"] or answer["stop"] != "eos":
        return s, "bad_end"
    if s == target:
        return s, "exact"
    if s.isascii() and s.isdigit():
        return s, "wrong_number"
    return s, "contains" if target in re.findall("[0-9]+", s) else "other"


def tally(rows):
    a = Counter(dict.fromkeys(MARKS, 0))
    wrong = Counter(width=0, first=0, last=0)
    for text, how, target in rows:
        a[how] += 1
        if how == "wrong_number":
            wrong.update(
                width=int(len(text) == len(target)),
                first=int(text[0] == target[0]),
                last=int(text[-1] == target[-1]),
            )
    return dict(n=len(rows), outcomes=a, wrong=wrong, run_upper=a["exact"] + a["contains"])


def pairs(items):
    out = Counter(neither=0, both=0, only_en=0, only_zh=0, same=0, same_neither=0)
    for item in items:
        x, y = item["en"], item["zh"]
        assert x[-1] == y[-1]
        label = ("neither", "only_zh", "only_en", "both")[2 * (x[1] == "exact") + (y[1] == "exact")]
        out[label] += 1
        if x[0] == y[0]:
            out["same"] += 1
            out["same_neither"] += int(label == "neither")
    return dict(families=len(items), **out)


def compare(arm, r, questions, truth):
    base = PUBLIC.parent / "retention"
    info = check(base / (arm + "-reading.json"), r["readbacks"][arm])
    assert info["arm"] == arm and info["freeze"] == r["freeze"]
    logs = subset(PRIVATE / arm / "exam.jsonl.gz", info["readings"]["exam"])
    grades = subset(PRIVATE / arm / "exam-grades.jsonl.gz", info["ledgers"]["exam"])
    groups = defaultdict(list)
    fam = defaultdict(lambda: defaultdict(dict))
    for q, x, y in zip(questions, logs, grades, strict=True):
        assert x["uid"] == q["id"] == y["id"]
        lang = q["language"]
        assert q["task"] == y["task"] == "numbers" and y["tag"] == lang
        unit = q["unit"]
        item = truth[unit, lang]
        op = item["operation"]
        length = item["length"]
        assert item["request"] == q["text"] and op == q["op"] and length == q["band"]
        ans = item["answer"]
        s, tag = classify(x["answer"], ans)
        assert (tag == "exact") == y["grades"]["writer"]["exact"]
        assert (tag in ("wrong_number", "exact")) == y["grades"]["writer"]["numeric"]
        for k in ("all", op, length, op + "/" + length):
            groups[k + "/" + lang].append((s, tag, ans))
            assert lang not in fam[k][unit]
            fam[k][unit][lang] = (s, tag, ans)
    table = {k: tally(v) for k, v in sorted(groups.items())}
    for lang in ("en", "zh"):
        assert table["all/" + lang]["n"] == 640
        assert (
            table["all/" + lang]["outcomes"]["exact"]
            == r["statistics"]["numbers/" + lang]["sums"][arm]["exact"]
        )
    return dict(responses=table, families={k: pairs(list(v.values())) for k, v in sorted(fam.items())})


def main():
    start = time.perf_counter()
    cap = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::")[-1].strip().lstrip(
        "/"
    )
    quota, period = map(int, (cap / "cpu.max").read_text().split())
    assert (
        quota <= period
        and len(os.sched_getaffinity(0)) == 1
        and not os.environ.get("CUDA_VISIBLE_DEVICES")
    )
    assert int((cap / "memory.max").read_text()) <= 2**31 and not int(
        (cap / "memory.swap.max").read_text()
    )
    if DEST.exists() or digest(PUBLIC / "diagnosis.md") != PROTOCOL:
        raise ValueError("Need the fixed diagnostic")
    r = check(PUBLIC.parent / "retention/result.json", RETENTION)
    study = check(ROOT / "exams/replies.json", ROSTER)
    panel = ROOT / "chat/numbers-panel.json"
    assert study["pins"][str(panel)] == digest(panel)
    rows = check(LOCAL / "chat/numbers-panel.json", json.loads(panel.read_bytes())["cases"])
    labels = {(r["family"], r["language"]): r for r in rows}
    assert len(rows) == len(labels) == 1280
    questions = subset(LOCAL / "exams/open/material.jsonl.gz", study["questions"])
    arms = {k: compare(k, r, questions, labels) for k in ("address", "repeat", "dense", "shared")}
    cost = dict(
        cpu_seconds=time.process_time(),
        seconds=time.perf_counter() - start,
        peak_bytes=int((cap / "memory.peak").read_text()),
        swap_bytes=int((cap / "memory.swap.peak").read_text()),
    )
    assert cost["seconds"] < 120 and not cost["swap_bytes"]
    report = dict(
        protocol=PROTOCOL,
        code=digest(__file__),
        retention=RETENTION,
        roster=ROSTER,
        control=digest(panel),
        cases=len(rows),
        arms=arms,
        cost=cost,
    )
    with open(DEST, "x") as f:
        f.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print("terminal", digest(DEST))


if __name__ == "__main__":
    main()
