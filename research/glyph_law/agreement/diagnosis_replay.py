"""Independent family recount from the frozen arithmetic prompts and answer files."""

from collections import defaultdict
from pathlib import Path
import gzip
from hashlib import sha256
from itertools import groupby
import json
import os
from time import perf_counter

HOME = Path("evidence/stream-v1/page-encoder/writing/glyph-law/agreement/")
LOCAL = Path(".local/stream-v1")
PIN = "d8557d5e88aeafe36dde55302a464cf259ceaa3bde4194b43a476b2255911330"


def load(f, pin=None):
    raw = f.read_bytes()
    if not __debug__ or (pin is not None and sha256(raw).hexdigest() != pin):
        raise ValueError("Reference digest mismatch")
    return json.loads(raw)


def runs(text):
    return ["".join(g) for digit, g in groupby(text, key=lambda x: "0" <= x <= "9") if digit]


def get(raw, h):
    assert sha256(raw.read_bytes()).hexdigest() == h
    with gzip.open(raw) as f:
        for line in f:
            yield json.loads(line)


def run():
    start = perf_counter()
    cap = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::")[-1].strip().lstrip(
        "/"
    )
    q, t = map(int, (cap / "cpu.max").read_text().split())
    assert q <= t and len(os.sched_getaffinity(0)) == 1 and not os.environ.get("CUDA_VISIBLE_DEVICES")
    assert int((cap / "memory.max").read_text()) <= 2**31 and not int(
        (cap / "memory.swap.max").read_text()
    )
    doc = load(HOME / "diagnosis.json", PIN)
    ctl = load(Path("evidence/stream-v1/chat/numbers-panel.json"), doc["control"])
    reg = load(Path("evidence/stream-v1/exams/replies.json"), doc["roster"])
    ret = load(HOME.parent / "retention/result.json", doc["retention"])
    families = load(LOCAL / "chat/numbers-panel.json", ctl["cases"])
    facts = {r["request"]: r for r in families}
    assert len(facts) == 1280
    inputs = {
        r["id"]: facts[r["text"]]
        for r in get(LOCAL / "exams/open/material.jsonl.gz", reg["questions"])
        if r["task"] == "numbers"
    }
    assert len(inputs) == len(families)
    tests = 0
    for name, data in doc["arms"].items():
        file = HOME.parent / "retention" / (name + "-reading.json")
        h = load(file, ret["readbacks"][name])
        root = LOCAL / "page-encoder/writing/glyph-law/readback" / name
        replies = {
            r["uid"]: r["answer"]
            for r in get(root / "exam.jsonl.gz", h["readings"]["exam"])
            if r["uid"] in inputs
        }
        assert replies.keys() == inputs.keys()
        cases = []
        for uid, r in replies.items():
            f = inputs[uid]
            part = ("all", f["operation"], f["length"], f["operation"] + "/" + f["length"])
            a = r["raw"].strip()
            good = r["stop"] == "eos" and r["valid"]
            vals = runs(a)
            y = f["answer"]
            ok = good and a == y
            number = good and not ok and vals == [a]
            cat = (
                "bad_end"
                if not good
                else "exact"
                if ok
                else "wrong_number"
                if number
                else "contains"
                if y in vals
                else "other"
            )
            cases.append((uid, part, f, a, y, cat))
        for k, g in data["responses"].items():
            tag, lang = k.rsplit("/", 1)
            cohort = [x for x in cases if tag in x[1] and x[2]["language"] == lang]
            assert len(cohort) == g["n"]
            wrong = [(x[3], x[4]) for x in cohort if x[5] == "wrong_number"]
            assert g["outcomes"] == {v: sum(x[5] == v for x in cohort) for v in g["outcomes"]}
            assert g["wrong"] == dict(
                first=sum(a[0] == b[0] for a, b in wrong),
                last=sum(a[-1] == b[-1] for a, b in wrong),
                width=sum(len(a) == len(b) for a, b in wrong),
            )
            assert g["run_upper"] == sum(x[5] in ("contains", "exact") for x in cohort)
            tests += 1
        for tag, g in data["families"].items():
            by = defaultdict(dict)
            for uid, part, f, a, y, cat in cases:
                if tag in part:
                    by[f["family"]][f["language"]] = (a, cat == "exact")
            c = dict.fromkeys(g, 0)
            for pair in by.values():
                p, b = pair["en"]
                r, d = pair["zh"]
                c["families"] += 1
                c["both"] += b * d
                c["neither"] += (1 - b) * (1 - d)
                c["only_en"] += b * (1 - d)
                c["only_zh"] += d * (1 - b)
                c["same"] += int(p == r)
                c["same_neither"] += int(p == r) * (1 - b) * (1 - d)
            assert c == g
            tests += 1
    dt = perf_counter() - start
    assert tests == 240 and dt < 120 and int((cap / "memory.swap.peak").read_text()) == 0
    out = HOME / "diagnosis_replay.json"
    rec = dict(
        diagnosis=PIN,
        checker=sha256(Path(__file__).read_bytes()).hexdigest(),
        answers=len(inputs) * 4,
        groups=tests,
        seconds=dt,
        peak_bytes=int((cap / "memory.peak").read_text()),
        swap_bytes=0,
    )
    with out.open("x") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
    print("terminal", sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    run()
