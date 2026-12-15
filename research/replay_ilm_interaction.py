"""Separate, model-free check of every interaction score against its address."""

from pathlib import Path
from time import perf_counter
import gzip
import json
import hashlib
import sys
from collections import defaultdict
import numpy as np
from research.emit_stream_inline import cpu, receipt

OUT = Path("evidence/stream-v1/jepa/interactions")
DATA = Path(".local/stream-v1/jepa/interactions")
TRUTH = Path(".local/stream-v1/page-encoder/glance/swaps/rotation/external")
NAMES = ("interaction", "detached", "whole", "displaced")
SEEDS = {"external/zh": 606330, "external/en": 606329, "drop/en": 606331}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with gzip.open(p, "rb") as f:
        for row in f:
            yield json.loads(row)


def measure(rows, arm):
    left, right, ref, end = np.asarray(
        [(x["scores"][arm]["left"], x["scores"][arm]["right"], a, b) for x, a, b in rows]
    ).T
    start = left == ref
    width = right - left == end - ref
    inside = (left <= ref) & (right >= end)
    hit = start & width
    for ix, (x, a, b) in enumerate(rows):
        score = x["scores"][arm]
        assert x["slot"] == ix % 2
        assert (score["exact"], score["start"], score["width"], score["includes"]) == (
            hit[ix],
            start[ix],
            width[ix],
            inside[ix],
        )
    equal = (left[::2] == left[1::2]) & (right[::2] == right[1::2])
    both = hit.reshape((-1, 2)).all(1)
    return np.array(
        [
            hit.sum(),
            start.sum(),
            width.sum(),
            hit.all(),
            not hit.any(),
            both.sum(),
            (inside & ~hit).sum(),
            equal.sum(),
        ],
        np.int64,
    )


def check_panel(panel, original, tag):
    ids = sorted(original)
    gs = [original[k]["text"][0][0]["cluster"] for k in ids]
    code = sorted(set(gs))
    assert len(ids) == panel["articles"] and len(code) == panel["clusters"]
    assert panel["seed"] == SEEDS[tag]
    rng = np.random.default_rng(SEEDS[tag])
    sampled = rng.integers(0, len(code), size=(10000, len(code)))
    names = ["pictures", "erased", "text", "complete", "pairs", "adjusted"]
    diffs = []
    arm_data = []
    for arm in NAMES:
        t = panel["totals"][arm]
        x = {}
        for mode in names[:3]:
            x[mode] = np.stack([measure(original[i][mode], arm) for i in ids])
            cols = ("exact", "start", "width", "complete", "none", "pairs", "partial", "same_address")
            assert dict(zip(cols, x[mode].sum(0), strict=True)) == t[mode]
        q = x["pictures"][:, 0]
        z = x["erased"][:, 0]
        assert t["adjusted"] == (q - z).sum()
        data = np.column_stack(
            [q, z, x["text"][:, 0] * 4, x["pictures"][:, 3] * 8, x["pictures"][:, 5] * 2, q - z]
        )
        arm_data.append(data)
    for arm, d in zip(NAMES[1:], arm_data[1:], strict=True):
        delta = arm_data[0] - d
        p = panel["paired"][arm]
        sums = np.array([delta[[k == label for k in gs]].sum(0) for label in code])
        sizes = np.asarray([gs.count(label) for label in code])
        denom = sizes[sampled].sum(1) * 8
        for i, key in enumerate(names):
            datum = p[key]
            column = delta[:, i]
            assert datum["gain"] == np.count_nonzero(column > 0) and datum["loss"] == np.count_nonzero(
                column < 0
            )
            assert datum["delta"] == column.mean() / 8
            if len(ids) >= 24:
                b = sums[:, i][sampled].sum(1) / denom
                limits = np.quantile(b, [0.025, 0.975])
                diffs.extend(abs(limits - [datum["lower"], datum["upper"]]))
            else:
                assert datum["lower"] is datum["upper"] is None
    return dict(
        groups=len(ids),
        clusters=len(code),
        checked_totals=len(NAMES) * 25,
        intervals=len(diffs) // 2,
        drift=float(max(diffs, default=0)),
    )


def main(pin):
    t = perf_counter()
    owner = cpu()
    target = OUT / "recount.json"
    assert __debug__ and not target.exists()
    p = OUT / "result.json"
    assert sha(p) == pin
    r = json.loads(p.read_text())
    assert sha(OUT / "freeze.json") == r["freeze"] and sha(OUT / "verified.json") == r["audit"]
    freeze = json.loads((OUT / "freeze.json").read_text())
    assert sha(DATA / "scores.gz") == r["scores"]
    panels = {tag: defaultdict(lambda: defaultdict(list)) for tag in SEEDS}
    scored = defaultdict(list)
    for row in read(DATA / "scores.gz"):
        scored[row["collection"]].append(row)
    inputs = {}
    for key, directory in {"external": TRUTH, "drop": TRUTH / "drop"}.items():
        printed = DATA / "answers" / key / "answers.jsonl.gz"
        labels = directory / "input" / "answers.gz"
        clusters = directory / "input" / "addresses.gz"
        inputs[key] = [sha(x) for x in (printed, labels, clusters)]
        assert inputs[key][0] == freeze["panels"][key]["files"][printed.name]
        addresses = list(read(clusters))
        for item, ans, v in zip(read(labels), read(printed), scored[key], strict=True):
            assert ans["index"] == item["index"] == v["index"]
            assert all(v[a] == item[a] for a in ("mode", "lang", "turn", "blank", "slot", "group"))
            assert v["cluster"] == addresses[v["group"]]["cluster"]
            for name in NAMES:
                z = ans["arms"][name]
                b = v["scores"][name]
                assert (b["left"], b["right"], b["sha"]) == (z["left"], z["right"], z["sha256"])
            kind = "erased" if v["blank"] else "pictures" if v["mode"] == "four" else "text"
            panels[key + "/" + v["lang"]][v["group"]][kind].append((v, item["start"], item["end"]))
    checked = {tag: check_panel(r["paired"][tag], panels[tag], tag) for tag in SEEDS}
    assert sum(c["groups"] for c in checked.values()) == 256
    assert max(c["drift"] for c in checked.values()) < 1e-12
    assert sum(map(len, scored.values())) == 4608
    cost = receipt(owner, t)
    out = dict(
        assessment=pin,
        code=sha(Path(__file__)),
        inputs=inputs,
        checked=checked,
        answers=18432,
        cost=cost,
    )
    target.write_text(json.dumps(out, sort_keys=True, indent=2) + "\n")
    print(sha(target), checked, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
