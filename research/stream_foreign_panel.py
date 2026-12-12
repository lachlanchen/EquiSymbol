"""Lock request membership only after the native and assisted systems close.

The indexer accesses just the group fields of the original key. Its output is
a list of integer offsets. No fields from the key are forwarded to a decoder.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import sys
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from research.grade_stream_interleaved import keyed
from research.stream_interleaved_panel import ATLAS, KEY
from research.stream_foreign_material import PUBLIC, LOCAL, ARMS
from research.stream_foreign_features import RESULT as OBSERVATIONS
from research.train_stream_foreign import TRAINING, auth, files, bindings

FOLD = LOCAL / "test"
PANEL = PUBLIC / "panel.json"
REQUESTS = FOLD / "offsets.json"
K = 128
LIMIT = 64
STUDY = {
    "hand": ("different", "exchange", "identical", "reorder"),
    "history": ("single", "single_swap", "ordered", "reverse", "exchange"),
    **{
        f"{lang}-{kind}": (kind + "0", kind + "1") for lang in ("en", "zh") for kind in ("part", "whole")
    },
}
FIELDS = ("id", "group", "language", "task", "variant", "cluster")


def kind(r):
    t = r["task"]
    if t == "reading":
        if not r["variant"] or r["variant"][-1] not in "01":
            raise ValueError("missing reading condition")
        return r["language"] + "-" + r["variant"][:-1]
    return t


def choose(source, k=K):
    if k < 1:
        raise ValueError("bad group quota")
    groups = {s: {} for s in STUDY}
    guests = {}
    by_article = defaultdict(set)
    subjects = defaultdict(set)
    rows = []
    for no, item in enumerate(source):
        row = {field: item[field] for field in FIELDS}
        if row["id"] != no or row["language"] not in ("zh", "en"):
            raise ValueError("wrong ordering")
        s = kind(row)
        if s not in STUDY or row["variant"] not in STUDY[s]:
            raise ValueError("unexpected condition")
        key = row["group"]
        if guests.setdefault(key, (s, row["cluster"])) != (s, row["cluster"]):
            raise ValueError("condition crossed groups")
        groups[s].setdefault(key, []).append(row["variant"])
        if row["task"] == "reading":
            parts = key.split("-")
            if len(parts) != 5 or parts[:3] != ["reading", *s.split("-")]:
                raise ValueError("unexpected reading identity")
            by_article[(row["language"], parts[3])].add(row["cluster"])
        rows.append((s, key))
    if any(len(v) != 1 for v in by_article.values()):
        raise ValueError("check article titles before paired resampling")
    use = set()
    for name, items in groups.items():
        if not items or any(tuple(v) != STUDY[name] for v in items.values()):
            raise ValueError("missing or incomplete groups")
        for g in list(items)[:k]:
            use.add(g)
            subjects[name].add(guests[g][1])
    indices = [i for i, (_, key) in enumerate(rows) if key in use]
    info = {
        "all_requests": len(rows),
        "selected": len(indices),
        "eligible": {s: len(g) for s, g in groups.items()},
        "groups": {s: min(k, len(g)) for s, g in groups.items()},
        "clusters": {s: len(g) for s, g in subjects.items()},
        "requests": dict(Counter(rows[i][0] for i in indices)),
    }
    return indices, info


def signatures():
    return {
        p: sha(p)
        for p in (
            "research/stream_foreign_panel.py",
            "research/grade_stream_interleaved.py",
            "evidence/stream-v1/local-vocabulary/plan.md",
            "evidence/stream-v1/local-vocabulary/protocol.md",
        )
    }


def permit(native, direct, handles):
    frozen, panel = keyed(native)
    info = []
    for a, pin in zip(ARMS, (direct, handles), strict=True):
        file, weights = files(a)
        if not pin or sha(file) != pin:
            raise ValueError("wrong terminal adapter")
        rec = read(file)
        fit = auth(rec["preflight"])
        if (
            rec["arm"] != a
            or rec["training"] != TRAINING
            or rec["observations"] != fit["observations"]
            or rec["updates"] != fit["plan"]["updates"]
            or rec["plan"] != fit["plan"]
            or rec["bindings"] != bindings()
            or sha(weights) != rec["weights"]
            or rec["resources"]["swap"] != 0
            or rec["parameters"] > 2500000
        ):
            raise ValueError("unauthenticated training or resources")
        info.append(rec)
    for field in ("preflight", "training", "plan", "base", "observations", "updates"):
        if info[0][field] != info[1][field]:
            raise ValueError("pair not matched")
    if read(OBSERVATIONS)["atlas"] != panel["authorized"][str(ATLAS)]:
        raise ValueError("different stroke models")
    return frozen, panel


def compute(native, direct, handles):
    frozen, panel = permit(native, direct, handles)
    if PANEL.exists() or REQUESTS.exists():
        raise FileExistsError(PANEL)
    indices, counts = choose(load_rows(KEY, panel["private"]))
    if counts["all_requests"] != panel["n"]:
        raise ValueError("incomplete earlier cohort")
    write(REQUESTS, indices)
    write(
        PANEL,
        dict(
            native=native,
            training=dict(direct=direct, handles=handles),
            sources=frozen["requests"],
            atlas=sha(ATLAS),
            offsets=sha(REQUESTS),
            counts=counts,
            groups_per_stratum=K,
            limit=LIMIT,
            bindings=signatures(),
        ),
    )
    print("membership", sha(PANEL), counts)


def verify(pin):
    if not pin or sha(PANEL) != pin:
        raise ValueError("wrong cohort")
    q = read(PANEL)
    frozen, panel = permit(q["native"], **q["training"])
    if (
        q["bindings"] != signatures()
        or q["sources"] != frozen["requests"]
        or q["offsets"] != sha(REQUESTS)
        or q["limit"] != LIMIT
        or q["atlas"] != sha(ATLAS)
        or q["groups_per_stratum"] != K
    ):
        raise ValueError("cohort drift")
    indices = read(REQUESTS)
    if (
        sorted(set(indices)) != indices
        or not indices
        or indices[0] < 0
        or indices[-1] >= panel["n"]
        or len(indices) != q["counts"]["selected"]
    ):
        raise ValueError("invalid membership")
    return q, panel, indices


if __name__ == "__main__":
    compute(*sys.argv[1:])
