"""Freeze compact-model comparison cases without answer or inference access."""

from __future__ import annotations
from collections import defaultdict
import hashlib
import json

from research.stream_legend import EVIDENCE, read, sha, write
from research.stream_exam_kit import load_rows
from research.stream_reply_roster import confirm, inputs, RAW_STIMULI, CAPS

OPEN = "000cb567e79794fe71b2ca89e5270b9ab7d961d01bafe2431b988ceb43b61319"
DEST = EVIDENCE / "portable"
FILE = DEST / "roster.json"
TASKS = ("numbers", "mgsm", "xquad", "translate", "mlqa", "grounded")


def rank(key):
    return hashlib.sha256(
        json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def select(task, cases, questions):
    grouped = defaultdict(list)
    for n, r in enumerate(cases):
        q = questions[r["id"]]
        assert q["task"] == task and "answers" not in q
        grouped[q["language"], q["unit"]].append(n)
    many = task in {"mlqa", "grounded"}
    result = []
    for lang in ("en", "zh"):
        rows = sorted((rank(["port1", task, k, u]), ids) for (k, u), ids in grouped.items() if k == lang)
        for group, indices in rows[: 4 if many else 8]:
            if many:
                assert len(indices) == 4
            for index in indices[: 4 if many else 1]:
                r = cases[index]
                x = questions[r["id"]]
                result.append(
                    dict(
                        group=group,
                        ordinal=index,
                        id=r["id"],
                        language=lang,
                        source=x["mode"],
                        task=task,
                        prompt=rank(r["prompt"]),
                        positions=len(r["prompt"]),
                        limit=CAPS[task],
                    )
                )
    return result


def roster():
    h = confirm(OPEN)
    questions = {q["id"]: q for q in load_rows(RAW_STIMULI, h["questions"])}
    assert len(questions) == h["total"]
    chosen = []
    for task in TASKS:
        chosen.extend(select(task, inputs(h, task, "native"), questions))
    assert len(chosen) == len({r["id"] for r in chosen}) == 128
    return dict(
        parent=OPEN,
        code=sha(__file__),
        protocol=sha(DEST / "plan.md"),
        width=sha(EVIDENCE / "width/decision.json"),
        precision=sha(EVIDENCE / "precision/decision.json"),
        cases=chosen,
    )


def get(pin):
    if not pin or sha(FILE) != pin or read(FILE) != roster():
        raise ValueError("Unexpected compact-model prompts")
    fixed = read(FILE)
    header = confirm(OPEN)
    lookup = {task: inputs(header, task, "native") for task in TASKS}
    return [
        dict(
            c,
            ids=lookup[c["task"]][c["ordinal"]]["prompt"],
            lost=lookup[c["task"]][c["ordinal"]]["lost"],
        )
        for c in fixed["cases"]
    ]


if __name__ == "__main__":
    if FILE.exists():
        raise FileExistsError(FILE)
    write(FILE, roster())
    rows = get(sha(FILE))
    print(sha(FILE), len(rows), sum(x["positions"] for x in rows), sum(x["lost"] > 0 for x in rows))
