"""Bind optical answers and bilingual requests before fitting. No runtime imports this module."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import cv2

from research.stream_pointer_sources import (
    D,
    P,
    SOURCE,
    RAW,
    selected,
    acquire,
    propose,
    read,
    write,
    sha,
)
from research.stream_pointer_questions import questions
from research.stream_caption_pages import MANIFEST as OLD, labeled

PIN = "5e4d1d718cb9da80bbfb5f3f7b082c000eea181c1b92aec22036344115db07a1"
LABELS = "d2e260f92f390709b5afd444b5a5d7ca99734d66919bbcf80982b30b735878d6"
PROPOSALS = "9ffefe7d02021ef235aefb9b071a4c94c1246ecc3abd5c825145e72e87c7d146"
CORRECTED = "81655f29b61e847ea48187f49d4bc88cd738295b03f4efac349348437783a7f6"
REFS = D / "reviews.json"
PATH = P / "questions.json"
PARTS = ("quiz", "test", "new")


def links():
    if sha(SOURCE) != PIN or sha(OLD) != LABELS or sha(RAW) != PROPOSALS or sha(REFS) != CORRECTED:
        raise ValueError("Wrong page certification")
    return {
        str(p): sha(p)
        for p in (
            SOURCE,
            OLD,
            P / "questions.md",
            P / "plan.md",
            Path("research/stream_pointer_questions.py"),
            Path("research/review_stream_pointer.py"),
        )
    }


def fresh():
    if sha(REFS) != CORRECTED:
        raise ValueError("Altered visual reference")
    for r, b in zip(selected(PIN), read(REFS), strict=True):
        assert r["id"] == b["id"] and r["png"] == b["png"]
        yield r, b["marks"]


def reference(part):
    if part == "quiz":
        yield from fresh()
    elif part in ("test", "new"):
        yield from labeled(part, LABELS)
    else:
        raise ValueError("Unknown sample")


def target(labels, tags):
    if tags is None:
        return tuple(range(len(labels)))
    chosen = []
    for tag in tags:
        for j, word in enumerate(labels):
            if tag == word and j not in chosen:
                chosen.append(j)
                break
    return tuple(chosen)


def sealed(pin):
    if not pin or sha(PATH) != pin or read(PATH)["bindings"] != links():
        raise ValueError("Unverified reviewed roster")
    return read(PATH)


def task():
    if PATH.exists():
        raise FileExistsError(PATH)
    cv2.setNumThreads(1)
    bindings = links()
    changed = []
    deleted = adjusted = 0
    for (r, anns), pro in zip(fresh(), read(RAW), strict=True):
        img = acquire(r)
        assert propose(r, img) == pro
        a = [k["box"] for k in pro["hits"]]
        if a != [q[0] for q in anns]:
            changed.append(r["ordinal"])
            deleted += len(a) - len(anns)
            adjusted += sum(b not in a for b, o in anns)
    assert len(changed) == 1
    out = {}
    prompts = set()
    for part in PARTS:
        counts = Counter()
        found = Counter()
        panel = []
        earlier = Counter()
        for i, (r, hits) in enumerate(reference(part)):
            w, h = r["size"]
            assert hits and all(0 <= l < x <= w and 0 <= t < y <= h for (l, t, x, y), s in hits)
            assert all(a[1] + a[3] < b[1] + b[3] for (a, _), (b, _) in zip(hits, hits[1:]))
            labels = [s for box, s in hits]
            counts.update(labels)
            earlier["old_rows" if r.get("text_rows") else "other"] += 1
            for q in questions(i):
                positions = target(labels, q["labels"])
                found[q["kind"] + str(len(positions))] += 1
                prompts.add(q["question"])
                panel.append([r["id"], q["prompt"], positions])
        out[part] = dict(
            pages=i + 1,
            marks=sum(counts.values()),
            labels=counts,
            queries=len(panel),
            counts=found,
            exposure=earlier if part == "quiz" else None,
            selection=hashlib.sha256(json.dumps(panel, separators=(",", ":")).encode()).hexdigest(),
        )
    write(
        PATH,
        dict(
            bindings=bindings,
            panels=out,
            unique_prompts=len(prompts),
            reviews=CORRECTED,
            candidates=PROPOSALS,
            corrected_scans=len(changed),
            boxes_deleted=deleted,
            boxes_changed=adjusted,
            note="Every original column inspected on a contact sheet. Selected ambiguous headings and one correction rechecked at scan scale. Visual review by a model, without independent human verification.",
        ),
    )
    print(sha(PATH), len(prompts), out["quiz"]["counts"])


if __name__ == "__main__":
    task()
