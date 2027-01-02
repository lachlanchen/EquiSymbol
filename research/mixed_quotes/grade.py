"""Join the closed outputs to the real texts and to the hidden ink positions."""

from collections import Counter
import sys
from unicodedata import normalize
from zipfile import ZipFile

import numpy as np
from research.ink_in_context import compose, press
from . import print_pages, read, write, reopen, study as s
from .study import c

DETAIL = "grades.gz"
ARMS = write.ARMS
DRAWS = 10000
COMPARISONS = ("writer", "before", "after")
CODE = [*reopen.CODE, s.R / "grade.py"]


def compact(text):
    return "".join(normalize("NFKC", text).split())


def true_position(reference, row):
    goal = reference["ink"][0]
    found = [i for i, box in enumerate(row["boxes"]) if box == goal]
    assert len(found) < 2
    return found[0] if found else None


def success(output, gold, drawing, slot, row):
    if output["status"] != "answer" or not output["packet"] or not output["quote"]:
        return False, False
    lo, hi = output["interval"]
    if drawing:
        ok = (
            slot is not None
            and output["stop"] in ("eos", "single_selection")
            and output["glyphs"] == 1
            and output["packet"] == output["quote"]
            and hi == lo + 1
            and lo == row["positions"][slot]
            and output["text"] == "\ufffc"
        )
        return ok, ok
    text = output["text"]
    if output["stop"] != "eos" or "\ufffc" in text or not compact(text):
        return False, False
    return compact(text) == compact(gold["answer"]), text == gold["answer"]


def score_one(gold, row, x):
    assert gold["photo"] == row["photo"] == x["photo"]
    drawing = gold["mark"] == x["j"]
    slot = true_position(gold, row)
    deployed = x["status"] == "complete"
    result = {}
    for name in ARMS:
        output = x["arms"][name]
        value = x["gates"].get(name)
        index = value["index"] if value else None
        direct = index is not None
        ok, literal = success(output, gold, drawing, slot, row)
        prob = value["distribution"][0] if value else 1.0
        result[name] = dict(
            exact=ok,
            literal=literal,
            direct=direct,
            stopped=output["stop"] in ("eos", "single_selection"),
            eos=output["stop"] == "eos",
            capped=output["stop"] == "limit",
            empty=not output["packet"],
            correct_medium=deployed and (direct == drawing),
            correct_action=deployed
            and (direct and slot == index if drawing else not direct),
            changed=output != x["arms"]["writer"],
            from_writer=ok and not direct,
            unlabelled=bool("\ufffc" in output["text"]),
            writer_p=float(prob) if deployed else None,
        )
    return dict(
        j=x["j"],
        drawing=drawing,
        decided=deployed,
        proposed=x["products"] is not None,
        arms=result,
    )


def verify_labels(archive, gold):
    assert len(gold["ink"]) == 3 and compact(gold["answer"])
    a = compose.ink(compose.get(archive, gold["photo"]))
    for slot in gold["ink"]:
        region = press.chip(a, slot["rect"])
        assert press.signature(region) == slot["key"]
        assert tuple(press.tight(region)) == (0, 0, region.shape[1], region.shape[0])


def combine(i, pages, results, targets, archive):
    assert len(pages) == len(targets) == 2 and len(results) == 4
    left, right = targets
    for k in ("source", "lang", "group"):
        assert left[k] == right[k]
    assert [v["key"] for v in left["ink"]] == [v["key"] for v in right["ink"]]
    assert left["answer"] == right["replaced"] and right["answer"] == left["replaced"]
    entries = []
    for j, (row, gold) in enumerate(zip(pages, targets, strict=True)):
        assert gold["index"] == i and gold["mark"] == gold["printing"] == j
        verify_labels(archive, gold)
        items = results[2 * j : 2 * j + 2]
        assert [a["j"] for a in items] == [0, 1]
        trials = [score_one(gold, row, x) for x in items]
        entries.append(
            dict(
                camera=row["route"],
                matched=row["route"] == ("zh" if gold["lang"] == "zh" else "latin"),
                source=row["photo"],
                located=true_position(gold, row) is not None,
                distractors=sum(box in row["boxes"] for box in gold["ink"][1:]),
                repeated=gold["repeated"],
                elsewhere=gold["elsewhere"],
                extras=sum(box not in gold["ink"] for box in row["boxes"]),
                requests=trials,
            )
        )
    lang = left["lang"]
    return dict(
        ordinal=i,
        lang=lang,
        script="zh" if lang == "zh" else "latin",
        family=left["group"],
        pages=entries,
    )


def cluster(groups, matrix):
    index, ids = np.unique(groups, return_inverse=True)
    n = len(index)
    sums = np.zeros((n, matrix.shape[1]), np.int64)
    np.add.at(sums, ids, matrix)
    weights = np.bincount(ids)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    draws = rng.integers(n, size=(DRAWS, n), dtype=np.int64)
    total = weights[draws].sum(1)
    return {
        k: dict(
            effect=float(v.mean()),
            gains=int((v > 0).sum()),
            losses=int((v < 0).sum()),
            interval=np.percentile(sums[draws, i].sum(1) / total, [2.5, 97.5]).tolist(),
        )
        for i, (k, v) in enumerate(zip(COMPARISONS, matrix.T, strict=True))
    }


def rates(questions, name):
    events = [r["arms"][name] for r in questions]
    c = Counter()
    for x in events:
        for k, v in x.items():
            if k != "writer_p":
                c[k] += int(v)
    proba = [x["writer_p"] for x in events if x["writer_p"] is not None]
    return dict(
        c,
        n=len(questions),
        controlled=sum(x["proposed"] for x in questions),
        measured=len(proba),
        writer_mean=float(np.mean(proba)) if proba else None,
    )


def tab(rows):
    pages = [p for x in rows for p in x["pages"]]
    qs = [q for p in pages for q in p["requests"]]

    def good(page, k):
        return all(a["arms"][k]["exact"] for a in page["requests"])

    joint = {k: [int(all(good(p, k) for p in r["pages"])) for r in rows] for k in ARMS}

    def fraction(k, b):
        return rates([q for q in qs if q["drawing"] == b], k)

    curves = np.stack(
        [np.subtract(joint["change"], joint[k]) for k in COMPARISONS], axis=1
    )
    families = [r["family"] for r in rows]
    return dict(
        cases=len(rows),
        families=len(set(families)),
        pages=len(pages),
        questions=len(qs),
        recognized=sum(x["matched"] for x in pages),
        chosen=Counter(x["camera"] for x in pages),
        located=sum(x["located"] for x in pages),
        distractors_found=sum(x["distractors"] for x in pages),
        extra=sum(x["extras"] for x in pages),
        both_found=sum(all(p["located"] for p in r["pages"]) for r in rows),
        repeated=sum(x["repeated"] for x in pages),
        elsewhere=sum(x["elsewhere"] for x in pages),
        paired=cluster(families, curves),
        arms={
            k: dict(
                all4=sum(joint[k]),
                both=sum(good(p, k) for p in pages),
                all=rates(qs, k),
                words=fraction(k, False),
                drawing=fraction(k, True),
                q0=rates([q for q in qs if q["j"] == 0], k),
                q1=rates([q for q in qs if q["j"] == 1], k),
                gains=sum(
                    q["arms"][k]["exact"] and not q["arms"]["writer"]["exact"]
                    for q in qs
                ),
                losses=sum(
                    q["arms"]["writer"]["exact"] and not q["arms"][k]["exact"]
                    for q in qs
                ),
            )
            for k in ARMS
        },
    )


def decide(group, replayed):
    r = group["arms"]["change"]
    n = r["words"]["n"]
    assert n == r["drawing"]["n"] == 676
    terms = dict(
        writer=group["paired"]["writer"]["interval"][0] > 0,
        question=group["paired"]["before"]["interval"][0] > 0,
        half_words=r["words"]["exact"] * 2 >= n,
        half_pictures=r["drawing"]["exact"] * 2 >= n,
        limited_loss=20
        * (group["arms"]["writer"]["words"]["exact"] - r["words"]["exact"])
        <= n,
        reopened=bool(replayed),
    )
    return dict(terms, recommend=all(terms.values()))


def main(pin):
    t, b = s.begin("result", *CODE, c.check(s.path("reopen"), pin))
    replay = s.read("reopen", pin)
    closure = s.read("write", replay["write"])
    assert (
        replay["totals"]["responses"] == 5408 and replay["source"] == closure["source"]
    )
    photos = s.read("print", closure["source"])
    pages = list(s.rows(s.read("read", closure["read"]), read.DATA))
    records = list(s.rows(closure, write.ROWS))
    targets = list(s.rows(photos, print_pages.LABELS))
    assert len(records) == 1352 and len(pages) == len(targets) == 676
    with ZipFile(s.file(photos, print_pages.DRAW)) as f:
        sample = [
            combine(
                i,
                pages[2 * i : 2 * i + 2],
                records[4 * i : 4 * i + 4],
                targets[2 * i : 2 * i + 2],
                f,
            )
            for i in range(338)
        ]
    groups = {"all": tab(sample)}
    for field in ("lang", "script"):
        for key in sorted(set(r[field] for r in sample)):
            groups[field + "-" + key] = tab([r for r in sample if r[field] == key])
    action = decide(groups["all"], replay["verified"])
    print(
        action,
        {name: row["all4"] for name, row in groups["all"]["arms"].items()},
        flush=True,
    )
    s.finish(
        "result",
        t,
        b,
        reopen=pin,
        write=replay["write"],
        read=replay["read"],
        source=closure["source"],
        seed=s.SEED,
        draws=DRAWS,
        groups=groups,
        decision=action,
        files={DETAIL: c.rows(s.W / DETAIL, sample)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
