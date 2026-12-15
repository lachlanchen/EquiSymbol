"""Shared visual trial for a variable set of readers on the same anonymous page.

Capture, label-free audit and scoring are distinct entry points. A study owns
the release directory, file hashes, timing, contrasts and reference gate.
"""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from research import (
    emit_ilm_contest as original,
    check_external_drawing as base,
    grade_external_drawing as prior,
)
from research.ilm_biography_data import check, sha
from research.stream_exam_kit import save_rows

prev = base.prev
run = original.run


def require_names(names):
    if (
        not names
        or len(names) != len(set(names))
        or any(not n.isascii() or not n.isidentifier() for n in names)
    ):
        raise ValueError("Use distinct simple model names")


def filenames(names):
    require_names(names)
    return {"answers.zip", "answers.jsonl.gz", *(k + ".logits" for k in names)}


def capture(models, folder, sources):
    names = tuple(models)
    require_names(names)
    counts = Counter()
    seen = set()
    rows = []
    with ExitStack() as stack:
        z = stack.enter_context(ZipFile(folder / "answers.zip", "x", compression=ZIP_DEFLATED))
        files = {a: stack.enter_context((folder / (a + ".logits")).open("xb")) for a in names}
        for chunk in run.groups(sources):
            qs = [(q, p) for r, q, p in chunk]
            pending = [r | dict(arms={}, scores={}) for r, q, p in chunk]
            state = models[names[0]].observe(qs)
            for k, reader in models.items():

                def log(obs, scores, k=k, state=state, pending=pending):
                    assert obs is state
                    counts["legal"] += run.previous.store_logits(k, files[k], pending, scores)

                replies = reader.choose(qs, state, record=log)
                for row, out, (_, source) in zip(pending, replies, qs, strict=True):
                    row["arms"][k] = run.emit_row(out, k, source, z, seen)
                    counts[k] += 1
            rows.extend(pending)
            if not len(rows) % 768:
                print("answered", len(rows), flush=True)
    for i, r in enumerate(rows):
        assert r["index"] == i and set(r["arms"]) == set(r["scores"]) == set(names)
    save_rows(folder / "answers.jsonl.gz", rows)
    assert {k.name for k in folder.iterdir()} == filenames(names)
    return dict(
        requests=len(rows),
        unique=len(seen),
        counts=counts,
        files={k: sha(folder / k) for k in sorted(filenames(names))},
        bytes=sum(k.stat().st_size for k in folder.iterdir()),
    )


def check_ink(emission, key, release):
    data, report, folder, answers = emission.saved(key, release)
    steps = Counter()
    recovered = set()
    largest = 0.0
    tiles = ties = questions = 0
    with ExitStack() as stack:
        store = stack.enter_context(ZipFile(folder / "answers.zip"))
        files = {k: stack.enter_context((folder / (k + ".logits")).open("rb")) for k in emission.ARMS}
        for row, (spec, q, p) in zip(answers, data.inputs(emission.PINS[key]), strict=True):
            check(q == q.strip_labels() and p == p.strip_labels(), "anonymous")
            check(row == spec | dict(arms=row["arms"], scores=row["scores"]), "source")
            check(set(emission.ARMS) == set(row["arms"]) == set(row["scores"]), "all conditions")
            for name, item in row["arms"].items():
                check(name == item["arm"], "method")
                n, equal, err = prev.grade.check(store, p, item, files, row)
                largest = max(largest, err)
                steps["legal"] += n
                steps[name] += 1
                tiles += item["length"]
                ties += int(equal > 1)
                recovered.add(item["rgba"])
            questions += 1
        check(all(not f.read(1) for f in files.values()), "all arrays")
        check(
            len(store.namelist()) == len(recovered) == report["unique"]
            and recovered == set(store.namelist()),
            "all ink",
        )
    check(steps == report["counts"] and questions == report["requests"], "release")
    return dict(
        requests=questions,
        outputs=questions * len(emission.ARMS),
        counts=steps,
        cells=tiles,
        ties=ties,
        max_error=largest,
    )


def score_rows(emission, key, release):
    data, report, root, answers = emission.saved(key, release)
    source = data.checked(emission.PINS[key])
    docs = list(prior.audit.records(data, source, "addresses.gz"))
    assigned = prior.audit.records(data, source, "answers.gz")
    with ExitStack() as stack:
        files = {k: stack.enter_context((root / (k + ".logits")).open("rb")) for k in emission.ARMS}
        for row, truth in zip(answers, assigned, strict=True):
            check(row["index"] == truth["index"], "answer order")
            left, end = truth["start"], truth["end"]
            page = docs[truth["group"]]
            fields = {k: truth[k] for k in ("index", "group", "mode", "turn", "lang", "slot", "blank")}
            scores = {}
            for k in emission.ARMS:
                raw = files[k].read(row["sizes"][1] * 96 * 4)
                check(row["scores"][k] == sha256(raw).hexdigest(), "scores")
                z = np.frombuffer(raw, "<f4").reshape(-1, 96)
                ans = row["arms"][k]
                g = prior.outcomes(ans, left, end, z)
                scores[k] = {**g, "left": ans["left"], "right": ans["right"], "sha": ans["sha256"]}
            yield {**fields, "cluster": page["cluster"], "scores": scores}
        check(all(not f.read(1) for f in files.values()), "all arrays")
