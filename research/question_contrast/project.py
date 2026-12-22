"""Project the two source images. No test answer is retained or scored."""

from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
import os

import numpy as np
from equisymbol.visual_dialogue import (
    contrast_input as view,
    surface,
    prompt,
    positioned,
)
from research.reading_field import fetch as upstream
from research.visual_dialogue import common as c, prepare
from . import study as s, corpus, fetch, paths

LISTS = ("lessons.jsonl.gz", "requests.jsonl.gz")


def candidate(q, alphabet):
    target = q["answer"]
    if not target:
        return None, "empty_target"
    try:
        labels = alphabet.encode(target) + (prompt.END,)
    except (ValueError, UnicodeError):
        return None, "unencodable"
    if len(labels) > s.HORIZON:
        return None, "over_length"
    assert len(labels) > 1
    return labels, None


def process_question(question, bank):
    if not question.strip():
        return {"error": "empty_question"}
    try:
        page, info = positioned.shape(question)
    except positioned.s.UnavailableOutline:
        return {"error": "unavailable_outline"}
    picture = page.image()
    try:
        encoded = bank.plane(picture, prompt.ASK)
    except ValueError:
        return {"error": "grid"}
    return dict(plane=encoded, packet=page.fingerprint, **info)


def projections(records, bank):
    """Attach every requested RGB scene to one counted processor result."""
    provenance = {(p["name"], p["row"]): p for p in records}
    assert len(provenance) == len(records)
    if not records:
        return
    split = records[0]["name"].split("-")[0]
    for i, (key, _, original, img) in enumerate(corpus.photos(split, rows=provenance)):
        p = provenance.pop(key)
        assert (
            corpus.identity(img) == p["source"] and c.digest(original) == p["original"]
        )
        try:
            p["scene"] = bank.plane(img, prompt.PAGE)
        except ValueError:
            p["scene"] = None
        if (i + 1) % 512 == 0:
            print(split, "scenes", i + 1, bank.fp.tell(), flush=True)
    assert not provenance


def teach(fit, test, bank):
    alphabet = surface.partner().joint.alphabet
    eligible, miss = corpus.eligible(fit, test)
    order = corpus.alternate(eligible, len(eligible))
    offered = []
    attempted = 0
    # At most 4,096 accepted pages. Evaluate in round-robin order.
    # An entirely unusable question set does not consume a place.
    waiting = {lang: [] for lang in s.LANG}
    for p in order:
        waiting[p["lang"]].append(p)
    for pool in waiting.values():
        pool.reverse()
    while len(offered) < s.MAX_TRAIN and any(waiting.values()):
        for pool in waiting.values():
            if len(offered) >= s.MAX_TRAIN:
                break
            while pool:
                p = pool.pop()
                attempted += 1
                rows = []
                for q in p["questions"]:
                    target, error = candidate(q, alphabet)
                    if error:
                        miss[error] += 1
                        continue
                    data = process_question(q["q"], bank)
                    if "error" in data:
                        miss[data["error"]] += 1
                        continue
                    rows.append(
                        dict(key=q["key"], sha=q["sha"], mark=data, target=target)
                    )
                if rows:
                    p["examples"] = rows
                    offered.append(p)
                    break
                miss["no_target_or_question"] += 1
    projections(offered, bank)
    # An image without a grid would require continuing the round robin.
    # Fail before any fit in that event.
    if any(p["scene"] is None for p in offered):
        raise ValueError("A training scene requires explicit grid accounting")
    lessons = []
    for p in offered:
        for r in p["examples"]:
            r["turn"] = bank.turn(
                view.picture_turn(True), [p["scene"], r["mark"]["plane"]]
            )
        lessons.append({k: v for k, v in p.items() if k not in ("questions", "scene")})
    shuffled = [
        lessons[i] for i in np.random.default_rng(s.SEED).permutation(len(lessons))
    ]
    short = Counter(len(p["examples"]) for p in shuffled)
    members = [q for p in shuffled for q in p["examples"]]
    use = {v["sha"] for v in members}
    held = [q["sha"] for p in test for q in p["questions"]]
    report = dict(
        pages=len(shuffled),
        languages=Counter(p["lang"] for p in shuffled),
        questions=len(members),
        attempted=attempted,
        pages_by_questions=short,
        exclusions=miss,
        decisions=sum(len(q["target"]) for q in members),
        max_actions=max(len(q["target"]) for q in members),
        common_test_wordings=len(use & set(held)),
        test_occurrences=sum(k in use for k in held),
        identical_first_answers=sum(
            len(p["examples"]) == 2
            and p["examples"][0]["target"] == p["examples"][1]["target"]
            for p in shuffled
        ),
        paths=paths.audit(shuffled),
    )
    assert (
        report["pages"] == sum(short.values()) == len({p["source"] for p in shuffled})
    )
    assert not ({p["source"] for p in lessons} & {p["source"] for p in test})
    assert (
        report["paths"]["compared_pairs"] + report["identical_first_answers"]
        == short[2]
    )
    return shuffled, report


def request(bank, scene, printed, *, typed=None):
    if scene is None:
        return {"error": "scene_grid"}
    if typed is not None:
        try:
            return bank.turn(view.text_turn(typed), [scene])
        except ValueError:
            return {"error": "invalid_prompt"}
    if "error" in printed:
        return dict(error=printed["error"])
    return bank.turn(view.picture_turn(True), [scene, printed["plane"]])


def ask(test, bank):
    decisions = corpus.evaluation(test)
    projections(test, bank)
    requests = []
    missing = Counter()
    for p in test:
        for q in p["questions"]:
            note = decisions.get(
                q["key"], dict(first=None, paired=False, rank=None, donor=None)
            )
            mark = process_question(q["q"], bank)
            terms = dict(picture=request(bank, p["scene"], mark))
            if note["donor"] is not None:
                terms["typed"] = request(bank, p["scene"], None, typed=q["q"])
                donor = test[note["donor"]]
                assert donor["source"] != p["source"] and donor["lang"] == p["lang"]
                terms["exchange"] = request(bank, donor["scene"], mark)
            for key, value in terms.items():
                if "error" in value:
                    missing[key + "/" + value["error"]] += 1
            identity = {
                k: p[k]
                for k in ("lang", "i", "source", "publisher", "name", "row", "original")
            }
            requests.append(
                dict(
                    identity,
                    key=q["key"],
                    sha=q["sha"],
                    **note,
                    variants=terms,
                    mark=mark,
                )
            )
    assert len(requests) == len({v["key"] for v in requests})
    return requests, dict(
        requests=len(requests),
        pairs=Counter(v["lang"] for v in requests if v["paired"] and v["first"] == 0),
        extra=Counter(v["lang"] for v in requests if v["donor"] is not None),
        calls=Counter(key for v in requests for key in v["variants"]),
        missing=missing,
    )


def display(questions):
    summary = {}
    for lang in s.LANG:
        items = [q for language, q in questions if language == lang]
        valid = [v for v in items if "error" not in v]
        summary[lang] = dict(
            attempted=len(items),
            shaped=len(valid),
            joins=sum(v["joins"] for v in valid),
            join_rows=sum(v["joins"] > 0 for v in valid),
            clusters=sum(v["clusters"] for v in valid),
            rtl=sum(v["rtl"] for v in valid),
            fonts=sorted({f for v in valid for f in v["fonts"]}),
        )
    return summary


def processor():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoProcessor

    spec = upstream.spec()
    for name, record in spec["files"].items():
        if not name.endswith(".safetensors"):
            upstream.verify(upstream.SOURCE / name, record)
    proc = AutoProcessor.from_pretrained(upstream.SOURCE, local_files_only=True)
    prepare.address(proc)
    return proc


def project(out):
    fetch.authenticate()
    test = corpus.manifest("test")
    fit = corpus.manifest("train")
    population = {
        split: corpus.census(rows) for split, rows in (("train", fit), ("test", test))
    }
    collisions = corpus.links(fit, test)
    with (out / "surfaces").open("xb") as f:
        bank = prepare.Store(processor(), f)
        lessons, training = teach(fit, test, bank)
        requests, evaluation = ask(test, bank)
        size = f.tell()
    training["shaping"] = display(
        [(p["lang"], q["mark"]) for p in lessons for q in p["examples"]]
    )
    evaluation["shaping"] = display([(v["lang"], v["mark"]) for v in requests])
    files = {
        f: c.rows(out / f, rows)
        for f, rows in zip(LISTS, (lessons, requests), strict=True)
    }
    files["surfaces"] = c.sha(out / "surfaces")
    return dict(
        population=population,
        collisions=collisions,
        training=training,
        evaluation=evaluation,
        original=fetch.FILES,
        revision=fetch.REV,
        files=files,
        raw=bank.raw,
        occupied=size,
        distinct=len(bank.catalog),
        printer={k: v for k, v in positioned.s.versions().items() if k != "cell_width"}
        | dict(
            family=positioned.FONT,
            size=positioned.PX,
            width=positioned.WIDTH,
            border=positioned.BORDER,
        ),
    )


def main():
    start = s.begin("data")
    if s.FOLDER.exists():
        raise FileExistsError("Inputs already prepared")
    binding = s.bind(
        s.R / "project.py",
        s.R / "corpus.py",
        s.R / "paths.py",
        *prepare.CODE,
        upstream.PATH,
        "research/reading_field/fetch.py",
    )
    with TemporaryDirectory(dir=s.W) as tmp:
        out = Path(tmp) / "inputs"
        out.mkdir(mode=0o700)
        meta = project(out)
        for path, h in meta["files"].items():
            c.check(out / path, h)
        c.verify(binding)
        out.rename(s.FOLDER)
        s.publish("data", start, binding, **meta)


if __name__ == "__main__":
    main()
