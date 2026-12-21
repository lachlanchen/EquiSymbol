"""A new process verifies the checkpoint at update four for each scoring rule."""

import json
from math import fsum
from pathlib import Path
import sys

from equisymbol import sightline_model as app
from equisymbol.visual_dialogue import (
    lesson,
    lesson_data,
    lesson_training as fit,
    lesson_state as state,
)
from research.ink_prediction import study as prior
from research.visual_dialogue import common as c
from . import study as s, prepare


def verify_prior(weight):
    doc = prior.read("fit-ink", weight)
    expected = app.ADAPTATIONS["ink"]
    assert doc["weights"] == expected[0] and doc["trainable"] == expected[1]
    return doc


def enroll(source):
    data = s.read(prepare.STAGE, source)
    lessons = lesson_data.Source(c.check(prepare.TRAIN, data["collection"]))
    if lessons.identity != data["training"]["collection"]:
        raise ValueError("Changed lessons")
    records = list(
        c.consume(prepare.EVAL.parent / "training.jsonl.gz", data["selection"])
    )
    assert len(lessons) == len(records) == data["training"]["examples"]
    assert len(set(x["rgb"] for x in records)) == len(records)
    assert [x["rank"] for x in records] == sorted(prepare.rank(r) for r in records)
    for row, item in zip(lessons.rows, records, strict=True):
        assert row.files == {"page": item["source"]}
        info = lesson_data.parse(
            (
                c.orjson.dumps(
                    dict(
                        question=item["question"],
                        answer=item["answer"],
                        page=item["source"],
                        phrase=True,
                    ),
                    option=c.orjson.OPT_SORT_KEYS,
                )
            )
        )
        # Check the actual JSON representation used by the user-facing entry point.
        text = (json.dumps(info, sort_keys=True, ensure_ascii=False) + "\n").encode()
        assert c.digest(text) == row.line
    return lessons


def audit(steps, size, stop):
    plan = fit.Settings().plan(size)
    assert len(steps) == stop <= len(plan)
    for index, r in enumerate(steps, 1):
        assert r["step"] == index and r["rate"] == lesson.rate(
            index, len(plan), fit.Settings.peak
        )
        assert (
            r["answers"] == len(plan[index - 1]) == 16
            and r["actions"] >= 2 * r["answers"]
        )
        assert (
            0 <= r["correct"] <= r["actions"]
            and 0 <= r["distance"] <= 1.000001
            and r["norm"] >= 0
        )
    return dict(
        updates=len(steps),
        examples=sum(x["answers"] for x in steps),
        actions=sum(x["actions"] for x in steps),
        correct=sum(x["correct"] for x in steps),
        mean_nll=fsum(x["nll"] for x in steps) / stop,
        mean_distance=fsum(x["distance"] for x in steps) / stop,
        gradient_clips=sum(x["norm"] > 1.0 for x in steps),
    )


def check_pause(receipt, source, weight, arm):
    before = s.read(s.phase(arm, "pause"), receipt)
    assert before["arm"] == arm
    assert before["source"] == source and before["ink"] == weight
    rec = before["run"]
    assert rec["completed"] == s.STEPS_FIRST and rec["status"] == "paused"
    return before


def announce(x):
    print(
        x["step"],
        x["total"],
        round(x["nll"], 5),
        round(x["distance"], 5),
        x["actions"],
        round(x["elapsed_s"], 2),
        flush=True,
    )


def main(arm, source, weight, stopped=None):
    resume = stopped is not None
    stage = s.phase(arm, "fit" if resume else "pause")
    score = "affinity" if arm == "continued" else "power"
    place = s.PRIVATE[arm]
    export = s.WEIGHTS[arm]
    start = s.enter(stage, gpu=True)
    bound = s.bind(
        s.R / "fit.py",
        s.R / "prepare.py",
        s.path(prepare.STAGE),
        prior.path("fit-ink"),
        prior.R / "study.py",
        Path("research/follow_ink/machine.py"),
        *s.checkout(),
    )
    seed = verify_prior(weight)
    lessons = enroll(source)
    if resume:
        earlier = check_pause(stopped, source, weight, arm)
        c.check(place / state.LATEST, earlier["checkpoint"])
        assert c.cost(start)["invocation"] != earlier["cost"]["invocation"]
        bound.update({str(s.path(s.phase(arm, "pause"))): stopped})
        assert not export.exists()
    stats = {}
    with s.loaded(stats) as base:
        report = fit.fit(
            base,
            lessons,
            place,
            start="ink",
            settings=fit.Settings(score=score),
            resume=resume,
            progress=announce,
            pause=None if resume else s.STEPS_FIRST,
        )
    checkpoint = place / state.LATEST
    stored = state.read_json(checkpoint)
    assert stored.pop("check") == lesson_data.identifier(stored)
    assert report["checkpoint"] == stored["state"]
    assert (
        report["initial"] == seed["weights"]
        and report["parameters"] == seed["trainable"]
    )
    assert report["collection"] == lessons.identity
    summary = audit(stored["history"], len(lessons), report["completed"])
    assert report["steps"] * 16 == len(lessons)
    facts = {}
    if resume:
        assert report["restored"] == earlier["run"]["checkpoint"]
        assert (
            report["first"] == 1 + s.STEPS_FIRST
            and report["steps"] == report["completed"]
        )
        assert earlier["run"]["processed"] + report["processed"] == len(lessons)
        assert earlier["run"]["actions"] + report["actions"] == summary["actions"]
        assert report["status"] == "complete" and report["weights"] != report["initial"]
        assert (
            lesson_data.identifier(stored["history"][: s.STEPS_FIRST])
            == earlier["history"]
        )
        card = state.read_json(place / state.FINAL)
        assert (
            card["weights"] == report["weights"] and card["config"] == stored["config"]
        )
        assert card["history"] == lesson_data.identifier(stored["history"])
        assert c.sha(place / "reader.safetensors") == report["weights"]
        export.mkdir(parents=True)
        files = {}
        for name in (state.FINAL, "reader.safetensors"):
            src = place / name
            files[name] = c.install(
                export / name, lambda fd: fd.write(src.read_bytes())
            )
            assert files[name] == c.sha(src)
        facts = dict(
            files=files,
            weights=report["weights"],
            pause=stopped,
            adapter_bytes=(export / "reader.safetensors").stat().st_size,
        )
    else:
        assert report["completed"] == s.STEPS_FIRST and report["status"] == "paused"
        assert report["restored"] is None and report["weights"] is None
        assert not (place / state.FINAL).exists()
    saved = c.check(place / f'state-{stored["state"]}.safetensors', stored["state"])
    s.publish(
        stage,
        start,
        bound,
        source=source,
        arm=arm,
        score=score,
        ink=weight,
        history=lesson_data.identifier(stored["history"]),
        device=stats,
        run=report,
        summary=summary,
        checkpoint=c.sha(checkpoint),
        checkpoint_bytes=saved.stat().st_size,
        **facts,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
