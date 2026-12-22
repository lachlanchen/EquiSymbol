"""Decode the writing of both readers, then compare the previously frozen chart keys."""

from __future__ import annotations
import sys
from statistics import median
from tempfile import TemporaryDirectory
from pathlib import Path
from research.survey_reader import judge as check
from equisymbol.visual_dialogue import reading, ink
from equisymbol.visual_dialogue.shared_reader import SUFFIX
from . import study as s, desk, operate
from .desk import survey, c, ROUTES, ARMS


def literal(reply, target):
    return (
        reply["complete"]
        and reply["text"] == target["text"]
        and reply["answer"] == target["answer"]
        and reply["png"] == target["png"]
    )


def verify(raw, bundle):
    root = desk.ROOT
    payload = desk.requests()
    answers = {}
    for arm in ARMS:
        block = raw["runs"][arm]
        group = {}
        for code, entry in block["answers"].items():
            output, directory = check.reopen(root, entry)
            meta = c.read(directory / "reply.json", entry["manifest"])
            assert meta["model"] == block["about"] and (
                output["stop"],
                output["text"],
            ) == (meta["stop"], meta["text"])
            assert entry["marks"] == output["marks"] and meta["path"] == entry["route"]
            topic, i, *_ = code.split("/")
            if topic == "chart":
                asked = payload["questions"][int(i) - 1]
                prompt = asked["question"] + SUFFIX
                sheet = reading.folder(directory / "page").picture()
                assert ink.visual_hash(sheet) == ink.visual_hash(
                    ink.photo((root / (asked["source"] + ".png")).read_bytes())
                )
            elif topic == "ordinary":
                prompt = payload["ordinary"][int(i) - 1]
                assert "page" not in meta["inputs"]
            else:
                assert topic == "copy"
                prompt = operate.COPY
                src = root / "output" / block["answers"][block["copy_of"]]["path"]
                back = reading.folder(directory / "page")
                if i == "answer.eqg":
                    assert back.glyphs == reading.opaque((src / i).read_bytes())
                else:
                    assert ink.visual_hash(back.picture()) == ink.visual_hash(
                        ink.photo((src / i).read_bytes())
                    )
            assert (
                reading.folder(directory / "question").glyphs
                == reading.take(prompt).glyphs
            )
            for file in ("answer.eqg", "answer.png", "decisions.eqg"):
                check.public(
                    bundle,
                    directory / file,
                    arm + "/" + code.replace("copy/answer.", "copy/") + "/" + file,
                )
            output.update(
                route=entry["route"],
                prompt_positions=meta["prompt_positions"],
                model_calls=entry["steps"],
            )
            group[code] = output
        answers[arm] = group
    repeat, _ = check.reopen(root, raw["repeat"])
    assert all(
        repeat[k] == answers["original"]["ordinary/01/pictured"][k]
        for k in ("answer", "text", "png", "stop", "raw", "steps")
    )
    return answers


def matches(answer, expected):
    return bool(
        answer["complete"] and c.normalize(answer["text"]) == c.normalize(expected)
    )


def summarize(answers, raw, targets):
    cases = desk.requests()
    assert [v["id"] for v in targets] == list(range(1, 17))
    output = {}
    for arm, rows in answers.items():
        result = raw["runs"][arm]
        chart = {}
        ordinary = {}
        for style in ROUTES:
            plates = []
            for q, g in zip(cases["questions"], targets, strict=True):
                r = rows[f"chart/{q['id']:02}/{style}"]
                plates.append(
                    dict(
                        **q,
                        expected=g["expected"],
                        correct=matches(r, g["expected"]),
                        reply=r,
                    )
                )
            chart[style] = dict(
                correct=sum(p["correct"] for p in plates),
                complete=sum(p["reply"]["complete"] for p in plates),
                seconds_median=median(p["reply"]["time_s"] for p in plates),
                cases=plates,
            )
            ordinary[style] = [
                dict(question=q, reply=rows[f"ordinary/{i:02}/{style}"])
                for i, q in enumerate(cases["ordinary"], 1)
            ]
        first = result["copy_of"]
        copying = {"source": first}
        if first is not None:
            for suffix in ("eqg", "png"):
                r = rows["copy/answer." + suffix]
                copying[suffix] = dict(literal=literal(r, rows[first]), reply=r)
        output[arm] = dict(
            charts=chart,
            ordinary=ordinary,
            copying=copying,
            update_s=result["load_s"],
            application_s=result["operation_s"],
            about=result["about"],
            calls=len(rows),
            steps=sum(x["model_calls"] for x in rows.values()),
        )
    return output


def main(pin):
    t = s.begin("demo")
    release = s.read("desk", pin)
    raw = c.read(desk.ROOT / "run.json", release["ledger"])
    assert desk.closure(desk.ROOT).items() <= release.items()
    dest = s.A / "examples"
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=s.A) as tmp:
        out = Path(tmp) / "examples"
        all_answers = verify(raw, out)
        target = survey.A / "targets.json"
        results = summarize(all_answers, raw, c.read(target, survey.SCORE))
        examples = check.publish(out, dest)
    assert len(examples) == 3 * (release["calls"] - 1)
    b = release["bindings"] | c.pins(
        [s.R / "judge.py", survey.R / "judge.py", target, s.path("desk")]
    )
    s.publish(
        "demo",
        t,
        b,
        desk=pin,
        arms=results,
        restored=True,
        examples=examples,
        qualification="Authored illustration only. No meaning grades or quality comparison on ordinary prompts. Copy is an exact test of returned marks.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
