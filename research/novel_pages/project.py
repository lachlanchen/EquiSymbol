"""Make the two matched books from the frozen source records alone."""

from collections import Counter
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

from equisymbol.visual_dialogue import ink, answer_extent as ex
from research.visual_dialogue import common as c, prepare, responses
from research.question_contrast.project import processor
from research.twin_print import draw
from research.reading_field import fetch
from research.answer_extent.project import Pages
from research.printed_language import project as pilot
from . import study as s, reserve

IMAGES = "photos"


def groups(table):
    for arm, options in s.MODES.items():
        turns = []
        for t in table:
            for k in options:
                variant = "normal" if not k.startswith("no_") else k
                branch = (
                    "raw"
                    if k.startswith("raw_")
                    else "short"
                    if k == "shortest"
                    else variant
                )
                record = t["visits"][branch]
                turns.append(
                    dict(
                        article=t["article"],
                        id=t["id"],
                        question=t["question"],
                        edition=t["edition"],
                        layout=t["layout"],
                        condition=variant,
                        mode=k,
                        task="qa",
                        row=len(turns),
                        source=t["visits"]["raw"]["planes"][0]["rgb"],
                        shown=record["planes"][0]["rgb"],
                        variants={"intact": record},
                    )
                )
        yield arm, turns


def render(samples, store):
    table = []
    counts = Counter()
    photos = Counter()
    for i, r in enumerate(samples):
        assert r["article"] == i and len(r["prompts"]) == 2
        for j, q in enumerate(r["prompts"]):
            for face in draw.LAYOUTS:
                visits = {}
                for condition in ("normal", "no_passage", "no_question"):
                    raw = reserve.printed(r["passage"], q["question"], face, condition)
                    shown = ex.sheet(raw)
                    assert q["hashes"][face][condition] == [
                        ink.visual_hash(image) for image in (raw, shown)
                    ]
                    if condition == "normal":
                        before = store.plane(raw, ex.PAGE)
                        assert before["rgb"] == ink.visual_hash(raw)
                        visits["raw"] = store.turn([None, ex.WHOLE], [before])
                        counts[face + "/raw"] += before["n"]
                        photos["raw"] += 1
                    plane = store.plane(shown, ex.PAGE)
                    assert (
                        plane["rgb"] == ink.visual_hash(shown)
                        and plane["n"] * 1024 == shown.width * shown.height
                    )
                    visits[condition] = store.turn([None, ex.WHOLE], [plane])
                    if condition == "normal":
                        visits["short"] = store.turn([None, ex.FIRST], [plane])
                        assert visits["short"]["ids"] != visits[condition]["ids"]
                    counts[face + "/" + condition] += plane["n"]
                    photos[condition] += 1
                table.append(
                    dict(
                        article=i,
                        question=j,
                        layout=face,
                        edition=r["edition"],
                        id=r["id"],
                        visits=visits,
                    )
                )
        if (i + 1) % 24 == 0:
            print("printed", i + 1, flush=True)
    return table, counts, photos


def main(pin):
    tick = s.begin("data")
    sample = s.read("reserve", pin)
    assert sample["admitted"] and 64 <= sample["panels"] <= 192
    b = sample["bindings"] | s.bind(
        s.path("reserve"),
        s.R / "project.py",
        *prepare.CODE,
        fetch.PATH,
        c.R / "responses.py",
        "research/reading_field/fetch.py",
        "research/answer_extent/project.py",
        "research/printed_language/project.py",
        "research/question_contrast/project.py",
        c.M / "ink.py",
    )
    if s.PAGES.exists():
        raise FileExistsError(s.PAGES)
    files = {}
    schedules = {}
    with TemporaryDirectory(dir=s.W) as temporary:
        out = Path(temporary) / "pages"
        out.mkdir()
        with (out / IMAGES).open("xb") as stream:
            bank = prepare.Store(processor(), stream)
            table, patches, images = render(
                c.consume(s.QUESTIONS, sample["files"]["questions"]), bank
            )
        cases = len(table)
        assert cases == sample["panels"] * 4
        for name, turns in groups(table):
            assert len(turns) == len(s.MODES[name]) * cases
            files[name] = c.rows(out / (name + ".jsonl.gz"), turns)
            schedules[name] = responses.order(pilot.schedule(turns))
        files[IMAGES] = c.sha(out / IMAGES)
        out.rename(s.PAGES)
    s.publish(
        "data",
        tick,
        b,
        reserve=pin,
        panels=sample["panels"],
        cases=cases,
        files=files,
        schedules=schedules,
        patches=patches,
        images=images,
        visual_bytes=(s.PAGES / IMAGES).stat().st_size,
        labels_read=False,
    )


def source(data, arm):
    turns = list(c.consume(s.PAGES / (arm + ".jsonl.gz"), data["files"][arm]))
    assert responses.order(pilot.schedule(turns)) == data["schedules"][arm]
    assert len(turns) == data["cases"] * len(s.MODES[arm])
    return Pages(s.PAGES, data["files"][IMAGES], IMAGES, turns)


if __name__ == "__main__":
    main(*sys.argv[1:])
