"""Count previous illustrated exercises and teacher prompt echoes without reading answer keys."""

from collections import Counter, defaultdict
import sys
from time import perf_counter
import orjson
from research.stream_teacher_frames import prompts, REPORT, ACCEPT, SELECTION, TASKS
from research.stream_question_transfer import PUB, HOME, PANEL, sha, read, write, h
from research.emit_stream_inline import cpu, receipt

OUT = PUB / "exposure.json"
REGISTER = PUB.parent / "exercises.json"
LOCK = "64933e3638d4883d7885697338b00a1019f9a7cda13681d918e3d55d74ce79d8"


def main(frames):
    t = perf_counter()
    root = cpu()
    assert sha(PANEL) == SELECTION and sha(REPORT) == frames and sha(REGISTER) == LOCK
    assert not OUT.exists() and sha(ACCEPT) == read(REPORT)["frames"]
    prompt = dict(prompts())
    transfer = read(ACCEPT)
    echo = defaultdict(Counter)
    for frame in transfer:
        k = tuple(frame["index"][:-1])
        z, g = k[:2]
        value = frame["frame"]
        # Literal diagnostics, not a semantic classifier of answer quality.
        c = echo[f"{z}-{g}"]
        c["accepted"] += 1
        c["substring_of_prompt"] += value.casefold() in prompt[k].casefold()
        c["entire_task_in_reply"] += TASKS[z][g].casefold() in value.casefold()
        c["question_mark"] += "?" in value or "？" in value
    manifest = read(PANEL)
    exposure = {}
    for part in ("fit", "dev"):
        photos = set()
        names = set()
        groups = set()
        queries = set()
        pairs = set()
        examples = 0
        path = HOME.parent / "exercises" / f"{part}.jsonl"
        assert read(REGISTER)["archive"][path.name] == sha(path)
        with path.open("rb") as file:
            for line in file:
                row = orjson.loads(line)
                examples += 1
                groups.add(row["group"])
                names.add(h(row["head"]))
                here = tuple(p[1] for p in row["images"])
                photos.update(here)
                pairs.add(here)
                queries.add(h(row["question"]))
        counted = defaultdict(Counter)
        for item in manifest["art"]:
            c = counted[item["cohort"]]
            c["families"] += 1
            c["group_seen"] += item["family"] in groups
            targets = item["targets"]
            c["seen_drawings"] += sum(p in photos for p in targets)
            c["both_seen"] += all(p in photos for p in targets)
            c["both_in_order"] += tuple(targets) in pairs
            c["prompt_image_seen"] += item["source"] in photos
        calls = defaultdict(Counter)
        for item in manifest["cases"]:
            c = calls[item["route"]]
            c["count"] += 1
            c["exact_question"] += item["sha"] in queries
            c["exact_target_title"] += item["title"] in names
        exposure[part] = dict(archive=sha(path), tasks=examples, figures=counted, requests=calls)
    write(
        OUT,
        dict(
            program=sha(__file__),
            register=LOCK,
            selection=SELECTION,
            frames=frames,
            teacher=echo,
            writer=exposure,
            cost=receipt(root, t),
        ),
    )
    print(sha(OUT), dict(exposure["fit"]["figures"]))


if __name__ == "__main__":
    main(sys.argv[1])
