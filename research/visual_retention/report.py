"""Compare strict voluntary answers, holding the question and settings fixed."""

from collections import Counter
import csv
import random
import sys
import numpy as np
import pyarrow.parquet as pq

from research.public_qa_score import grade
from research.visual_dialogue import common as c
from . import selection as s, collect

SEED = 1200369
IFEVAL = s.qa.WORK / "ifeval" / "instruction_following_eval"


def open_all(pin):
    if not pin:
        raise ValueError("Need an external joint digest")
    record = c.read(s.E / "freeze.json", pin)
    c.verify(record["bindings"])
    assert set(record["arms"]) == set(c.ARMS)
    panel, _ = s.restore(record["src"])
    assert len({row["order"] for row in record["replay"].values()}) == 1
    obtained = {}
    for a, h in record["arms"].items():
        assert h == record["bindings"][str(collect.path(a)[0])]
        data = list(collect.stream(a, h))
        answers = {(x["id"], x["view"]): x["record"] for x in data}
        assert len(answers) == len(data) == record["replay"][a]["calls"]
        assert set(answers) == {
            (r["id"], v) for r in panel for v in s.VIEWS if r["views"][v]
        }
        obtained[a] = answers
    return panel, obtained


def gold(panel):
    source = c.read(s.D / "sources.json")
    p = IFEVAL / "data/input_data.jsonl"
    checker = {str(IFEVAL / k): v for k, v in source["reference_code"].items()}
    files = {str(p): source["original_ifeval"], **checker}
    c.verify(files)
    sys.path[:0] = [str(s.qa.WORK / "deps"), str(IFEVAL.parent)]
    from langdetect import DetectorFactory
    from instruction_following_eval import evaluation_lib as official

    DetectorFactory.seed = 0
    assert c.sha(official.__file__) == checker[str(IFEVAL / "evaluation_lib.py")]
    refs = {"ifeval/" + str(q.key): q for q in official.read_prompt_list(str(p))}
    for x in panel:
        if x["task"] == "ifeval":
            assert refs[x["id"]].prompt == x["text"]
    raw = s.qa.RAW
    refs.update(
        {
            "arc/" + a["id"]: [a["answerKey"]]
            for a in pq.read_table(
                raw / "arc.parquet", columns=["id", "answerKey"], use_threads=False
            ).to_pylist()
        }
    )
    for language in ("zh", "en"):
        with (raw / f"mgsm_{language}.tsv").open() as f:
            for j, row in enumerate(csv.reader(f, delimiter="\t")):
                label = [row[1].strip()]
                assert refs.setdefault(f"mgsm/{j}", label) == label
    public = c.read(s.qa.OUT / "reservation.json")
    old = c.read(s.qa.WORK / "references.json", public["references"])
    for k, saved in old.items():
        if k in refs:
            assert saved == refs[k]
    return refs, official, files


def rate(task, y, ref, official=None):
    stop = y["stop"] if y else "missing"
    valid = bool(y and y["valid"] and stop in c.STOP and y["text"] is not None)
    text = y["text"] if valid else ""
    row = dict(stop=stop, readable=valid)
    if task != "ifeval":
        return {
            **row,
            **grade(dict(task=task, reply=text, stop="eos" if valid else "cap"), ref),
        }

    def run(fn):
        random.seed(SEED)
        return fn(ref, {ref.prompt: text})

    n = len(ref.instruction_id_list)
    if not valid or not text.strip():
        return dict(**row, hit=False, loose=False, instructions=n, followed=0)
    strict = run(official.test_instruction_following_strict)
    loose = run(official.test_instruction_following_loose)
    return dict(
        **row,
        hit=bool(strict.follow_all_instructions),
        loose=bool(loose.follow_all_instructions),
        instructions=n,
        followed=int(sum(strict.follow_instruction_list)),
    )


def paired(first, other):
    d = np.asarray(first, dtype=np.int8) - np.asarray(other, dtype=np.int8)
    if not len(d):
        raise ValueError("No denominator")
    rng = np.random.Generator(np.random.PCG64(SEED))
    boot = np.concatenate(
        [d[rng.integers(len(d), size=(500, len(d)))].mean(axis=1) for _ in range(20)]
    )
    return dict(
        gains=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        mean=float(d.mean()),
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def describe(records):
    return dict(
        stops=Counter(x["stop"] for x in records),
        **{
            key: sum(int(x[key]) for x in records)
            for key in records[0]
            if key != "stop"
        },
    )


def summarize(panel):
    metric = {}
    diff = {}
    hits = {}
    for a in c.ARMS:
        metric[a] = {}
        for v in s.VIEWS:
            seq = [x["scores"][a][v] for x in panel]
            metric[a][v] = describe(seq)
            hits[a, v] = [x["hit"] for x in seq]
            if a != "untouched":
                diff[a + "-" + v] = paired(hits[a, v], hits["untouched", v])
        diff[a + "-modalities"] = paired(hits[a, "picture"], hits[a, "typed"])
        metric[a]["both"] = sum(
            x and y for x, y in zip(hits[a, "picture"], hits[a, "typed"], strict=True)
        )
    return dict(n=len(panel), metrics=metric, paired=diff)


def report(rows):
    subsets = {}
    full = {}
    for t in s.LIMIT:
        data = [x for x in rows if x["task"] == t]
        assert len(data) == s.COUNTS[t]
        full[t] = summarize(data)
        subsets[t] = {}
        for k, seq in (
            ("no_match", [x for x in data if not x["overlap"]]),
            ("prior", [x for x in data if x["previous"]]),
            ("additional", [x for x in data if not x["previous"]]),
        ):
            if seq:
                subsets[t][k] = summarize(seq) if len(seq) != len(data) else "full"
    retained = {
        a: all(
            full[t]["paired"][a + "-" + v]["ci95"][0] > -0.05
            for t in full
            for v in s.VIEWS
        )
        for a in c.ARMS[1:]
    }
    return dict(cohorts=full, sensitivity=subsets, retained=retained)


def main(pin):
    start = c.start()
    panel, answers = open_all(pin)
    refs, official, files = gold(panel)
    rows = []
    for x in panel:
        k = x["id"]
        scores = {
            a: {
                v: rate(x["task"], answers[a].get((k, v)), refs[k], official)
                for v in s.VIEWS
            }
            for a in c.ARMS
        }
        rows.append(
            dict(
                id=k,
                task=x["task"],
                overlap=x["overlap"],
                previous=x["previous"],
                scores=scores,
            )
        )
    result = report(rows)
    bindings = {
        str(s.E / "freeze.json"): pin,
        **files,
        **c.pins([s.C / "report.py", "research/public_qa_score.py"]),
    }
    record = dict(
        freeze=pin,
        bindings=bindings,
        rows=c.rows(s.W / "grades.jsonl.gz", rows),
        seed=SEED,
        **result,
        cost=c.cost(start),
    )
    c.verify(bindings)
    print("scored", c.save(s.E / "result.json", record), result["retained"])


if __name__ == "__main__":
    main(*sys.argv[1:])
