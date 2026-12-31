"""Confirm both answer seals before loading the original instruction checkers."""

import json
import sys
import random
import numpy as np
from . import study as s, tasks, emit
from .study import c


def chains(pin):
    b = s.read("8b", pin)
    a = s.read("2b", b["parent"])
    assert a["inputs"] == b["inputs"] and a["parent"] == b["inputs"]
    assert a["counts"] == b["counts"] and a["model"]["weights"] == b["model"]["weights"]
    assert a["model"]["selector"] == b["model"]["selector"]
    inputs = s.read("inputs", a["inputs"])
    by = {}
    for m, v in zip(emit.MODES, (a, b)):
        assert v["model"]["writer"] == m
        shows = list(c.consume(s.WORK / (m + ".jsonl.gz"), v["archive"]))
        assert len(shows) == sum(v["counts"].values())
        actual = []
        last = None
        for raw, setup in zip(shows, emit.prepare(a["inputs"]), strict=True):
            kind, name, i, j, mode, q, page = setup
            ask = dict(
                mode=mode,
                question=emit.form(q),
                page=emit.form(page),
                history=[] if not j else [last],
            )
            assert (
                raw["set"],
                raw["name"],
                raw["index"],
                raw["turn"],
                raw["mode"],
            ) == (kind, name, i, j, mode)
            assert raw["query"] == c.digest(json.dumps(ask, sort_keys=True))
            entry = raw["reading"]["reply"]
            assert raw["model"] == (m if entry["engine"] == "general" else "native")
            if mode == "ask":
                assert entry["stop"] in ("eos", "limit") and len(entry["ids"]) <= 768
                assert entry["details"]["questions"] == j + 1
            last = dict(question=ask["question"], answer=entry["text"])
            actual.append(raw)
        by[m] = actual
    assert len(inputs["tasks"]) == 95
    return by, a["inputs"]


def controls():
    sys.path[:0] = [str(s.PUBLIC / "deps"), str(s.EVAL.parent)]
    from langdetect import DetectorFactory
    from instruction_following_eval import evaluation_lib as official

    DetectorFactory.seed = 0
    random.seed(s.SEED)
    prompts = {str(e.key): e for e in official.read_prompt_list(str(s.QUESTIONS))}
    return prompts, official


def compare(vals):
    x = np.array(vals, dtype=np.float64)
    assert x.shape == (95,)
    rng = np.random.default_rng(s.SEED)
    means = x[rng.integers(0, len(x), size=(10000, len(x)))].mean(axis=1)
    return dict(
        mean=float(x.mean()),
        gains=int(np.sum(x > 0)),
        losses=int(np.sum(x < 0)),
        limits=np.quantile(means, [0.025, 0.975]).tolist(),
    )


def latency(records):
    def dist(x):
        return dict(
            zip(
                ("median", "p95", "max"),
                np.quantile(list(x), [0.5, 0.95, 1]).tolist(),
                strict=True,
            )
        )

    info = dict(
        wall=dist(a["wall"] for a in records), total=sum(a["wall"] for a in records)
    )
    if all("first_ms" in r for r in records):
        info.update(
            first=dist(r["first_ms"] * 0.001 for r in records),
            pieces=sum(len(r["reading"]["reply"]["ids"]) for r in records),
        )
    return info


def receive(raw):
    progs, ref = controls()
    result = []
    for x in raw:
        if x["set"] != "instruction":
            continue
        q = progs[x["name"]]
        reply = x["reading"]["reply"]
        arg = {q.prompt: reply["text"] or ""}
        strict = ref.test_instruction_following_strict(q, arg)
        loose = ref.test_instruction_following_loose(q, arg)
        stopped = reply["stop"] == "eos"
        result.append(
            dict(
                key=int(q.key),
                stopped=stopped,
                strict=bool(strict.follow_all_instructions),
                loose=bool(loose.follow_all_instructions),
                instructions=list(map(bool, strict.follow_instruction_list)),
                accepted=bool(strict.follow_all_instructions and stopped),
            )
        )
    return result


def evaluation(raw):
    ins = receive(raw)
    screens = []
    threads = []
    for name, pic, k in s.office():
        cohort = [
            row for row in raw if row["set"] != "instruction" and row["name"] == name
        ]
        if isinstance(k, dict):
            previous = c.read(k["record"])["reply"]
            for v in cohort:
                r = v["reading"]["reply"]
                screens.append(
                    dict(
                        set=v["set"],
                        name=name,
                        engine=r["engine"],
                        answer=r["text"],
                        expected=k["expected"],
                        stop=r["stop"],
                        same=all(
                            previous[j] == r[j]
                            for j in ("answer", "original", "stop", "region", "span")
                        ),
                        accepted=r["stop"] in ("complete", "eos")
                        and k["expected"] == r["text"],
                    )
                )
        else:
            turns = []
            for i, (stage, v) in enumerate(zip(k, cohort, strict=True)):
                r = v["reading"]["reply"]
                checks = tasks.test_reply(name, i, r["text"] or "", stage)
                turns.append(
                    dict(
                        answer=r["text"],
                        right=checks,
                        stop=r["stop"],
                        accepted=all(checks) and r["stop"] == "eos",
                    )
                )
            threads.append(
                dict(name=name, turns=turns, accepted=all(x["accepted"] for x in turns))
            )
    counts = {
        key: sum(r[key] for r in ins)
        for key in ("stopped", "strict", "loose", "accepted")
    }
    counts.update(
        rules=sum(len(x["instructions"]) for x in ins),
        followed=sum(sum(x["instructions"]) for x in ins),
        office=sum(x["accepted"] for x in threads),
        page=sum(x["accepted"] for x in screens if x["set"] == "page"),
        lines=sum(x["accepted"] for x in screens if x["set"] == "lines"),
    )
    seconds = {
        k: latency([r for r in raw if r["set"] == k])
        for k in ("page", "lines", "instruction", "office")
    }
    return dict(
        counts=counts,
        instructions=ins,
        screens=screens,
        threads=threads,
        seconds=seconds,
    )


def preference(a, b):
    gain = b["accepted"] - a["accepted"]
    tasks = b["office"] - a["office"]
    return (
        "8b"
        if (
            b["page"] >= a["page"] - 1
            and tasks >= -1
            and (gain >= 4 or tasks >= 2 and gain >= -1)
        )
        else "2b"
    )


def main(pin):
    t, b = s.begin(
        "result", s.file("8b"), s.file("2b"), s.file("inputs"), s.ROOT / "grade.py"
    )
    raw, original = chains(pin)
    report = {k: evaluation(v) for k, v in raw.items()}
    small, big = (report[k] for k in emit.MODES)
    diffs = [
        int(y["accepted"]) - int(x["accepted"])
        for x, y in zip(small["instructions"], big["instructions"], strict=True)
    ]
    assert sum(x["same"] for x in small["screens"] if x["set"] == "lines") == 12
    chosen = preference(small["counts"], big["counts"])
    s.end(
        "result",
        t,
        b,
        inputs=original,
        seal=pin,
        systems=report,
        difference=compare(diffs),
        provisional=chosen,
        seed=s.SEED,
        draws=10000,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
