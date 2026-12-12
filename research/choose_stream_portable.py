"""Open the labels only after the four complete byte streams have been authenticated."""

from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import sys
import time
import numpy as np
from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import LIMIT, END
from radial.stream_factor_code import VisualChannel
from radial.stream_output import output
from radial.stream_raster import Tiles
from research.stream_exam_kit import native_codec, load_rows, save_rows
from research.check_stream_portable import (
    load,
    VARIANTS,
    PREDS,
    log,
    ledger,
    get,
    ROSTER,
    DEST,
    TEMP,
    sha,
    read,
    write,
    cpu,
    receipt,
    summary,
)
from research.stream_portable_cases import TASKS, OPEN
from research.stream_reply_roster import confirm
from research.grade_stream_replies import labels, judge


FINAL = DEST / "decision.json"
STEPS = 10000
SEED = 20270104


def verify(case, row, channel, codec):
    for k in ("id", "task", "group", "lost", "prompt"):
        if row[k] != case[k]:
            raise ValueError("mismatched prompt")
    ids = row["ids"]
    if not ids or len(ids) > case["limit"] or any(i >= LIMIT for i in ids[:-1]):
        raise ValueError("invalid termination")
    stop = (
        "eos"
        if ids[-1] == END
        else ("control" if ids[-1] >= LIMIT else ("cap" if len(ids) == case["limit"] else "context"))
    )
    if row["stop"] != stop or stop == "context":
        raise ValueError("wrong budget or stop")
    rendered = output(channel, ids, stop)
    if (
        rendered.raw.hex() != row["hex"]
        or rendered.valid_utf8 != row["valid"]
        or rendered.tiles.fingerprint != row["glyphs"]
        or rendered.visible.fingerprint != row["visible"]
        or rendered.sent.summary() != row["wire"]
        or codec.decode([i for i in ids if i < LIMIT], errors="replace") != row["text"]
    ):
        raise ValueError("glyph evidence mismatch")


def close(plan, pins):
    spec = load(plan)
    cases = get(ROSTER)
    codec = native_codec()
    channel = VisualChannel(Alphabet.native(Spellings(Tiles.load()), codec))
    answers = {}
    records = {}
    for arm in VARIANTS:
        h = log(arm)
        if sha(h) != pins[arm]:
            raise ValueError("missing signed arm")
        side = read(h)
        card = read(VARIANTS[arm])
        rows = list(load_rows(ledger(arm), side["ledger"]))
        if (
            side["name"] != arm
            or side["plan"] != plan
            or side["package"] != spec["models"][arm]
            or side["n"] != len(cases)
            or side["cost"] != summary(card)
            or any(sha(f) != x for f, x in card["bindings"].items())
            or ("pointer" in card and sha(card["pointer"]["file"]) != card["pointer"]["sha256"])
            or side["baseline"] != (pins["full"] if arm != "full" else None)
            or side["choices"] != sha(PREDS)
            or side["resources"]["swap_bytes"]
        ):
            raise ValueError("wrong deployment")
        for case, row in zip(cases, rows, strict=True):
            verify(case, row, channel, codec)
        answers[arm] = rows
        records[arm] = side
    return cases, answers, records


def grade(cases, answers, sources):
    scores = []
    for i, case in enumerate(cases):
        rest = sources[case["task"]]
        prompt = rest[case["ordinal"]]
        other = rest[(case["ordinal"] + 1) % len(rest)]["answers"][0]
        base = answers["full"][i]
        row = {}
        for arm in answers:
            ans = answers[arm][i]
            r = judge(prompt, ans, other)
            credit = float(
                r["eos"] * r["valid"] * r["chrf"] if case["task"] == "translate" else r["exact"]
            )
            row[arm] = dict(
                **r,
                value=credit,
                same=int(ans["ids"] == base["ids"] and ans["stop"] == base["stop"]),
                contains=int(
                    r["valid"] and any(s.strip() in ans["text"] for s in prompt["answers"] if s.strip())
                ),
                malformed=int(not r["valid"] or bool(r["control"])),
            )
        scores.append(row)
    return scores


def means(indices, rows, arm):
    a = [rows[i][arm] for i in indices]
    return dict(
        n=len(a),
        score=float(np.mean([r["value"] for r in a])),
        **{
            k: sum(r[k] for r in a)
            for k in ("eos", "valid", "malformed", "exact", "contains", "same", "cap", "control")
        },
    )


def grouped(cases, scores):
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = defaultdict(list)
    tasks = {}
    for task in TASKS:
        lost = defaultdict(list)
        groups = defaultdict(list)
        inds = [i for i, x in enumerate(cases) if x["task"] == task]
        for j in inds:
            groups[cases[j]["group"]].append(j)
        if len(set(map(len, groups.values()))) != 1:
            raise ValueError("unbalanced family sizes")
        sample = rng.integers(len(groups), size=(STEPS, len(groups)))
        for ids in groups.values():
            for arm in VARIANTS:
                delta = [scores[i]["full"]["value"] - scores[i][arm]["value"] for i in ids]
                lost[arm].append(np.mean(delta))
        task_summary = {}
        for arm in VARIANTS:
            draws[arm].append(np.asarray(lost[arm])[sample].mean(axis=1))
            task_summary[arm] = dict(
                **means(inds, scores, arm),
                families=len(groups),
                loss=float(np.mean(lost[arm])),
                ci=np.quantile(draws[arm][-1], [0.025, 0.975]).tolist(),
                subsets={
                    s: means([i for i in inds if cases[i]["source"] == s], scores, arm)
                    for s in sorted({cases[i]["source"] for i in inds})
                },
            )
        tasks[task] = task_summary
    aggregates = {}
    for arm in VARIANTS:
        summaries = [v[arm] for v in tasks.values()]
        values = np.mean(draws[arm], axis=0)
        a = means(range(len(cases)), scores, arm)
        a["equal_task"] = float(np.mean([r["score"] for r in summaries]))
        aggregates[arm] = dict(
            **a,
            loss=float(np.mean([r["loss"] for r in summaries])),
            worst=max(r["loss"] for r in summaries),
            ci=np.quantile(values, [0.025, 0.975]).tolist(),
        )
    return tasks, aggregates


def decide(trials, answers):
    v = trials["full"]
    base = answers["full"]
    tests = {}
    for arm, t in trials.items():
        quality = answers[arm]
        checks = {}
        loss = t["language"]["total"]["nll"] - v["language"]["total"]["nll"]
        per = {
            k: g["total"]["nll"] - v["language"]["sources"][k]["total"]["nll"]
            for k, g in t["language"]["sources"].items()
        }
        agree = t["language"]["total"]["agreement"]
        rate = t["clock"]["cached_per_s"] / v["clock"]["cached_per_s"]
        checks.update(
            lm=loss <= 0.03,
            all_sources=max(per.values()) <= 0.1,
            tokens=agree >= 0.90,
            free=quality["loss"] <= 0.02,
            tasks=quality["worst"] <= 0.10,
            endings=quality["eos"] >= base["eos"] - 2,
            malformed=quality["malformed"] <= base["malformed"],
            throughput=not arm.endswith("8") or rate >= 1.2,
        )
        tests[arm] = dict(
            checks=checks,
            admitted=all(checks.values()),
            loss=loss,
            per_source=per,
            rate=rate,
            agreement=agree,
            bytes=t["cost"]["language_weights"],
            parameters=t["cost"]["logical"],
        )
    chosen = min(
        (a for a in tests if tests[a]["admitted"]),
        key=lambda a: (tests[a]["parameters"], tests[a]["bytes"]),
    )
    return dict(selected=chosen, tests=tests)


def run(plan, *external):
    cg = cpu()
    start = time.perf_counter()
    if FINAL.exists():
        raise FileExistsError("keep original result")
    pins = dict(zip(VARIANTS, external, strict=True))
    cases, answers, details = close(plan, pins)
    # Only here may the full source keys be opened.
    refs = labels(confirm(OPEN))
    scores = grade(cases, answers, refs)
    groups, stats = grouped(cases, scores)
    decision = decide(details, stats)
    assert load(plan)["roster"] == ROSTER
    timing = {
        arm: dict(
            seconds=d["seconds"],
            peak_kib=d["peak_kib"],
            restored=d["restore"],
            rates={k: v for k, v in d["clock"].items() if k.endswith("_per_s")},
            cache_disagreements=d["clock"]["cache_disagreements"],
            bytes=d["cost"],
        )
        for arm, d in details.items()
    }
    report = dict(
        plan=plan,
        pins=pins,
        code=sha(Path(__file__)),
        aggregate=stats,
        tasks=groups,
        timing=timing,
        grades=save_rows(TEMP / "quality.jsonl.gz", scores),
        measurement=receipt(cg, start),
        **decision,
    )
    write(FINAL, report)
    print(sha(FINAL), report["selected"], report["tests"])


if __name__ == "__main__":
    run(*sys.argv[1:])
