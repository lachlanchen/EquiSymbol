"""Compare a digest-authorized grounded terminal with the released balanced model.

Use "check" for target-free readiness. Run "run WEIGHTS_SHA256" in a
single-CPU cgroup with MemoryMax=3G, MemorySwapMax=0, and CUDA_VISIBLE_DEVICES="".
"""
import argparse
from collections import defaultdict
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
NATIVE = Path("evidence/native-glyph-v1")
ARC = NATIVE / "arc-challenge"
OLD_ARC = ARC / "midpoint-250344"
OLD_QA = NATIVE / "terminal/public-qa-selected"
RESERVE = Path("evidence/public-qa-v1/reservation.json")
SCREEN = NATIVE / "question-exposure.json"
READING_SCREEN = NATIVE / "source-copy/public-source-exposure.json"
GROUND = Path(".local/native-glyph-v1/grounded")
PUBLIC = Path("evidence/native-grounded-v1/general")
MID = "f7ce6494cd6907b65d86ef8ccd2a96dde48bfa470550133f3e5bb4dbbda9d341"
PINS = {
    OLD_ARC / "result.json": "91049241583ccc0b78da64bf43254b78c0566d76fc9fdec296f0e8e820f11ffd",
    OLD_QA / "result.json": "db652b20f3c56ff3a41ee62c39db39a033f6947ce41e58d7a4fd3ac134199a97",
    OLD_QA / "exposure-scores.json": "707c3c863b936eaeac2c71f175226516707695cc53fbe3f5a50fbf115ddd8a22",
    RESERVE: "56b194daf95b2194364ef97660633d9a5ae2c0acbcd1c379a9eea04dc96b9e12",
}
ARC_FILE = "likelihoods.jsonl.gz"
QA_FILE = "answers.jsonl.gz"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return list(map(json.loads, stream))


def source_check():
    arc = read(OLD_ARC / "result.json")
    qa = read(OLD_QA / "result.json")
    exposure = read(OLD_QA / "exposure-scores.json")
    pins = {**PINS, OLD_ARC / ARC_FILE: arc["likelihoods"], OLD_QA / QA_FILE: qa["answers"],
            ARC / "roster.json": arc["roster"], SCREEN: exposure["screen"],
            READING_SCREEN: exposure["reading_screen"], Path("research/public_qa_score.py"): qa["scorer"]}
    for path, digest in pins.items():
        require(sha(path) == digest, f"Historical comparison file differs: {path}")
    roster, reservation = read(ARC / "roster.json"), read(RESERVE)
    require(qa["weights"] == arc["weights"] == MID and exposure["predictions"] == qa["answers"]
            and qa["inputs"] == reservation["inputs"] and qa["references"] == reservation["references"]
            and read(READING_SCREEN)["original_screen"] == sha(SCREEN)
            and read(READING_SCREEN)["reservation"] == read(SCREEN)["reservation"] == sha(RESERVE),
            "Published midpoint bindings differ")
    require(len(set(roster["ids"])) == len(roster["ids"]) == 1172
            and len(set(reservation["ids"])) == len(reservation["ids"]) == 380, "Roster size differs")
    return {str(path): digest for path, digest in pins.items()}


def resource_limits():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Hide GPU devices from this CPU comparison")
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    cpu_max = (cg / "cpu.max").read_text().split()
    ram = (cg / "memory.max").read_text().strip()
    swap = (cg / "memory.swap.max").read_text().strip()
    affinity = sorted(os.sched_getaffinity(0))
    require(len(affinity) == 1 and cpu_max[0].isdigit() and int(cpu_max[0]) <= int(cpu_max[1])
            and ram.isdigit() and int(ram) <= 3 * 2**30 and swap == "0", "CPU, memory or swap limit differs")
    return cg, {"cpu": affinity, "cpu_max": cpu_max, "memory_max_bytes": int(ram), "swap_max_bytes": 0}


def paired(old, new):
    require(len(old) == len(new) > 0, "Empty or misaligned comparison")
    return {"n": len(new), "midpoint": sum(old), "candidate": sum(new),
            "gains": sum(b and not a for a, b in zip(old, new)),
            "losses": sum(a and not b for a, b in zip(old, new))}


def arc_comparison(out):
    import numpy as np
    from research.native_arc import records

    roster = read(ARC / "roster.json")
    old, new = (rows(folder / ARC_FILE) for folder in (OLD_ARC, out))
    expected = roster["ids"]
    gold = records(answers=True)
    require(all([r["id"] for r in bank] == expected for bank in (old, new, gold)), "ARC addresses differ")
    labels = [r["choices"]["label"].index(r["answerKey"]) for r in gold]
    lengths = [list(map(len, r["choices"]["text"])) for r in gold]
    for bank in (old, new):
        require([r["lengths"] for r in bank] == lengths, "ARC choices differ")
        require(all(len(r[k]) == len(r["lengths"]) and all(map(math.isfinite, r[k]))
                    for r in bank for k in ("question", "empty")), "Invalid option likelihoods")
    seen = set(roster["matched"])
    results = {}
    for group, indices in [("all", list(range(len(old)))),
                           ("no_full_question_match", [i for i, q in enumerate(expected) if q not in seen]),
                           ("full_question_match", [i for i, q in enumerate(expected) if q in seen])]:
        result = {}
        for metric, normalize in (("accuracy", False), ("normalized", True)):
            result[metric] = {}
            for prompt, field in (("question", "correct"), ("empty", "without_question")):
                hits = []
                for bank in (old, new):
                    hits.append([int(np.argmax(np.array(bank[i][prompt]) /
                                               (lengths[i] if normalize else 1)) == labels[i]) for i in indices])
                item = paired(*hits)
                if group != "full_question_match":
                    for folder, arm in ((OLD_ARC, "midpoint"), (out, "candidate")):
                        signed = read(folder / "result.json")["scores"][group]
                        require(signed["n"] == item["n"] and signed[metric][field] == item[arm],
                                "ARC paired recount differs from original ranking")
                result[metric][prompt] = item
        results[group] = result
    return results


def qa_comparison(out):
    from research.public_qa_data import WORK
    from research.public_qa_score import grade

    reservation = read(RESERVE)
    refs_path = WORK / "references.json"
    require(sha(refs_path) == reservation["references"], "Public QA references differ")
    refs = read(refs_path)
    hits = defaultdict(set)
    for screen_rows in [*read(SCREEN)["hits"].values(), read(READING_SCREEN)["hits"]]:
        for case, field in screen_rows:
            hits[case].add(field)
    old, new = (rows(folder / QA_FILE) for folder in (OLD_QA, out))
    require(all([r["id"] for r in bank] == reservation["ids"] for bank in (old, new)), "QA roster differs")
    by_task = defaultdict(lambda: defaultdict(list))
    for a, b in zip(old, new):
        qid = b["id"]
        require(a["task"] == b["task"] and a["prompt_tokens"] == b["prompt_tokens"]
                and a["cropped_prompt"] == b["cropped_prompt"], "QA prompt or task differs")
        fields = hits[qid.removesuffix("/image")]
        pair = tuple(grade(row, refs[qid])["hit"] for row in (a, b))
        groups = ["all", "source_match" if fields else "unmatched",
                  "exact_question_match" if "question" in fields else "no_exact_question_match"]
        if fields and "question" not in fields:
            groups.append("other_field_match_only")
        for group in groups:
            by_task[b["task"]][group].append(pair)
    result = {}
    for task, subsets in by_task.items():
        result[task] = {name: paired(*zip(*pairs)) for name, pairs in subsets.items()}
        for directory, arm in ((OLD_QA, "midpoint"), (out, "candidate")):
            official = read(directory / "result.json")["tasks"][task]
            correction = read(directory / "exposure-scores.json")["totals"][task]
            for group, totals in {"all": official, **correction}.items():
                tally = result[task][group]
                require((tally["n"], tally[arm]) == (totals["n"], totals["exact"]), "QA recount differs")
    return result


def run(pin):
    require(re.fullmatch("[0-9a-f]{64}", pin) and pin != MID, "Supply the external terminal candidate digest")
    cg, limits = resource_limits()
    baseline = source_check()
    terminal = GROUND / "terminal"
    release, fit = read(terminal / "release.json"), read(GROUND / "fit.json")
    require(sha(terminal / "model.safetensors") == fit["weights"] == release["weights"] == pin
            and release["parent"] == fit["parent"] == MID and release["stage"] == "grounded"
            and release["step"] == fit["cumulative_step"] == 250344 + fit["step"], "Invalid grounded terminal")
    work = GROUND / "general-comparison" / pin
    work.mkdir(parents=True, exist_ok=True)
    with (work / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if PUBLIC.exists():
            summary = read(PUBLIC / "summary.json")
            require(summary["candidate"] == pin and summary["midpoint_bindings"] == baseline,
                    "Another comparison already occupies the public destination")
            for name, digest in summary["outputs"].items():
                require(sha(PUBLIC / name) == digest, f"Published candidate output differs: {name}")
            return
        stage = work / "outputs"
        qa, arc = stage / "qa", stage / "arc"
        stage.mkdir(exist_ok=True)
        from research import native_arc, native_public_qa, native_public_qa_screened

        # The QA emitter never opens targets. ARC freezes its own likelihoods
        # before its first answer-key read, so both panels are fixed by then.
        stamp = qa / "emission.json"
        if not stamp.exists():
            write(stamp, native_public_qa.generate(terminal, qa))
        emission = read(stamp)
        require(emission["weights"] == pin and sha(qa / QA_FILE) == emission["answers"]
                and [r["id"] for r in rows(qa / QA_FILE)] == read(RESERVE)["ids"], "QA emission differs")
        if not (arc / "result.json").exists():
            native_arc.evaluate(terminal, arc)
        science = read(arc / "result.json")
        require(science["weights"] == pin and science["roster"] == sha(ARC / "roster.json")
                and science["likelihoods"] == sha(arc / ARC_FILE), "ARC emission differs")
        native_public_qa.score_generated(qa, emission)
        native_public_qa_screened.recount(qa, READING_SCREEN)
        summary = {
            "comparison": "Descriptive comparison on previously used benchmarks; independent of release selection.",
            "candidate": pin, "midpoint": MID, "step": release["step"],
            "grounded_fit_sha256": sha(GROUND / "fit.json"), "midpoint_bindings": baseline,
            "implementation_sha256": {name: sha(Path("research") / (name + ".py"))
                                      for name in ("grounded_general", "native_arc", "native_public_qa",
                                                   "native_public_qa_screened", "public_qa_score")},
            "arc": arc_comparison(arc), "qa": qa_comparison(qa),
            "qa_tasks": {arm: read(folder / "result.json")["tasks"]
                         for arm, folder in (("midpoint", OLD_QA), ("candidate", qa))},
            "strata": "Historical exact normalized substring screens. QA source_match includes questions, aliases or passages; exact_question_match uses the question field alone. An image inherits its text ID's flags. Missing strata have zero members. Coverage is limited to screened training sources.",
            "resources": {**limits, "cgroup_peak_bytes": int((cg / "memory.peak").read_text())},
            "outputs": {str(p.relative_to(stage)): sha(p) for folder in (arc, qa) for p in sorted(folder.iterdir())},
        }
        write(stage / "summary.json", summary)
        stage.rename(PUBLIC)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check", help="validate archived midpoint and exposure bindings without model or target access")
    sub.add_parser("run").add_argument("terminal_sha256")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.action == "check":
        print(json.dumps(source_check(), indent=2))
    else:
        run(args.terminal_sha256)
