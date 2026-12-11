"""Teacher-force two authentic answers under both questions on each original article.

Run from the repository root with PYTHONPATH=. in the registered one-CPU cgroup.
"""
from collections import Counter
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import statistics
import tempfile
import time

import torch

from radial.native_chat import restore
from radial.native_glyph import EOS, prompt_ids
from research.grounded_retention import check, limits, read_lines, validate_reply
from research.native_copy_data import read, reading_request, sha, user_prefix
from research.public_qa_score import grade, normalized

ROOT = Path("evidence/native-grounded-v1")
OUT = ROOT / "binding"
REG = OUT / "registration.json"
REG_SHA = "40856beedb41d1c9b7d6bfe83b5dab3513e5298c93561a10c832bcfefe111372"
LOCAL = Path(".local/native-glyph-v1")
ROSTER = LOCAL / "source-copy/held.json"
PARENT = Path("evidence/native-balanced-v1")
FREE = {"parent": PARENT / "article-answers.jsonl.gz", "candidate": ROOT / "old-reading/answers.jsonl.gz"}
DIRS = {"parent": LOCAL / "balanced/terminal", "candidate": LOCAL / "grounded/terminal"}
EPS = 1e-6


def classify(value):
    if abs(value) <= EPS:
        return "tie"
    return "correct" if value > 0 else "reversed"


def free_record(raw, article, idx, tok):
    q, other = article["questions"][idx], article["questions"][1-idx]
    check(raw["key"] == raw["source"] == article["key"] and raw["lang"] == article["lang"]
          and raw["id"] == q["id"] and raw["view"] == "original", "Incorrect original free output address")
    validate_reply(raw, tok, 64)
    text, end = raw["text"].strip(), raw["stop"] == "eos"
    exact = grade(dict(reply=text, stop=raw["stop"], task="xquad"), q["answers"])["hit"]
    companion_literal = bool(text and text in other["answers"])
    companion = any(normalized(text) == normalized(a) for a in other["answers"])
    start = article["passage"].find(text) if text else -1
    return dict(text=raw["text"], ids=raw["ids"], stop=raw["stop"], exact=exact,
                passage_offset=start, in_passage=start >= 0, companion_literal=companion_literal,
                companion_normalized=companion, companion_stopped=companion and end,
                own_normalized=any(normalized(text) == normalized(a) for a in q["answers"]))


@torch.inference_mode()
def score(model, prefix, target):
    # Position len(prefix)-1 predicts the first target; the final position predicts EOS.
    ids = prefix + target[:-1]
    if len(ids) > model.cfg.context:
        return dict(excluded="context_limit", required_context=len(ids), available_context=model.cfg.context)
    inp = torch.tensor([ids], dtype=torch.long)
    h = model.hidden(inp)[0, len(prefix)-1:]
    distribution = model.distribution(h)
    labels = torch.tensor(target, dtype=torch.long)
    logp = distribution.gather(1, labels[:, None])[:, 0]
    check(len(logp) == len(target) and torch.isfinite(logp).all().item(), "Nonfinite or missing target term")
    terms = logp.double().tolist()
    return dict(logp=math.fsum(terms), token_logp=terms, required_context=len(ids))


def assignment(cells):
    a, b = [c["logp"] for c in cells[0]]
    c, d = [x["logp"] for x in cells[1]]
    margin = math.fsum((a, d, -b, -c))
    # Differences down columns compare the very same answer string and length.
    column = [a-c, d-b]
    row = [a-b, d-c]
    centered = [[x - rm - cm + (a+b+c+d)/4
                 for x, cm in zip(values, ((a+c)/2, (b+d)/2))]
                for values, rm in (((a,b), (a+b)/2), ((c,d), (c+d)/2))]
    centered_margin = math.fsum((centered[0][0], centered[1][1], -centered[0][1], -centered[1][0]))
    for replay in (sum(row), sum(column), centered_margin):
        check(abs(replay-margin) < 1e-10, "Main-effect cancellation failed")
    return dict(correct_logp=a+d, reversed_logp=b+c, margin_nats=margin,
                outcome=classify(margin), exact_zero=margin == 0, own_minus_other_by_question=row,
                own_question_minus_other_by_answer=column, both_rowwise_correct=all(x > EPS for x in row),
                double_centered=centered, centered_margin=centered_margin)


def evaluate_article(model, tok, case, replies):
    qs, lang = case["questions"], case["lang"]
    prefixes, targets, valid = [], [], []
    for q in qs:
        request = reading_request(case["passage"], q["question"], lang)
        ids = prompt_ids(tok, [("user", request)])
        check(ids == user_prefix(tok, request), "Different training and free chat prefix")
        prefixes.append(ids)
        text = (" " if lang == "en" else "") + q["answers"][0]
        ids = tok.encode(text, add_special_tokens=False).ids
        valid.append(bool(ids) and EOS not in ids and tok.decode(ids, skip_special_tokens=False) == text)
        targets.append(ids + [EOS])
    cells = [[score(model, p, t) if ok else dict(excluded="invalid_target_encoding")
              for t, ok in zip(targets, valid)] for p in prefixes]
    decision = None
    if targets[0] == targets[1]:
        reason = "identical_encoded_answers"
    elif any("excluded" in x for row in cells for x in row):
        reason = "missing_cell"
    else:
        reason, decision = None, assignment(cells)
    free = [free_record(replies[q["id"]], case, idx, tok) for idx, q in enumerate(qs)]
    return dict(prefix_lengths=list(map(len,prefixes)), target_ids=targets, cells=cells,
                exclusion=reason, assignment=decision, free=free, free_hits=sum(x["exact"] for x in free))


def tally(items, keys):
    counts = Counter(items)
    check(set(counts) <= set(keys), "Unknown classification")
    return {key: counts[key] for key in keys}


def summarize(rows, name):
    groups = [r[name] for r in rows]
    votes = [g["assignment"] for g in groups if g["assignment"]]
    free = [q for g in groups for q in g["free"]]
    wrong = [q for q in free if not q["exact"]]
    composition = Counter((q["in_passage"], q["companion_normalized"], q["stop"] != "eos") for q in wrong)
    cross = Counter((g["assignment"]["outcome"] if g["assignment"] else "excluded", g["free_hits"]) for g in groups)
    return dict(articles=len(groups), questions=len(free), excluded=len(groups)-len(votes),
                assignment=tally((v["outcome"] for v in votes), ("correct","tie","reversed")),
                exact_zero=sum(v["exact_zero"] for v in votes),
                mean_margin_nats=statistics.mean(v["margin_nats"] for v in votes) if votes else None,
                both_rowwise_correct=sum(v["both_rowwise_correct"] for v in votes),
                free_exact=len(free)-len(wrong), both_free_exact=sum(g["free_hits"] == 2 for g in groups),
                wrong=len(wrong), wrong_in_passage=sum(q["in_passage"] for q in wrong),
                wrong_outside_passage=sum(not q["in_passage"] for q in wrong),
                wrong_empty=sum(not q["text"].strip() for q in wrong),
                wrong_companion_literal=sum(q["companion_literal"] for q in wrong),
                wrong_companion_normalized=sum(q["companion_normalized"] for q in wrong),
                wrong_companion_stopped=sum(q["companion_stopped"] for q in wrong),
                wrong_cap=sum(q["stop"] != "eos" for q in wrong),
                wrong_cap_own_normalized=sum(q["own_normalized"] and q["stop"] != "eos" for q in wrong),
                wrong_flag_combinations=[dict(in_passage=a, companion_normalized=b, cap=c, n=n)
                                         for (a,b,c),n in sorted(composition.items())],
                assignment_by_free_hits={k: [cross[k,n] for n in range(3)] for k in ("correct","tie","reversed","excluded")})


def run():
    path, resources = limits()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check(sha(REG) == REG_SHA, "Registration differs")
    for file, pin in read(REG)["bindings"].items():
        check(sha(file) == pin, "Registration binding differs: " + file)
    if (OUT / "result.json").exists():
        result = read(OUT / "result.json")
        check(result["registration"] == REG_SHA and result["matrices"] == sha(OUT / "matrices.jsonl.gz"),
              "Existing terminal result differs")
        print("Verified existing result", sha(OUT / "result.json"))
        return
    start, cpu = time.monotonic(), time.process_time()
    cases = read(ROSTER)
    baseline = read(ROOT / "old-reading/result.json")
    data = read(Path("evidence/native-glyph-v1/source-copy/data.json"))
    check(baseline["panel"] == data["files"]["held.json"] == sha(ROSTER)
          and [r["key"] for r in cases] == [r["key"] for r in data["cases"]], "Roster differs")
    check(Counter(r["lang"] for r in cases) == {"en":32,"zh":32}
          and all(len(r["questions"]) == 2 for r in cases)
          and len({q["id"] for r in cases for q in r["questions"]}) == 128, "Invalid question pairs")
    rows = [dict(key=r["key"], lang=r["lang"], article=r["article"],
                 passage_sha256=hashlib.sha256(r["passage"].encode()).hexdigest(),
                 questions=r["questions"]) for r in cases]
    pins = {}
    for arm, directory in DIRS.items():
        model, tok, release = restore(directory)
        pins[arm] = release["weights"]
        meta = read(PARENT / "selection.json")["article_replies"] if arm == "parent" else baseline["receipt"]
        check(meta["weights"] == release["weights"] and meta["answers"] == sha(FREE[arm]),
              "Archived free outputs differ")
        full = read_lines(FREE[arm])
        original = [r for r in full if r["view"] == "original"]
        replies = {r["id"]:r for r in original}
        check(len(full) == meta["rows"] and len(replies) == len(original) == 128, "Incomplete archived replies")
        for row, case in zip(rows, cases, strict=True):
            row[arm] = evaluate_article(model, tok, case, replies)
        del model
    summary, transitions, examples = {}, {}, {}
    for lang in ("en", "zh"):
        subset = [r for r in rows if r["lang"] == lang]
        summary[lang] = {}
        for arm in DIRS:
            s = summarize(subset, arm)
            old = baseline["baseline" if arm == "parent" else "candidate"][lang]["original"]
            check((s["free_exact"],s["both_free_exact"],s["questions"]) == (old["exact"],old["both"],old["questions"]),
                  "Original free grades differ")
            summary[lang][arm] = s
        t = Counter()
        exemplars = {}
        for row in subset:
            p, c = [row[a]["assignment"] for a in DIRS]
            if p is None or c is None:
                continue
            t[p["outcome"] + "_to_" + c["outcome"]] += 1
            tags = []
            if c["outcome"] != p["outcome"]:
                tags.append(p["outcome"] + "_to_" + c["outcome"])
            if c["outcome"] == "correct" and row["candidate"]["free_hits"] == 0:
                tags.append("assignment_correct_neither_free_exact")
            if c["outcome"] == "reversed":
                tags.append("reversed")
            for tag in tags:
                exemplars.setdefault(tag, row["key"])
        transitions[lang], examples[lang] = dict(t), exemplars
    with tempfile.TemporaryDirectory(dir=OUT, prefix=".scoring-") as tmp:
        bank = Path(tmp)/"matrices.jsonl.gz"
        bank.write_bytes(gzip.compress(b"".join((json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n").encode()
                                               for r in rows), mtime=0))
        resources.update(cpu_seconds=time.process_time()-cpu, elapsed_seconds=time.monotonic()-start,
                         memory_peak=int((path/"memory.peak").read_text()), swap_peak=int((path/"memory.swap.peak").read_text()),
                         peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                         invocation=os.environ.get("INVOCATION_ID"))
        result = dict(schema=1, registration=REG_SHA, checkpoints=pins, scorer=sha(__file__),
                      resource_helper=sha("research/grounded_retention.py"), matrices=sha(bank),
                      rows=len(rows), scored_cells=sum("logp" in c for r in rows for arm in DIRS
                                                       for cells in r[arm]["cells"] for c in cells),
                      summary=summary, assignment_transitions=transitions, first_original_order=examples,
                      resources=resources)
        out = Path(tmp)/"result.json"
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
        bank.replace(OUT/bank.name)
        out.replace(OUT/out.name)
    print("Sealed", result["scored_cells"], "cell likelihoods", sha(OUT/"result.json"), flush=True)


if __name__ == "__main__":
    with REG.open("rb") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
