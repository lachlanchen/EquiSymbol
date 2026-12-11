"""Diagnose historical English reading outputs from signed archives on one CPU."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from statistics import mean, median
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MID = Path("evidence/native-balanced-v1")
BILINGUAL = Path("evidence/native-parallel-v1")
SOURCE = Path("evidence/native-glyph-v1/source-copy")
PANEL = Path(".local/native-glyph-v1/source-copy/held.json")
DEST = ROOT / "evidence/native-grounded-v1/diagnosis.json"
VIEWS = ("original", "exchanged")


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def source_inputs(blob):
    # The previously scored panel also holds answer fields. Project input fields
    # only: the exact counts and reference F1 come from signed selection results.
    sql = """
        SELECT p.value->>'key', p.value->>'article', p.value->>'passage',
               q.value->>'id', q.value->>'question'
        FROM json_each(?) AS p, json_each(p.value, '$.questions') AS q
        WHERE p.value->>'lang' = 'en'
        ORDER BY p.key, q.key
    """
    passages, questions = {}, {}
    with sqlite3.connect(":memory:") as conn:
        for key, title, passage, qid, question in conn.execute(sql, (blob.decode(),)):
            checked(qid not in questions, "Duplicate English question")
            passages[key] = passage
            questions[qid] = (key, title, question)
    return passages, questions


def lengths(values):
    return {"mean": mean(values), "median": median(values), "max": max(values)}


def in_passage(text, passage):
    return bool(text.strip()) and text.strip() in passage


def behavior(rows, passages, scores):
    out = {}
    for view in VIEWS:
        selected = [r for r in rows.values() if r["view"] == view]
        checked(len(selected) == scores[view]["questions"], "Original score denominator differs")
        inside = [in_passage(r["text"], passages[r["source"]]) for r in selected]
        out[view] = {
            "published_scores": scores[view],
            "words": lengths([len(r["text"].split()) for r in selected]),
            "output_ids": lengths([len(r["ids"]) for r in selected]),
            "stops": dict(Counter(r["stop"] for r in selected)),
            "whole_reply_in_shown_passage": sum(inside),
            "share_whole_reply_in_shown_passage": mean(inside),
            "whole_reply_in_shown_passage_by_stop": dict(Counter(
                r["stop"] for r, contained in zip(selected, inside) if contained)),
        }
    qids = [qid for qid, view in rows if view == "original"]
    out["changed_text_on_exchange"] = sum(
        rows[q, "original"]["text"].strip() != rows[q, "exchanged"]["text"].strip() for q in qids)
    out["exchange_reply_contained_in_recipient_passage"] = sum(
        in_passage(rows[q, "exchanged"]["text"], passages[rows[q, "original"]["source"]]) for q in qids)
    return out


def diagnose():
    bindings = {}

    def verify(path, expected, blob):
        actual = hashlib.sha256(blob).hexdigest()
        checked(actual == expected, f"Archive SHA-256 mismatch for {path}")
        bindings[str(path)] = actual
        return blob

    def read(path, expected):
        return verify(path, expected, (ROOT / path).read_bytes())

    def record(path, expected):
        return json.loads(read(path, expected))

    release_address = "4b565a9d9b1f993e90a2b79f07752af58e424b1c:models/native-glyph/release.json"
    release = json.loads(verify(
        release_address, "2c1a8f7b3fa5e1777366f66471e7cfae009029cf8750a2b2697b9bcd9c508676",
        subprocess.check_output(["git", "show", release_address], cwd=ROOT)))
    mid = record(MID / "selection.json", release["selection"])
    fit = record(MID / "fit.json", mid["fit"])
    bi = record(BILINGUAL / "selection.json", fit["previous_decision"])
    early = record(SOURCE / "selection.json",
                   "98c5cfc20179a4d33c8e8821724de6b55e31ba39cd8ac0e31223429aa1aa5969")
    data = record(SOURCE / "data.json", early["inputs"])
    passages, questions = source_inputs(read(PANEL, data["files"]["held.json"]))
    checked(mid["qualified"] and not early["qualified"] and
            release["coefficient"] == fit["coefficient"] == 0.5 and
            release["weights"] == mid["weights"] == fit["weights"] and
            release["parent"] == mid["parent"] == fit["parent"] == bi["parent"] == early["parent"] and
            release["bilingual"] == mid["bilingual"] == fit["bilingual"] == bi["weights"],
            "Checkpoint lineage differs")
    expected = [(c["key"], q, view, src, c["lang"]) for c in data["cases"]
                for view, src in (("original", c["key"]), ("exchanged", c["donor"])) if src
                for q in c["questions"]]
    checked([(q, key) for key, q, view, _, lang in expected if lang == "en" and view == "original"]
            == [(q, meta[0]) for q, meta in questions.items()], "Panel differs from reservation")

    archives = [
        ("conversation_parent", SOURCE / "parent-answers.jsonl.gz",
         early["outputs"]["parent"], early["metrics"]["parent"], release["parent"]),
        ("unaveraged_bilingual", BILINGUAL / "article-answers.jsonl.gz",
         bi["article_replies"], bi["articles"], release["bilingual"]),
        ("released_midpoint", MID / "article-answers.jsonl.gz",
         mid["article_replies"], mid["articles"], release["weights"]),
    ]
    results, outputs = {}, {}
    for name, path, meta, scores, weights in archives:
        rows = list(map(json.loads, gzip.decompress(read(path, meta["answers"])).splitlines()))
        checked(weights == meta["weights"] and len(rows) == meta["rows"], f"{name} output binding")
        addresses = [(r["key"], r["id"], r["view"], r["source"], r["lang"]) for r in rows]
        checked(addresses == expected and len(set(addresses)) == len(rows), f"{name} roster")
        en = {(r["id"], r["view"]): r for r in rows if r["lang"] == "en"}
        for r in en.values():
            size = len(r["ids"])
            checked((size < 64 and r["stop"] == "eos") or (size == 64 and r["stop"] == "limit"),
                    f"{name} output length/stop")
        outputs[name] = en
        results[name] = {"weights": weights, **behavior(en, passages, scores["en"])}

    parent, full, midpoint = (results[name]["original"]["published_scores"]["exact"]
                              for name, *_ in archives)
    checked(parent == midpoint == 0, "Marginal counts no longer imply exact paired transitions")
    qids = list(questions)
    a, b = outputs["unaveraged_bilingual"], outputs["released_midpoint"]
    containment = {(False, False): "neither", (False, True): "midpoint_only",
                   (True, False): "bilingual_only", (True, True): "both"}
    transitions = dict.fromkeys(containment.values(), 0)
    longer = 0
    for q in qids:
        ra, rb = a[q, "original"], b[q, "original"]
        passage = passages[ra["key"]]
        flags = tuple(in_passage(r["text"], passage) for r in (ra, rb))
        transitions[containment[flags]] += 1
        longer += len(rb["ids"]) > len(ra["ids"])

    def example(qid):
        key, title, question = questions[qid]
        def answer(r):
            return {k: r[k] for k in ("text", "stop", "source")}
        return {"ordinal_1based": qids.index(qid)+1, "article": title, "source": key,
                "id": qid, "question": question,
                "replies": {name: {v: answer(outputs[name][qid, v]) for v in VIEWS}
                            for name in ("unaveraged_bilingual", "released_midpoint")}}

    first = example(qids[0])
    rhine = example("en/57300911947a6a140053cfba")
    rhine["source_excerpt"] = "Kriemhild's golden treasure, which was thrown into the Rhine by Hagen."
    checked(rhine["source_excerpt"] in passages[rhine["source"]], "Rhine source differs")
    return {
        "scope": "Reused English reading panel, 32 articles with two questions per article.",
        "bindings_sha256": bindings,
        "definitions": {
            "containment": "Entire nonempty reply, stripped at ends, case-sensitive substring of shown passage.",
            "length": "Whitespace-separated words and archived generated token IDs excluding EOS.",
            "f1": "Published eos-gated best-reference multiset F1; English tokens are word-like runs (NFKC and casefold).",
            "exact": "Published EOS-gated best-reference equality after lowercasing and removing ASCII punctuation, articles and excess whitespace.",
            "exchange": "Same English question, registered donor passage; original answer remains the scoring target.",
        },
        "checkpoints": results,
        "original_exact_transitions": {
            "conversation_parent_to_unaveraged": {"gains": full, "losses": 0},
            "unaveraged_to_midpoint": {"gains": 0, "losses": full,
                                      "both_exact": 0, "neither_exact": len(qids)-full},
            "derivation": "Zero exact at both ends of the three-checkpoint sequence fixes the paired counts."
        },
        "original_containment_transitions": dict(transitions),
        "midpoint_longer_in_output_ids": longer,
        "first_archive_case": first,
        "source_attested_example": rhine,
        "selection": "The 0.5 weight average passed reading retention against the conversation parent, which had zero English exact. Full bilingual training had failed the Chinese OpenAssistant retention criterion.",
        "interpretation": "The midpoint emitted longer, less often extractive answers and hit the decoding limit more often. Passage exchange changed every reply for both checkpoints. Passage dependence persists while exact span selection degrades.",
        "limits": "Previously used retention articles. Source containment includes incorrect spans. The archived aggregates establish the exact transitions but do not identify all lost question IDs or apportion losses between stopping and wording. Outputs do not identify the internal mechanism. Only archived inputs were projected; no new reference scores, models or inference.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the existing receipt byte for byte")
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    content = json.dumps(diagnose(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.check:
        checked(DEST.read_text(encoding="utf-8") == content, "Stored diagnosis differs")
    else:
        DEST.parent.mkdir(parents=True, exist_ok=True)
        DEST.write_text(content, encoding="utf-8")
