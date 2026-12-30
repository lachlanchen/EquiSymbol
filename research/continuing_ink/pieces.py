"""Check whether credited answers remain non-contiguous after normalisation.

Only the anonymous count tables leave the workstation. No model is loaded.
"""

from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path
import re
import string
from .constructions import PUBLIC, ID, CHECKED, load


def words(text):
    folded = text.lower().translate(str.maketrans("", "", string.punctuation))
    return tuple(re.sub(r"\b(a|an|the)\b", " ", folded).split())


def contains(seq, t):
    n = len(t)
    return bool(n) and any(
        seq[i : i + n] == t for i in range(len(seq) - n + 1) if seq[i] == t[0]
    )


def pieces(seq, *sources):
    """Fewest nonempty contiguous runs with reuse and reordering, or None."""
    n = len(seq)
    best = [0] + [n + 1] * n
    for i in range(n):
        if best[i] > n:
            break
        for j in range(i + 1, n + 1):
            if not any(contains(source, seq[i:j]) for source in sources):
                break
            best[j] = min(best[j], best[i] + 1)
    return best[-1] if best[-1] <= n else None


def records(entry, path):
    raw = load(Path(".local") / ID / path, entry["files"][path])
    for row in gzip.decompress(raw).splitlines():
        yield json.loads(row)


def shared_training(targets, iterator):
    """Find only the reference sequences present anywhere in a training answer."""
    index = {}
    for t in targets:
        if t:
            index.setdefault(t[0], set()).add(t)
    found = set()
    for item in iterator:
        seq = words(item["answer"])
        for i, word in enumerate(seq):
            if word in index:
                options = index[word]
                hits = {t for t in options if seq[i : i + len(t)] == t}
                options.difference_update(hits)
                found.update(hits)
                if not options:
                    del index[word]
    return found


def tally(t, shared, *sources):
    if len(t) < 3:
        return "shorter"
    if t in shared:
        return "answer_bank"
    for name, src in zip(("passage", "question"), sources, strict=True):
        if contains(src, t):
            return name
    k = pieces(t, *sources)
    if k == 1:
        raise ValueError("missed contiguous span")
    return "new_words" if k is None else ("two_runs" if k == 2 else "more_runs")


def checked(pin):
    guard = json.loads(load(PUBLIC / "check.json", pin))
    grades = json.loads(load(PUBLIC / "result.json", guard["result"]))
    seal = json.loads(load(PUBLIC / "seal.json", grades["seal"]))
    src = json.loads(load(PUBLIC / "source.json", seal["source"]))
    frozen = json.loads(load(PUBLIC / "read.json", seal["read"]))
    assert seal["verified"] and guard["verified"]
    refs = list(records(src, "sources/answers.jsonl.gz"))
    training = (
        record
        for name in ("coqa", "train")
        for record in records(src, f"sources/{name}.jsonl.gz")
    )
    targets = {words(t) for item in refs for t in item["answers"]}
    shared = shared_training(targets, training)
    n = 0
    runs = {}
    outputs = records(frozen, "answers/replies.jsonl.gz")
    for item, ref, grade in zip(
        records(src, "sources/input.jsonl.gz"),
        refs,
        records(grades, "scores.jsonl.gz"),
        strict=True,
    ):
        assert item["id"] == ref["id"] == grade["id"]
        n += 1
        trials = [next(outputs) for _ in range(3)]
        assert all(r["id"] == item["id"] for r in trials)
        assert [r["trial"] for r in trials] == ["clean", "stream", "displaced"]
        cells = words(item["passage"]), words(item["question"])
        tags = {words(a): tally(words(a), shared, *cells) for a in ref["answers"]}
        novel = {"two_runs", "more_runs", "new_words"}
        parts = ["all"]
        if not item["prior"]:
            parts.append("new")
        if grade["eligible"]["neither"] and grade["eligible"]["new_wording"]:
            parts.append("absent")
        if set(tags.values()) <= novel:
            parts.append("needs_construction")
            if not item["prior"]:
                parts.append("new_needs_construction")
        for part in parts:
            group = runs.setdefault(item["group"], {}).setdefault(
                part, dict(n=0, methods={})
            )
            group["n"] += 1
            for k, raw in grade["scores"].items():
                j = 0 if k.startswith("clean_") else (2 if k == "displaced" else 1)
                arm = k.partition("_")[2] or "continue"
                answer = (
                    trials[j]["root"] if arm == "root" else trials[j]["writers"][arm]
                )["answer"]
                value = answer["text"] if answer else None
                t = words(value) if value is not None else ()
                assert int(raw["valid"] and t in tags) == raw["exact"]
                assert int(raw["valid"] and value in ref["answers"]) == raw["literal"]
                counter = group["methods"].setdefault(k, Counter())
                for score in ("literal", "exact"):
                    if raw[score]:
                        counter[(score + "_" + tags[t])] += 1
                    counter[score] += raw[score]
                    counter[score + "_constructed"] += int(
                        raw[score] and tags[t] in novel
                    )
    assert n == guard["questions"] and next(outputs, None) is None
    return dict(
        check=pin,
        exploratory=True,
        minimum_words=3,
        unique_answers=len(targets),
        in_training_answers=len(shared),
        groups=runs,
    )


def main():
    values = checked(CHECKED)
    content = (json.dumps(values, sort_keys=True, indent=2) + "\n").encode()
    path = PUBLIC / "pieces.json"
    if path.is_file() and path.read_bytes() != content:
        raise ValueError("changed output")
    path.write_bytes(content)
    print(sha256(content).hexdigest())


if __name__ == "__main__":
    main()
