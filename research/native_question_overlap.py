"""Screen full public questions and passages against the actual native training text."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
from research.public_qa_data import OUT, WORK, data, norm, sha, write
from research.vision_paths import ilm_root

RUN = Path(".local/native-glyph-v1")
PUBLIC = Path("evidence/native-glyph-v1")


def read(path):
    return json.loads(path.read_bytes())


def panel_matcher(reservation):
    if sha(WORK / "inputs.json") != reservation["inputs"]:
        raise ValueError("Published question panel changed")
    if sha(RUN / "transfer.json") != read(PUBLIC / "transfer-reservation.json")["roster"]:
        raise ValueError("Translation panel changed")
    selected = {r["id"].removesuffix("/image") for r in read(WORK / "inputs.json")}
    patterns = defaultdict(list)
    def enroll(case, field, phrase):
        normalized = norm(phrase)
        if normalized:
            patterns[normalized].append((case, field))
    for row in data():
        case = row["id"]
        if case not in selected:
            continue
        enroll(case, "question", row["question"])
        for i, s in enumerate(row.get("aliases", [])):
            enroll(case, f"alias{i}", s)
        if "passage" in row:
            enroll(case, "passage", row["passage"])
    for row in read(RUN / "transfer.json")["translations"]:
        for lang in ("en", "zh"):
            enroll(f"flores/{row['index']}", lang, row[lang])

    sys.path.insert(0, str(WORK / "deps"))
    import ahocorasick
    machine = ahocorasick.Automaton()
    for pattern, addresses in patterns.items():
        machine.add_word(pattern, addresses)
    machine.make_automaton()
    return machine, patterns


def scan(raw):
    manifest = read(ilm_root() / "artifacts/e66b_like_text/B/manifest.json")
    reservation = read(OUT / "reservation.json")
    machine, patterns = panel_matcher(reservation)
    hits = defaultdict(set)
    counts = Counter()
    def check(source, text):
        counts[source] += 1
        for _, addresses in machine.iter(norm(text)):
            hits[source].update(addresses)

    file_hash = hashlib.sha256()
    with raw.open("rb") as f:
        for line in f:
            file_hash.update(line)
            s = json.loads(line)["text"]
            if int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % 100 != 0:
                check("pretraining_documents", s)
    if file_hash.hexdigest() != manifest["file_sha256"] or counts["pretraining_documents"] != manifest["training_lines"]:
        raise ValueError("Original pretraining text or split differs")
    for row in read(WORK / "character-clause-reading/train.json"):
        check("paired_character_qa", row["prompt"] + "\n" + row["answer"])
    dialogue = RUN / "dialogue"
    source = read(PUBLIC / "dialogue-data.json")
    for name in ("train.json", "train.u16"):
        if sha(dialogue / name) != source["files"][name]:
            raise ValueError("Training conversation inputs changed")
    tokenizer = Tokenizer.from_file("models/native-glyph/tokenizer.json")
    tokens = np.memmap(dialogue / "train.u16", dtype="<u2", mode="r")
    for offset, prefix, length, _, _ in read(dialogue / "train.json"):
        ids = tokens[offset:offset+prefix+length].tolist()
        check("conversation_training_windows", tokenizer.decode(ids, skip_special_tokens=False))
    old = OUT / "overlap.json"
    if sha(old) != reservation["overlap"]:
        raise ValueError("Earlier supervised overlap screen changed")
    result = dict(method="Full NFKC/casefold/alphanumeric substring within one source record. Translation and supplied English aliases included.",
                  pretraining_sha=file_hash.hexdigest(), reservation=sha(OUT / "reservation.json"),
                  prior_supervised_screen=sha(old), fields=sum(map(len, patterns.values())), distinct_patterns=len(patterns),
                  counts=dict(counts), hits={source:sorted(hits[source]) for source in counts},
                  scope="The conversation screen covers the actual retained token windows. Paraphrases and short shared fragments may remain.")
    write(PUBLIC / "question-exposure.json", result)
    print(result["counts"], {s:len(v) for s,v in result["hits"].items()}, flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mini_jsonl",type=Path)
    scan(parser.parse_args().mini_jsonl)
