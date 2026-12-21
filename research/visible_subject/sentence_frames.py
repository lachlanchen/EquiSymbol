"""Natural word boundaries for future visible-subject training.

The registered source in frames.py and its control checkpoints are immutable.
"""

from collections import Counter
import gzip
import hashlib
import itertools
import json
from pathlib import Path
from . import frames, questions

BASE = Path("evidence/stream-v1/visible-subject")
INPUT = Path(".local/stream-v1/visible-subject/companions/changes.jsonl.gz")
REGISTERED = "786b48ec3ab3d2b61c3ffd2463114d0d5cc4c785385278ac62f45741256cd27d"


def english():
    """Yield original template, corrected template and type of junction in pool order."""

    def case(o):
        return o[0].upper() + o[1:]

    for intro, phrase, obj, end in itertools.product(*frames.EN):
        assert phrase and obj and not phrase.endswith(" ") and not obj.startswith(" ")
        old = case(intro + phrase + obj + end)
        new = case(intro + phrase + " " + obj + end)
        yield old, new, ("to_subject" if obj == "@" else "to_word")


def pools(lang):
    """Drop-in frame pools for new experiments. Preserve size, order and sampling odds."""
    if lang not in ("en", "zh"):
        raise ValueError(lang)
    old = frames.pools(lang)
    if lang == "zh":
        return old
    main = [b for _, b, _ in english()]
    assert len(main) == len(old[0])
    return [main, old[1]]


def audit():
    manifest = BASE / "companions.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != REGISTERED:
        raise ValueError("Companion manifest changed")
    q = json.loads(manifest.read_bytes())
    labels = q["files"][INPUT.name]
    if hashlib.sha256(INPUT.read_bytes()).hexdigest() != labels:
        raise ValueError("Training labels changed")
    table = {k: (s, kind) for k, s, kind in english()}
    original, short = map(set, frames.pools("en"))
    assert table.keys() == original and original.isdisjoint(short)
    held = {s for pair in questions.EN for s in pair}
    assert not (held & (original | short | {s for s, _ in table.values()}))
    counts = Counter()
    words = set()
    langs = Counter()
    with gzip.open(INPUT, "rt") as file:
        for i, line in enumerate(file):
            r = json.loads(line)
            assert i == r["index"]
            langs[r["lang"]] += 1
            s = r["frame"]
            if r["lang"] == "en":
                assert s in original or s in short
                fixed, kind = table.get(s, (s, "standalone"))
                counts[kind] += 1
                if fixed != s:
                    words.add(s)
    assert langs == q["by_language"] and sum(counts.values()) == langs["en"]
    return dict(
        companions=REGISTERED,
        labels=labels,
        by_language=dict(langs),
        english=dict(counts),
        distinct_affected=len(words),
        english_evaluation_frames=len(held),
        english_evaluation_frame_overlap=0,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
