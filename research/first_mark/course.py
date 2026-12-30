"""Project the original training data through anonymous glyphs before adaptation."""

import sys
import json
from collections import Counter

from radial.ilm.tokens import lexicon
from . import study as s
from .study import prior, c, m


def make(materials):
    begin = s.start(
        "course", prior.path("materials"), prior.path("source"), s.R / "course.py"
    )
    assert materials == s.FIT
    doc, book = s.curves()
    origin = prior.read("source", doc["source"])
    joint = lexicon()
    codes = {v: i + 1 for i, v in enumerate(book.letters)}
    assert tuple(joint.known(g) for g in book.cells[1:]) == book.letters

    def passage(value):
        ids = [codes[k] for k in value]
        return "".join(book.letters[i - 1] for i in ids)

    rows = []
    ids = Counter()
    examples = set()
    stats = Counter()
    for i, r in enumerate(prior.records(origin, "sources/train.jsonl.gz")):
        # Six published ids occur twice on different requests. Preserve both
        # original positions and require distinct complete training examples.
        assert r["group"] == "train"
        ids[r["id"]] += 1
        examples.add((r["passage"], r["question"], r["answer"]))
        story = passage(r["passage"])
        q = passage(r["question"])
        target = r["answer"]
        actions = book.target(target)
        result = book.cells_for(actions)
        assert result is not None and actions[-1] == m.END
        assert tuple(book.cells[codes[k]] for k in target) == result.cells
        prompt = book.prompt(story, q)
        assert 0 < len(target) <= m.LIMIT
        rows.append(dict(i=i, id=r["id"], prompt=prompt, answer=actions))
        stats["marks"] += len(target)
        stats["noncanonical"] += int(book.partner.encode(target) != actions[:-1])
        stats["prompt"] += len(prompt)
        stats["target"] += len(actions)
        stats["max_prompt"] = max(stats["max_prompt"], len(prompt))
        stats["max_answer"] = max(stats["max_answer"], len(actions))
    assert len(examples) == len(rows) == s.TRAIN
    stats["distinct_ids"] = len(ids)
    stats["repeated_ids"] = sum(n > 1 for n in ids.values())
    files = {s.COURSE: c.rows(s.W / s.COURSE, rows)}
    stats["examples"] = len(rows)
    available = set(book.starts) - {book.space}
    print(json.dumps([stats, len(book.actions), len(available)]), flush=True)
    s.finish(
        "course",
        begin,
        files=files,
        training=stats,
        materials=materials,
        alphabet=book.digest,
        actions=len(book.actions),
        represented=len(available),
        prompt=m.INSTRUCTION,
        visual=doc["palette"]["glyphs"],
        source=doc["source"],
        verified=True,
    )


if __name__ == "__main__":
    make(*sys.argv[1:])
