"""Run every input through the complete optical and lexical ABI, without prediction."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

from radial.stream_actions import Alphabet
from radial.stream_factor_code import VisualChannel
from radial.stream_page_language import PageLanguage
from radial.stream_partner import request, LIMIT, STOPS, OPEN
from radial.stream_tape import Joint
from radial.stream_visible_law import Index
from research import emit_stream_page_language as run
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write
from research.stream_exam_kit import save_rows

data = run.data
CARD = data.OUT / "admission.json"
DIGEST = data.ROOT / "preparation.jsonl.gz"
SRC = "research/check_stream_page_inputs.py"


def untrained(joint):
    fake = PageLanguage.__new__(PageLanguage)
    channel = VisualChannel(Alphabet.qwen(joint.alphabet.spelling))
    fake.partner = SimpleNamespace(make=lambda p, history: request(channel, p, history=history))
    fake.index = Index(Joint(channel.alphabet), STOPS)
    fake.book = fake.index.book()
    return fake


def check(joint, m, requests, folder):
    stage = []
    peaks = Counter()
    counts = Counter()
    with ZipFile(data.PHOTOS) as images, ZipFile(folder / "temp.zip", "w") as z:
        scratch = run.Archive(z, joint)
        for i, r in enumerate(requests):
            if i % 300 == 0:
                print(i, "of", len(requests), flush=True)
            q, wire = run.prepare(m, scratch, r, images)
            assert q.ids[0] == OPEN and len(q.planes) == int(bool(r["image"]))
            family = run.group(r)
            peaks[family] = max(peaks[family], len(q.ids))
            assert len(q.ids) + data.old.CAP[r["task"]] <= LIMIT
            counts.update(
                text=len(r["text"]), patches=sum(p.length for p in q.planes), addresses=len(q.ids)
            )
            stage.append(dict(key=r["key"], source=wire, prompt=q.describe()))
    return stage, peaks, counts


def main(pin):
    t = perf_counter()
    unit = cpu()
    assert not CARD.exists() and not DIGEST.exists()
    _, _, requests = data.verify(pin)
    _, joint = data.old.lexicon()
    m = untrained(joint)
    print("ready", m.index.size, flush=True)
    with TemporaryDirectory(dir=data.ROOT) as d:
        rows, largest, positions = check(joint, m, requests, Path(d))
    local = save_rows(DIGEST, rows)
    summary = dict(
        inputs=pin,
        script=sha(SRC),
        bindings=run.pins(),
        digest=local,
        outputs=len(rows),
        max_prompt=largest,
        positions=positions,
        cost=receipt(unit, t),
    )
    write(CARD, summary)
    print(sha(CARD), largest, positions, summary["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
