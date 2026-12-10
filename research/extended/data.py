"""Stream all distinct training stories into a portable uint16 corpus."""
import json
from pathlib import Path

import numpy as np

from research.chat_assets import checksum
from research.story.data import BOUNDARY, Codec, PINS, ROOT as PILOT, SIZE, key, records
from research.story.train import write

ROOT = Path(".local/extended")
OUT = Path("evidence/extended")


def main():
    import hashlib
    ROOT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for split, expected in PINS.items():
        assert checksum(PILOT / (split + ".txt")) == expected
    prior = json.loads(Path("evidence/story/corpus.json").read_text())
    assert checksum(PILOT / "codec.json") == prior["codec_sha256"]
    words = json.loads((PILOT / "codec.json").read_text())["words"]
    codec = Codec(words)
    valid = {key(t): t for t in records(PILOT / "valid.txt")}
    order = sorted(valid, key=lambda h: hashlib.sha256(("equisymbol-v1:" + h).encode()).digest())
    assert order[:512] == prior["panels"]["dev"] + prior["panels"]["test"]
    panels = {"dev": order[:256], "test": order[512:1024]}
    for split, hashes in panels.items():
        write(ROOT / (split + ".json"), [{"sha256": h, "text": valid[h]} for h in hashes])
    used = set(valid)
    frequency = np.zeros(SIZE, dtype=np.int64)
    row_count = byte_count = 0
    buffer = []
    temp = ROOT / "train.u16.tmp"
    def flush(stream):
        ids = np.asarray(buffer, dtype="<u2")
        stream.write(ids.tobytes())
        frequency[:] += np.bincount(ids, minlength=SIZE)
        buffer.clear()
    with temp.open("wb") as stream:
        for story in records(PILOT / "train.txt"):
            h = key(story)
            if h in used:
                continue
            used.add(h)
            ids = codec.encode(story)
            assert codec.decode(ids) == story
            buffer.append(BOUNDARY)
            buffer.extend(ids)
            row_count += 1
            byte_count += len(story.encode())
            if len(buffer) >= 250000:
                flush(stream)
        flush(stream)
    temp.replace(ROOT / "train.u16")
    rank = np.argsort(-frequency, kind="stable").tolist()
    write(ROOT / "codec.json", {"words": words, "layout": rank})
    write(OUT / "corpus.json", {"source_sha256": PINS, "training_stories": row_count,
          "train_bytes": byte_count, "train_tokens": int(frequency.sum()),
          "train_sha256": checksum(ROOT / "train.u16"), "codec_sha256": checksum(ROOT / "codec.json"),
          "prior_corpus_sha256": checksum(Path("evidence/story/corpus.json")), "panels": panels})


if __name__ == "__main__":
    main()
