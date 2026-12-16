"""Replay the original sealed question roster. Keep every wording local."""

from pathlib import Path
import json
from hashlib import sha256
from .compile import require, sha
from collections import Counter

EDITION = Path("evidence/stream-v1/ancient/chronicle")
PRIVATE = Path(".local/stream-v1/ancient/chronicle")
EARLIER = EDITION / "reader" / "parity.json"
RESERVE = EDITION / "reservation.json"
SOURCES = PRIVATE / "questions.json"
ANSWERS = PRIVATE / "reader" / "portable-parity" / "deliveries.jsonl.gz"
ROSTER = "7c6f3d4d489979b0ca4227275a9b14071ab80a1a39723449d86790af10b061de"
PARITY = "91f66fdf6d55623565ee1df38829bccc3671a98f316672c26e551993cf6ec247"


def roster():
    require(sha(RESERVE) == ROSTER, "Question reservation")
    spec = json.loads(RESERVE.read_bytes())
    raw = SOURCES.read_bytes()
    require(sha256(raw).hexdigest() == spec["source"], "Question bytes")
    data = json.loads(raw)
    require(
        len(data) == 7074 and Counter(c["split"] for c in data) == spec["by_split"], "Original roster"
    )
    rows = [c for c in data if c["split"] not in {"legacy", "direct"}]
    require(len({r["id"] for r in rows}) == len(rows) == 6882, "Atlas enrollment")
    panel = {}
    for lang in ["en", "zh"]:
        main = [c for c in rows if c["split"] == "page" and c["lang"] == lang]
        require(len(main) == 1280, "Full question block")
        chosen = {}
        for c in main:
            # Only the identity in the original question. No predicted or reference result.
            chosen.setdefault(c["question"][c["at"]], c["id"])
        require(len(chosen) == 256, "Subject identities")
        panel[lang] = list(chosen.values())[:16]
    return rows, panel
