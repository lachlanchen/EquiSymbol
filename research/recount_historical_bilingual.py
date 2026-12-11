"""Recount released bilingual grades directly from public edition fields and generated IDs."""

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def load(p):
    return json.loads(p.read_bytes())


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def run():
    p = Path("evidence/multimodal/historical-glyph/bilingual")
    ids = Tokenizer.from_file(".local/multimodal/base/tokenizer.json")
    labels = {
        c: row
        for shard in Path("docs/glyphs/sources").glob("*.json")
        for c, row in load(shard).items()
    }
    roster = load(p / "reservation.json")
    outputs = load(p / "outputs.json")
    grades = load(p / "result.json")
    by_key = {(r["head"], r["arm"], r["condition"]): r for r in grades["grades"]}
    assert len(by_key) == len(outputs) == 4 * len(roster["test"])
    assert all(labels[c]["fit"] is False for c in roster["test"])
    assert all(labels[c]["fit"] is True for c in roster["train"])
    diffs = {}
    stops = Counter()
    for r in outputs:
        head, arm, cond = r["head"], r["arm"], r["condition"]
        decoded = ids.decode(r["ids"], skip_special_tokens=True)
        assert decoded.strip() == r["text"].strip()
        normalized_reply = normalized(decoded)
        english = any(
            re.search(
                "(?<![a-z])" + re.escape(normalized(word)) + "(?![a-z])",
                normalized_reply,
            )
            for word in re.split(r"[,;]", labels[head]["definition"])
            if word.strip()
        )
        chinese = normalized(labels[head]["shuowen"][0][2]) in normalized_reply
        g = by_key[head, arm, cond]
        assert (bool(english), chinese, bool(english and chinese)) == (
            g["english"],
            g["chinese"],
            g["both"],
        )
        if cond == "matched":
            diffs.setdefault(head, {})[arm] = int(g["both"])
        stops[arm + "/" + cond + "/" + r["stop"]] += 1
    v = np.array([diffs[c]["fitted"] - diffs[c]["released"] for c in roster["test"]])
    gen = np.random.default_rng(20261211)
    interval = np.quantile(
        gen.choice(v, (10000, len(v))).mean(1), [0.025, 0.975]
    ).tolist()
    result = dict(
        verified=len(outputs),
        n=len(v),
        gain=int((v > 0).sum()),
        loss=int((v < 0).sum()),
        ci=interval,
        stops=dict(stops),
        outputs=hashlib.sha256((p / "outputs.json").read_bytes()).hexdigest(),
    )
    (p / "recount.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    run()
