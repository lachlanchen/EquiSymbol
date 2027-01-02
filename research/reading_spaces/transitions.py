"""Describe changed answer locations by simultaneous change in visible wording."""

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path("evidence/stream-v1/reading-spaces")
RESULT = "b7465b452365a4c72727738d6dee5ccffef4b4276e5a5a05109943be88f78d2f"
CHECK = "6444122e338597e8a69d25c784b8d287181efdabcb20e9363c29c41ae9a076a8"
LIMITS = "6e4b14ae22579fb9d1b1f04332ee7e68073971a6ecb3d5cf0ca247438110c79a"


def checked(path, signature):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != signature:
        raise ValueError(path.name)
    return data


def paired(outcomes, a, b):
    """Each table cell counts an article and face, including joint failures."""
    assert len(outcomes) == 256
    tables = {
        name: Counter(gain=0, loss=0, correct=0, miss=0)
        for name in ("both", "new", "lost", "neither")
    }
    for row in outcomes.values():
        old, new = row[a], row[b]
        label = ("neither", "new", "lost", "both")[
            old["available"] * 2 + new["available"]
        ]
        outcome = ("miss", "gain", "loss", "correct")[
            old["located"] * 2 + new["located"]
        ]
        tables[label][outcome] += 1
    return tables


def main():
    result = json.loads(checked(ROOT / "result.json", RESULT))
    for name, pin in (("check", CHECK), ("limits", LIMITS)):
        assert json.loads(checked(ROOT / (name + ".json"), pin))["result"] == RESULT
    data = checked(
        Path(".local/stream-v1/reading-spaces/outcomes.gz"),
        result["files"]["outcomes.gz"],
    )
    raw = [json.loads(row) for row in gzip.decompress(data).splitlines()]
    assert len(raw) == 3456
    studies = {}
    for language, report in result["report"].items():
        data = {}
        for row in raw:
            if row["lang"] == language and row["mode"] in ("parts", "peak", "gaps"):
                r = data.setdefault((row["rank"], row["face"]), {})
                assert row["mode"] not in r
                r[row["mode"]] = row["qa"]
        assert len(data) == 256 and all(len(row) == 3 for row in data.values())
        tables = {}
        for a, b in (("parts", "peak"), ("peak", "gaps"), ("parts", "gaps")):
            table = paired(data, a, b)
            key = b + "_vs_" + a
            for category in ("gain", "loss"):
                assert (
                    sum(c[category] for c in table.values())
                    == report["pairs"][key]["located"][category]
                )
            for mode, kind in ((a, "lost"), (b, "new")):
                assert (
                    sum(table["both"].values()) + sum(table[kind].values())
                    == report["table"][mode]["qa"]["available"]
                )
            tables[key] = table
        studies[language] = tables
    out = dict(
        result=RESULT,
        check=CHECK,
        limits=LIMITS,
        source=result["files"]["outcomes.gz"],
        verified=True,
        binding=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        tables=studies,
    )
    print(json.dumps(out, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
