"""After selection, distinguish retained hits from replacements in the old panels."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path("evidence/stream-v1/retained-actions")
CERT = "7081f54279557ca3035113acb7ae339060433da9a944b7bad3d03263b4dcfa76"


def verified(path, pin):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(path)
    return raw


def partition(x, y):
    cnt = [0] * 4
    for a, b in zip(x, y, strict=True):
        assert a in (0, 1) and b in (0, 1)
        cnt[2 * a + b] += 1
    neither, new, lost, kept = cnt
    assert kept + lost == sum(x) and kept + new == sum(y)
    return dict(kept=kept, lost=lost, gained=new, neither=neither)


def main():
    check = json.loads(verified(ROOT / "check.json", CERT))
    result = json.loads(verified(ROOT / "result.json", check["result"]))
    name = "retained.gz"
    source = result["files"][name]
    rows = gzip.decompress(
        verified(Path(".local/stream-v1/retained-actions") / name, source)
    )
    events = [json.loads(x) for x in rows.splitlines()]
    assert check["verified"] and check["choice"] == result["decision"]["choice"]
    assert len(events) == len({(x["corpus"], x["i"]) for x in events}) == 1656
    out = {}
    for lang, ref in result["retention"].items():
        block = out[lang] = {}
        data = [x["fields"] for x in events if x["corpus"] == lang]
        assert len(data) == ref["n"]
        for key in ("hit",) if lang == "switch" else ("hit", "quote", "refusal"):
            items = {}
            for model in data[0]:
                flags = [x[model][key] for x in data]
                assert sum(flags) == ref[model][key]
                items[model] = flags
            block[key] = {
                k: partition(items["incoming"], v)
                for k, v in items.items()
                if k != "incoming"
            }
    print(
        json.dumps(
            dict(
                analysis="descriptive, after selection",
                reader=check["choice"],
                check=CERT,
                table=out,
                source=source,
                script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
