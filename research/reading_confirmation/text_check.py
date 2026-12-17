"""Independent text-only check of all responses without a scorer or a model import."""

import gzip
import hashlib
import json
from pathlib import Path

PUB = Path("evidence/stream-v1/reading-confirmation")
DIR = Path(".local/stream-v1/reading-confirmation")


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(path)
    if path.suffix == ".gz":
        return [json.loads(x) for x in gzip.decompress(data).splitlines()]
    return json.loads(data)


def main():
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    src = checked(
        PUB / "sources.json", "0d355be4fb1de43132ba1b929b3d9ec0bc5ab9e5b74eb3f0d838669d6489c759"
    )
    ref = checked(
        PUB / "result.json", "810666a2f3294a2373fcc5d2d1b6b672a19a241329d600be03c12079c30b96c9"
    )
    visual, generated = [
        checked(PUB / name, pin)
        for name, pin in zip(("freeze.json", "generator.json"), ref["inputs"], strict=True)
    ]
    page = {d["id"]: d for d in checked(DIR / "sources.json", src["inputs"])}
    labels = {d["id"]: d for d in checked(DIR / "targets.json", src["targets"])}
    scored = checked(DIR / "grades.gz", ref["ledger"])
    original = checked(DIR / "uncut/calls.gz", visual["files"]["calls.gz"])
    outside = checked(DIR / "generator.jsonl.gz", generated["answers"])
    raw = {}

    def norm(t):
        return "".join(c for c in (t or "") if not c.isspace())

    for row in original:
        condition = row["condition"]
        assert condition in ("aligned", "erased")
        method = row["camera"] + "-" + row["format"] + ("-erased" if condition == "erased" else "")
        raw[row["id"], row["slot"], method] = norm(row["reply"].get("spelling"))
    for row in outside:
        raw[row["id"], row["slot"], "qwen-" + row["format"]] = (
            norm(row["text"]) if row["stop"] == "eos" else ""
        )
    assert len(raw) == len(original) + len(outside) == 5632
    counts = {}
    for d in scored:
        q = d["id"]
        p = page[q]
        assert d["key"] == p["key"] == labels[q]["key"]
        for model, pair in d["scores"].items():
            hits = []
            term = "exact" if model.startswith("qwen") else "spelling"
            for index, spans in enumerate(labels[q]["targets"]):
                expected = {norm(p["passage"][i:j]) for i, j in spans}
                assert expected and "" not in expected
                hit = raw.pop((q, index, model)) in expected
                assert hit == pair[index][term]
                hits.append(hit)
            assert len(hits) == 2
            for key, value in (
                (model + ":" + term, sum(hits) / 2),
                (model + ":" + term + ":pair", int(all(hits))),
            ):
                counts[d["key"], key] = counts.get((d["key"], key), 0) + value
    assert not raw and len(counts) == 88
    for (group, label), total in counts.items():
        cell = ref["stats"]["collections"][group]
        assert total / cell["n"] == cell["rates"][label]["value"]
    print(
        len(scored),
        "documents,",
        len(original) + len(outside),
        "response texts,",
        len(counts),
        "confirmed rates",
    )


if __name__ == "__main__":
    main()
