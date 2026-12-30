"""Extract two public examples from the returned packets, without image transforms."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

EVIDENCE = Path("evidence/stream-v1/writing-application")
CHECKED = "567ac9bf8394d1a7f2b3fbbd58dbae165a8703e01b70aa6d0c7aba24c34aefe4"


def checked(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(path)
    return data


def keep(path, raw):
    if path.exists():
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)


def main():
    record = json.loads(checked(EVIDENCE / "result.json", CHECKED))
    assert record["verified"] and record["first_reproduced"]
    run = json.loads(checked(EVIDENCE / "run.json", record["primary"]))
    calls = gzip.decompress(
        checked(EVIDENCE / "calls.jsonl.gz", run["files"]["calls.jsonl.gz"])
    )
    pictures = {
        x["example"]: x["record"]
        for x in map(json.loads, calls.splitlines())
        if x["view"] == "picture"
    }
    assert sorted(pictures) == list(range(12))
    diff = next(
        j
        for j, u in sorted(pictures.items())
        if u["answers"]["continue"]["proposed"]["text"]
        != u["answers"]["root"]["proposed"]["text"]
    )
    out = EVIDENCE / "examples"
    out.mkdir(exist_ok=True)
    ix = {"verified": CHECKED, "examples": []}
    checked(EVIDENCE / "replies.zip", run["files"]["replies.zip"])
    with ZipFile(EVIDENCE / "replies.zip") as z:
        for j in (0, diff):
            row = pictures[j]
            candidate = row["answers"]["continue"]
            raw = {k: v["input"]["png"] for k, v in row["documents"].items()}
            raw.update({k: v["evidence"]["png"] for k, v in row["answers"].items()})
            raw.update(
                {
                    k + "-surface": v["proposed"]["png"]
                    for k, v in row["answers"].items()
                }
            )
            files = {}
            for tag, h in raw.items():
                data = z.read(h)
                assert sha256(data).hexdigest() == h
                path = out / (h + ".png")
                keep(path, data)
                with Image.open(path) as im:
                    size = list(im.size)
                files[tag] = dict(sha256=h, size=size)
            ix["examples"].append(
                dict(
                    index=j,
                    files=files,
                    answers={
                        k: v["proposed"]["text"] for k, v in row["answers"].items()
                    },
                    routes=[
                        [v["route"], v["field"], v["site"]] for v in candidate["trace"]
                    ],
                )
            )
    keep(
        EVIDENCE / "examples.json",
        (json.dumps(ix, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode(),
    )


if __name__ == "__main__":
    main()
