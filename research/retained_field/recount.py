"""Cross-check saved session answers against earlier timings without another model call."""

from hashlib import sha256
import gzip
import json
from pathlib import Path

E = Path("evidence/stream-v1")
D = Path(".local/stream-v1")
CURRENT = "e11ef72b3dfd1afb20192c2a08b2288ffc5a446190981969088e47751e631a8a"


def verify(path, expected):
    if not __debug__ or sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Source differs: " + str(path))
    return path


def rows(path, key):
    with gzip.open(verify(path, key), "rt", encoding="utf-8") as f:
        return [json.loads(v) for v in f]


def screen(value):
    fields = (
        "camera status stop start end locations text unknown original visual".split()
    )
    raw = json.dumps(
        {k: value.get(k) for k in fields},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return sha256(raw.encode()).hexdigest()


def main():
    record = json.loads(verify(E / "retained-field/result.json", CURRENT).read_bytes())
    previous = json.loads(
        verify(E / "field-sessions/result.json", record["previous"]).read_bytes()
    )
    first = rows(D / "field-sessions/sessions.jsonl.gz", previous["log"])
    later = rows(D / "retained-field/replies.jsonl.gz", record["log"])
    assert len(first) == len(later) == 512
    for a, b in zip(first, later, strict=True):
        assert all(
            a[k] == b[k]
            for k in ("index", "address", "page", "question", "earlier", "group")
        )
        assert b["former"] == a["initial"]["digest"]
        for j in ("initial", "anonymous", "repeat"):
            assert b[j]["same"] == (b[j]["digest"] == b["earlier"])
    timed = json.loads(
        verify(E / "one-field/paragraphs.json", record["paragraphs"]).read_bytes()
    )
    history = {
        k: rows(D / "one-field/paragraphs" / (k + ".gz"), timed["files"][k + ".gz"])
        for k in ["timing", "answers"]
    }
    paragraphs = [r for r in later if r["group"] != "scans"]
    assert len(paragraphs) == 256
    originals = 0
    for r in paragraphs:
        index = r["index"]
        saved = history["answers"][index]["outputs"]["aligned"]["auto"]
        turns = [v for v in history["timing"] if v["index"] == index]
        assert sorted(v["sweep"] for v in turns) == [0, 1, 2]
        assert screen(turns[0]["reply"]) == r["earlier"]
        originals += int(
            all(screen(v["reply"]) == screen(saved) == r["earlier"] for v in turns)
        )

    def against(k):
        chosen = [r for r in paragraphs if r["diagnostic"]["camera"] == k]
        return dict(
            cases=len(chosen),
            same_current=sum(
                r["diagnostic"]["replay"]
                == r["diagnostic"]["retained"]
                == r["initial"]["digest"]
                for r in chosen
            ),
            current_equals_historical=sum(
                r["diagnostic"]["replay"] == r["earlier"] for r in chosen
            ),
        )

    def summarize(key):
        return dict(
            repetition=sum(
                len({r[k]["digest"] for k in ("initial", "anonymous", "repeat")}) == 1
                for r in key
            ),
            historical=sum(r["initial"]["digest"] == r["earlier"] for r in key),
        )

    out = dict(
        protocol=record["rule"],
        result=CURRENT,
        linked_rows=512,
        earlier=summarize(first),
        retained=summarize(later),
        all_three_historical_passes_equal=originals,
        line_branch=against("lines"),
        scan_branch_on_print=against("scan"),
        changed_from_history=[
            dict(
                address=r["address"],
                camera=r.get("diagnostic", {}).get("camera"),
                fields=r["initial"]["different"],
            )
            for r in later
            if not r["initial"]["same"]
        ],
        checker=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    print(json.dumps(out, ensure_ascii=True, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
