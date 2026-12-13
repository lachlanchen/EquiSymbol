"""Copy only the supplied-page interventions out of the private panel key."""

import subprocess
import json
import sys
from research.stream_boundary_panel import HOME, PANEL, PUB, TRUTH, sha, read, write, h, inputs

PROJECTION = HOME / "page_sources.json"
RECORD = PUB / "projection.json"


def main(pin):
    cards = inputs(pin)
    x = read(PANEL)
    assert not RECORD.exists() and x["truth"] == sha(TRUTH)
    a = json.loads(subprocess.check_output(["jq", "-c", ".addresses", str(TRUTH)]))
    pairs = {h(c["body"]["sentence"]) for c in cards if c["tag"]["route"].startswith("quotation-")}
    assert len(pairs) == len(a) * 2
    for m, r in zip(x["quotations"], a, strict=True):
        assert set(r) == {"i", "title", "questions", "page", "exchanged", "marks", "donor"}
        assert r["i"] == m["i"] and h(r["title"]) == m["head"]
        assert all(
            h(q) == v["question"] in pairs for q, v in zip(r["questions"], m["questions"], strict=True)
        )
        assert len(r["marks"]) == 2
    write(PROJECTION, a)
    write(
        RECORD,
        dict(panel=pin, program=sha(__file__), input=x["truth"], sources=sha(PROJECTION), count=len(a)),
    )
    print("verified", len(a), sha(RECORD))


if __name__ == "__main__":
    main(*sys.argv[1:])
