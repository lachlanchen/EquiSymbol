"""Fit no labels. Evaluate a fixed visual proposal on development shapes only."""

from collections import Counter
import sys
from . import study as s
from . import development, stream_helpers
from .study import c
from equisymbol.reading_tables.forms import Observer
from equisymbol.paired_stream import PairedStrip
from equisymbol.letter_parts import port


def diagnostics(pin, forms):
    t, b, base = s.begin(
        "adjustment",
        [
            s.R / "adjustment.py",
            s.R / "development.py",
            s.R / "stream_helpers.py",
            s.R / "panel.py",
            s.E / "forms.py",
            s.path("forms"),
        ],
        "development",
        pin,
    )
    doc = s.read("forms", forms)
    template = Observer.load(s.W / "forms.npz", doc["files"]["forms.npz"])
    counts = {}
    examples = []
    pages = c.read(s.W / "development.json", base["files"]["development.json"])
    for i, (_, digest, page, key) in enumerate(development.sources(base["panel"])):
        assert digest == pages[i]["source"]
        path = "development/" + digest + ".eqr"
        pair = PairedStrip.loads(c.check(s.W / path, base["files"][path]).read_bytes())
        scores = template.propose(pair)
        patched, history = template.choose(pair, scores)
        assert pair.original == patched.original
        old = stream_helpers.written(pair, pages[i]["picture"])
        result = stream_helpers.written(patched, pages[i]["picture"])
        events = []
        for pos, (value, similarity, lead, face) in scores.items():
            before = port.meaning(pair.reading.cells[pos])
            after = port.meaning(patched.reading.cells[pos])
            events.append(
                dict(
                    position=pos,
                    old=before,
                    new=after,
                    proposed=value,
                    score=similarity,
                    gap=lead,
                    face=face,
                )
            )
        label, g = development.check(page, key, result)
        earlier = development.check(page, key, old)[1]
        g["changes"] = len(history["changes"])
        g["proposed"] = len(events)
        g["previous"] = earlier["read"]
        assert g["located"] == earlier["located"]
        counts.setdefault(label, Counter()).update(g)
        examples.append(dict(source=digest, events=events))
    print({k: (v["previous"], v["read"], v["changes"]) for k, v in counts.items()})
    for k, r in counts.items():
        assert base["counts"][k]["read"] == r["previous"]
    files = {"adjustment.jsonl.gz": c.rows(s.W / "adjustment.jsonl.gz", examples)}
    s.finish("adjustment", t, b, files, development=pin, forms=forms, counts=counts)


if __name__ == "__main__":
    diagnostics(*sys.argv[1:])
