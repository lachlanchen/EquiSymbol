"""Partition the frozen edit counts by space and other character errors."""

from collections import Counter, defaultdict
import sys
from rapidfuzz.distance import Levenshtein
from equisymbol.letter_parts import alphabet as abc
from . import study as s, reserve, capture
from .study import c


def measure(actual, read):
    seen = abc.tidy(read or "")
    edits = Levenshtein.editops(actual, seen)
    counts = Counter(
        spaces=actual.count(" "),
        letters=len(actual) - actual.count(" "),
        fields=1,
        deleted=sum(e.tag == "delete" for e in edits),
        missed=sum(e.tag == "delete" and actual[e.src_pos] == " " for e in edits),
        inserted=sum(e.tag == "insert" and seen[e.dest_pos] == " " for e in edits),
        edits=len(edits),
        collapsed=Levenshtein.distance(actual.replace(" ", ""), seen.replace(" ", "")),
    )
    assert counts["collapsed"] <= counts["edits"]
    return counts


def main(pin):
    t, b = s.begin("spacing", s.R / "space_loss.py", c.check(s.path("check"), pin))
    check = s.read("check", pin)
    result = s.read("result", check["result"])
    opened = s.read("reopen", result["reopen"])
    answers = s.read("replies", opened["answers"])
    source = s.read("capture", answers["capture"])
    pop = s.read("population", opened["population"])
    refs = {r["rank"]: r for r in s.rows(pop, reserve.PAGES)}
    stats = defaultdict(lambda: defaultdict(Counter))
    used = set()
    for v in s.rows(source, capture.TRACES):
        key = (v["rank"], v["mode"], v["face"], v["kind"])
        assert key not in used
        used.add(key)
        row = refs[v["rank"]]
        stats[row["lang"]][v["mode"]].update(measure(row[v["kind"]], v["labels"]))
    assert len(used) == 3072
    for lang, both in stats.items():
        for name, w in both.items():
            expected = result["report"][lang]["table"][name]["camera"]
            assert all(w[k] == expected[k] for k in ("fields", "edits", "deleted"))
            assert w["letters"] + w["spaces"] == expected["chars"]
    s.finish("spacing", t, b, check=pin, analysis=stats)


if __name__ == "__main__":
    main(*sys.argv[1:])
