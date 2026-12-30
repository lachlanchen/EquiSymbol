"""Reopen all 24 typed replies and compare with the same illustrated report questions."""

import sys
from collections import Counter
from zipfile import ZipFile
from research.printed_lines import (
    actual as before,
    whole as prior,
    delivery,
    study as ls,
)
from research.paper_on_desk.seal import tape
from equisymbol import paper_reader as p
from . import whole, study as s
from .study import c

EARLIER = "8f58346370f5556fa5c4362d13579149c3c03a3c14d8c0a0955ef56f3962f673"


def authenticated(doc, group):
    old = ls.read("whole", doc["parent"])
    baseline = {
        (x["source"], x["index"]): x
        for x in ls.rows(old, prior.LEDGER)
        if x["kind"] == "typed"
    }
    rows = iter(s.rows(doc, whole.LOG))
    seen = set()
    out = {}
    with ZipFile(s.file(doc, whole.FILES)) as z:

        def fetch(k):
            data = z.read(k)
            assert c.digest(data) == k
            seen.add(k)
            return data

        for (article, path), info in zip(group, doc["documents"], strict=True):
            assert info["sha"] == article["digest"] == c.sha(path)
            for j, text in enumerate(article["prompts"]):
                old_entry = baseline[article["digest"], j]
                cell = next(rows)
                assert (
                    cell["index"] == j
                    and cell["source"] == info["sha"]
                    and cell["kind"] == "typed"
                )
                assert cell["question"] == old_entry["question"] == c.digest(text)
                out[info["sha"], j, "typed"] = cell
                packet = cell["record"]
                if not packet:
                    assert cell["error"]
                    continue
                assert not cell["error"] and packet["model"] == doc["weights"]
                assert packet["document"] == old_entry["record"]["document"]
                assert packet["method"] == "link" and packet["reader"] == p.ROOT
                assert packet["question"] == old_entry["record"]["question"]
                for code in set(packet["hashes"].values()):
                    fetch(code)
                tape(packet["question"], fetch)
                assert [h["rank"] for h in packet["hits"]] == [1, 2, 3, 4, 5]
                for hit in packet["hits"]:
                    assert 1 <= hit["page"] <= info["pages"]
                    tape(hit["reading"], fetch)
                reply = packet["reply"]
                if reply:
                    assert reply["rank"] == 1 and 0 < reply["probability"] <= 1.00001
                    raw = tape(reply["original"], fetch)
                    rendered = tape(reply["proposed"], fetch)
                    if reply["source"] == "quote":
                        first = packet["hits"][0]
                        assert packet["quote_on_page"]["page"] == first["page"]
                        source = tape(first["reading"], fetch)
                        assert (
                            source.cells[reply["start"] : reply["end"]]
                            == rendered.cells
                        )
                        assert "evidence.png" in packet["hashes"]
                    else:
                        assert reply["source"] == "learned" and raw == rendered
        assert (
            set(z.namelist()) == seen and len(z.namelist()) == len(seen) == doc["blobs"]
        )
        assert sum(v.file_size for v in z.infolist()) == doc["bytes"]
    assert len(out) == 24 and next(rows, None) is None
    return out


def main(pin):
    t, b = s.begin(
        "actual",
        s.R / "whole.py",
        s.R / "actual.py",
        ls.R / "actual.py",
        ls.R / "whole.py",
        c.check(s.path("whole"), pin),
        c.check(ls.path("actual"), EARLIER),
    )
    doc = s.read("whole", pin)
    group = list(prior.original())
    rows = authenticated(doc, group)
    questions = c.read(ls.path("questions"), delivery.QUESTION)
    keyfile = ls.W / "pilot-key.json"
    b.update(c.pins([keyfile, ls.path("questions")]))
    keys = c.read(keyfile, questions["key_sha256"])
    earlier = ls.read("actual", EARLIER)
    assert earlier["source"] == doc["parent"]
    base = earlier["conditions"]["typed"]
    new = before.credit(doc, "typed", range(3), rows, group, keys, False)
    split = [
        before.credit(doc, "typed", [j], rows, group, keys, False)["counts"]
        for j in range(3)
    ]
    assert sum(split, Counter()) == new["counts"]
    changes = Counter()
    for a, z in zip(base["records"], new["records"], strict=True):
        assert a["paper"] == z["paper"] and a["index"] == z["index"]
        for k in ("first", "five", "answer_match"):
            if a[k] != z[k]:
                changes[k + ("/gain" if z[k] else "/loss")] += 1
    s.finish(
        "actual",
        t,
        b,
        earlier=EARLIER,
        source=pin,
        changes=changes,
        control=base["counts"],
        link=dict(**new, by_paper=split),
    )


if __name__ == "__main__":
    main(sys.argv[1])
