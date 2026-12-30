"""Authenticate both layers of every output before any answer column is read."""

from collections import Counter
from zipfile import ZipFile
import sys
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from . import study as s


def proposal(rec, arm, meta, read):
    original = read(rec["source_eqg"])
    answer = read(rec["answer_eqg"])
    assert rec["photographed"] == (rec["view"] != "type")
    assert 1 <= rec["n"] <= 4096 and 1 <= rec["q"] <= 256
    assert answer.corrections == original.corrections == 0
    assert len(original.ink) == rec["length"] == len(answer.ink) > 0
    assert len(answer.unidentified) == rec["unknown"]
    assert rec["text"] == (None if answer.unidentified else "".join(answer.characters))
    i, j, k = rec["start"], rec["end"], rec["word"]
    if k is None:
        assert 0 <= i < j <= rec["n"] and j - i == rec["length"]
    else:
        assert 0 <= k < 8 and i is None and j is None
        assert rec["answer_eqg"] == rec["source_eqg"]  # learned glyph-bank response
    if arm == "joint":
        assert k is None
        assert rec["language"] in (0, 1)
        return rec["log_odds"] < meta["cuts"][rec["language"]]
    return k == 2


def inspect(arm, doc, rows, lex):
    counts = Counter()
    names = set()
    with ZipFile(s.file(doc, arm + ".zip")) as archive:

        def read(key):
            names.add(key)
            return Carrier.receive(lex, s.blob(archive, key))

        for req, row in zip(
            s.requests(rows), s.entries(doc, arm + ".jsonl.gz"), strict=True
        ):
            assert all(row[k] == v for k, v in req.items())
            assert row["seconds"] >= 0
            counts["total"] += 1
            if row["failure"] is not None:
                assert row["failure"] in ("printer", "page", "question")
                assert not set(row) & {"text", "reject", "answer_eqg", "source_eqg"}
                assert (row["failure"] == "printer") == (
                    req["page"] is None or req["question"] is None
                )
                counts[row["failure"]] += 1
                continue
            assert req["page"] and req["question"]
            reject = proposal(row, arm, doc, read)
            assert reject == row["reject"]
            counts["packets"] += 2
            counts["reject"] += int(reject)
            counts["unknown"] += bool(row["unknown"])
        assert names == set(archive.namelist()) and len(names) == doc["unique"] == len(
            archive.namelist()
        )
    assert counts["total"] == len(s.VIEWS) * s.TOTAL
    return counts


def main(source, *pins):
    t, b = s.begin(
        "seal",
        s.ROOT / "seal.py",
        s.path("sources"),
        "equisymbol/visible_reply.py",
        *[s.path(a) for a in s.ARMS],
    )
    roster = s.read("sources", source)
    rows = list(s.entries(roster, s.SOURCE))
    assert len(rows) == s.TOTAL
    with ZipFile(s.file(roster, s.PICS)) as z:
        for key in z.namelist():
            s.blob(z, key)
    auth = dict(zip(s.ARMS, pins, strict=True))
    checks = {}
    lex = lexicon()
    for arm, pin in auth.items():
        doc = s.read(arm, pin)
        assert doc["sources"] == source
        checks[arm] = inspect(arm, doc, rows, lex)
        print(arm, checks[arm], flush=True)
    s.finish("seal", t, b, verified=True, checks=checks, readers=auth, sources=source)


if __name__ == "__main__":
    main(*sys.argv[1:])
