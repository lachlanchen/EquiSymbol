"""Validate all source addresses and returned ink in both readers before any score."""

from collections import Counter
import math
import sys
from zipfile import ZipFile
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from . import sources, study as s
from .inference import POLICIES


def confirm(answer, read, n, photo):
    assert answer["stop"] == "complete"
    original = read(answer["source_eqg"])
    shown = read(answer["answer_eqg"])
    assert not original.corrections and not shown.corrections
    assert len(original.ink) == len(shown.ink) == answer["length"] > 0
    assert len(shown.unidentified) == answer["unknown"]
    assert answer["text"] == (None if shown.unidentified else "".join(shown.characters))
    i, j = answer["start"], answer["end"]
    assert 0 <= i < j <= n and j - i == answer["length"] <= 96
    if photo:
        assert len(answer["boxes"]) == answer["length"] and all(
            len(b) == 4 for b in answer["boxes"]
        )
    else:
        assert answer["boxes"] is None


def integrity(arm, doc, rows, lex):
    count = Counter()
    all_names = set()
    with ZipFile(s.file(doc, arm + "-answers.zip")) as z:

        def read(key):
            all_names.add(key)
            return Carrier.receive(lex, s.blob(z, key))

        for req, x in zip(
            sources.requests(rows),
            s.entries(doc, arm + "-answers.jsonl.gz"),
            strict=True,
        ):
            assert all(x[k] == v for k, v in req.items())
            assert x["seconds"] >= 0
            count["n"] += 1
            if x["failure"] is not None:
                assert x["failure"] in ("printer", "input") and "choices" not in x
                assert (x["failure"] == "printer") == (
                    req["page"] is None or req["question"] is None
                )
                count[x["failure"]] += 1
                continue
            count["admitted"] += 1
            assert (
                0 < x["n"] <= 4096
                and 0 < x["q"] <= 256
                and x["photographed"] == (x["view"] != "type")
            )
            assert set(x["choices"]) == set(POLICIES)
            for a in POLICIES:
                confirm(x["choices"][a], read, x["n"], x["photographed"])
            assert (
                x["language"] in (0, 1)
                and math.isfinite(x["odds"])
                and math.isfinite(x["map_log_odds"])
            )
            assert x["decline"] == (x["odds"] <= doc["threshold"]) and x[
                "original_decline"
            ] == (x["map_log_odds"] < doc["legacy"][x["language"]])
            assert (
                0 < x["peak"] <= 1 and 0 <= x["best_value"] <= x["overlap_value"] <= 1
            )
            assert x["shifted"] == (x["choices"]["best"] != x["choices"]["original"])
            count["original_to_f64"] += x["shifted"]
            count["location_changes"] += x["choices"]["best"] != x["choices"]["overlap"]
            count["declines"] += x["decline"]
        assert (
            len(all_names) == doc["unique"] == len(z.namelist())
            and set(z.namelist()) == all_names
        )
    assert count["admitted"] == doc["audit"]["scores"]
    return dict(count)


def closure(joint, review, pin):
    hashes = {"joint": joint, "review": review}
    docs = {k: s.read(k + "-answers", v) for k, v in hashes.items()}
    source = s.read("sources", pin)
    official = sources.authority(source["calibration"])
    for k, doc in docs.items():
        assert (
            doc["arm"] == k
            and doc["source"] == pin
            and doc["reader"] == official[k]["reader"]
        )
        assert (
            doc["threshold"] == official[k]["tuned"]["threshold"]
            and doc["legacy"] == official[k]["legacy"]
        )
        for name in doc["files"]:
            s.file(doc, name)
    for name in source["files"]:
        s.file(source, name)
    return source, docs


def main(joint, review, pin):
    tic, b = s.begin(
        "seal",
        s.ROOT / "seal.py",
        s.ROOT / "emit.py",
        s.ROOT / "inference.py",
        s.ROOT / "sources.py",
        s.path("joint-answers"),
        s.path("review-answers"),
        s.path("sources"),
        "equisymbol/visible_reply.py",
    )
    source, docs = closure(joint, review, pin)
    rows = list(s.entries(source, s.SOURCE))
    lex = lexicon()
    assert len(rows) == source["n"]
    with ZipFile(s.file(source, s.PICS)) as z:
        used = {
            r[k] for r in rows for k in ("page_png", "query_png") if r[k] is not None
        }
        assert used == set(z.namelist()) and all(s.blob(z, key) for key in used)
    ok = {arm: integrity(arm, doc, rows, lex) for arm, doc in docs.items()}
    assert all(x["n"] == 3 * source["n"] for x in ok.values())
    s.finish(
        "seal",
        tic,
        b,
        joint=joint,
        review=review,
        source=pin,
        n=source["n"],
        checked=ok,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
