"""No reference answers. Verify each posterior, empty event and evidence strip."""

from collections import Counter
import math
import sys
from zipfile import ZipFile
from research.paragraph_arithmetic import seal as old
from . import emit, study as s
from .study import calc


def check(one, row, pictures, cuts, text):
    gate = one["gate"]
    p = old.compute(
        old.verify_blob(pictures.z, one["weights"]),
        row["points"],
        one["at"],
        one["quote"],
        one["branches"],
    )["ordinary"]
    best = one["best"]
    for k in ["kind", "slot", "value", "aliases"]:
        assert p[k] == best[k]
    assert (
        abs(best["mass"] - p["mass"]) < 1e-10
        and abs(best["witness_mass"] - p["witness"]) < 1e-10
    )
    assert gate["script"] in (0, 1) and gate["cutoff"] == cuts[gate["script"]]
    odds = math.log(p["mass"]) + gate["evidence"]
    assert abs(odds - gate["log_odds"]) < 1e-6
    r = math.exp(gate["evidence"])
    assert abs(gate["empty"] - 1 / (1 + r)) < 1e-7
    assert abs(gate["probability"] - p["mass"] * (r / (1 + r))) < 1e-7
    assert gate["declined"] == (gate["log_odds"] < gate["cutoff"])
    out = one["response"]
    if gate["declined"]:
        assert out is None
        return "empty"
    assert out["stop"] == "complete" and out["operation"] == old.g.NAMES[p["kind"]]
    assert all(out[k] == v for k, v in best.items())
    pictures.check(out["output"])
    marks = out["operands"]
    for z in marks:
        assert 0 <= z["start"] < z["stop"] <= row["length"]
        pictures.check(z["source"])
        pictures.check(z["read"])
        if text is not None:
            page = old.Folio(
                tuple(
                    old.lexicon().alphabet.spelling.cell(a)
                    for a in text[z["start"] : z["stop"]]
                )
            ).strip_labels()
            assert (
                z["read"] == z["source"]
                and page.fingerprint == z["source"]["fingerprint"]
            )
    if p["kind"] == 0:
        lo, w = divmod(p["slot"], 96)
        assert (
            len(marks) == 1
            and marks[0]["start"] == lo
            and marks[0]["stop"] == lo + w + 1
        )
        assert marks[0]["read"] == out["output"]
    else:
        assert old.g.reference(out["output"]["text"]) == p["value"]
        assert [row["points"][j] for j in p["operands"]] == [
            [z["start"], z["stop"], z["units"]] for z in marks
        ]
    return out["operation"]


def feed(a, h):
    for i, x in enumerate(calc.rows(a, "dev/inputs.gz")):
        yield (
            dict(
                corpus="drop",
                view="typed",
                group=x["key"],
                i=i,
                id=x["id"],
                length=len(x["passage"]),
                prompt_length=len(x["question"]),
            ),
            x["passage"],
        )
    for item, _, _ in emit.photos(a, h):
        yield item, None


def read(pin):
    d = s.read("read", pin)
    assert d["verified"] and d["drop"] == s.ARITHMETIC and d["bilingual"] == emit.PANEL
    for k in d["files"]:
        s.file(d, k)
    return d


def main(pin):
    t, b = s.begin(
        "freeze",
        *emit.dependencies(),
        s.R / "seal.py",
        s.path("read"),
        calc.R / "seal.py",
    )
    d = read(pin)
    a, h = emit.panels()
    calibration = s.read("calibration", d["calibration"])
    assert d["fits"] == calibration["fits"]
    n = 0
    counts = {k: Counter() for k in s.ARMS}
    with ZipFile(s.file(d, emit.IMAGES)) as z:
        assert (
            z.testzip() is None
            and len(set(z.namelist())) == len(z.namelist()) == d["images"]
        )
        pictures = old.Pictures(z)
        for row, (meta, paper) in zip(s.rows(d, emit.DATA), feed(a, h), strict=True):
            n += 1
            if n % 2048 == 0:
                print(n, flush=True)
            assert all(row[k] == v for k, v in meta.items())
            if row.get("error") is not None:
                assert (
                    paper is None
                    and row["error"] in ("camera", "typeface")
                    and "parts" not in row
                )
                for k in s.ARMS:
                    counts[k]["failed"] += 1
                continue
            assert len(row["points"]) <= 80 and sorted(row["parts"]) == sorted(s.ARMS)
            if paper is not None:
                assert row["points"] == [
                    [p.start, p.stop, p.value]
                    for p in list(old.g.scan(old.g.spelling(paper)))[:80]
                ]
            for k in s.ARMS:
                counts[k][
                    check(
                        row["parts"][k],
                        row,
                        pictures,
                        calibration["scales"][k]["cuts"],
                        paper,
                    )
                ] += 1
    assert n == 11310 == d["source_views"] and all(
        sum(r.values()) == n for r in counts.values()
    )
    s.finish(
        "freeze",
        t,
        b,
        read=pin,
        measurements=n * 2,
        verified=True,
        packets=len(pictures.known),
        counts=counts,
        files=d["files"],
    )


if __name__ == "__main__":
    main(sys.argv[1])
