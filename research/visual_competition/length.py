"""Descriptive subsets of a previously sealed result. No model imports or inference."""

from collections import Counter, defaultdict
from pathlib import Path
from research.visual_dialogue import common as c
from research.printed_address import source
from . import study as s

PINS = {
    s.A
    / "recount.json": "7ee630d72fba789586a8d5d74c1eeba9ad072110fe7a9e45e075a4d07d21eb60",
    s.A
    / "result.json": "d7500d6a16296c17195a355240e6559946d15175248adf89d226e314803f98b3",
    s.A
    / "seal.json": "793acf3bb5aa466361639764331d1f7bdd7396354d2c8240f6f9eaa568bcdc25",
    s.A
    / "score.json": "ad77bc818ea22434b131171c2057fc354ca2bb8b930b94225597877fbc502791",
    s.A.parent
    / "printed-address/source.json": "0a2c5e8e8fd3f4d9416cbc766356d499cb06906065943b0292944221a2f374f9",
}


def derive():
    a, r, m, d, raw = [c.read(f, h) for f, h in PINS.items()]
    assert (
        a["verified"]
        and m["verified"]
        and [a["result"], r["seal"], m["score"]] == list(PINS.values())[1:4]
    )
    refs = c.consume(source.path("reference"), raw["files"]["reference"])
    rows = c.consume(s.W / s.CREDIT, r["ledger"])
    tabs = defaultdict(Counter)
    cases = Counter()
    for i, (ref, credit, record) in enumerate(
        zip(refs, rows, s.records(d), strict=True)
    ):
        assert ref["ordinal"] == credit["ordinal"] == record["ordinal"] == i
        assert (
            ref["rgb"] == credit["image"] == record["rgb"] and ref["id"] == record["id"]
        )
        q = credit["queries"]
        length = len(ref["name"])
        valid = bool(record["cases"])
        paid = q if valid else 0
        assert length > 0 and q == len(record["trials"]["early"]["order"])
        assert record["ns"] == credit["ns"]
        assert credit["outcomes"]["early"] == credit["outcomes"]["recheck"]
        cases[str(paid)] += 1
        for group in (
            "all",
            "supported" if valid else "unsupported",
            "codepoints-" + str(min(length, 9)),
            "1-3" if length <= 3 else "4+",
            "with-images" if paid else "no-images",
        ):
            t = tabs[group]
            t.update(
                dict(
                    n=1,
                    exact=int(credit["exact"]),
                    visited=q,
                    partial=paid,
                    full=96 * int(valid),
                    partial_ns=credit["ns"]["early"],
                    full_ns=credit["ns"]["full"],
                )
            )
            for k, o in credit["outcomes"].items():
                t[k + "-hit"] += int(o["hit"])
                t[k + "-joint"] += int(o["joint"])
    assert (
        tabs["all"]["n"] == 1584
        and tabs["all"]["partial"] == r["usage"]["actual_early"]
        and tabs["all"]["full"] == r["usage"]["actual_full"]
    )
    for k, v in r["groups"]["all"]["arms"].items():
        for e in ("hit", "joint"):
            assert v[e] == tabs["all"][k + "-" + e]
    return dict(
        bindings={
            **{str(k): v for k, v in PINS.items()},
            **c.pins([Path("research/visual_competition/length.py")]),
        },
        note="Descriptive after scoring. Codepoints of the normalized human label. Last bin includes lengths >=9. With-images indicates an actual second recognition call.",
        paid=cases,
        groups=dict(tabs),
    )


if __name__ == "__main__":
    print(c.save(s.A / "length.json", derive()))
