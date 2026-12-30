"""Compare the visible cells of differently compressed EQG records on closed trials."""

from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from radial import stream_exchange as wire
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from research.portable_lines import study as s
from research.portable_lines.study import c

TEST = "ab76c0b9a63717c0abe9f305bd2f11c14f3310e72a19c9b2d9db81d6d4d7f8f0"
PRIOR = "fb7f66775f0423197ae00b2eba62ae07ddbed83cc396342e279753cd76bcd359"


def main():
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= 2 << 30 and __debug__
    bindings = c.pins(
        [
            Path("research/compare_print_packets.py"),
            "research/portable_lines/study.py",
            "research/visual_dialogue/common.py",
            "equisymbol/portable_lines/exchange.js",
            "radial/stream_exchange.py",
            "equisymbol/visible_reply.py",
            s.A / "browser.json",
            s.A / "result.json",
            s.PREV / "lines.json",
        ]
    )
    result = s.verified("result", TEST)
    new = s.verified("browser", result["browser"])
    old = c.read(s.PREV / "lines.json", PRIOR)
    table = [
        r
        for r in c.consume(s.MEDIA / "lines.jsonl.gz", old["files"]["lines.jsonl.gz"])
        if r["part"] == "intact"
    ]
    items = c.consume(
        s.W / "submissions.jsonl.gz", new["files"]["submissions.jsonl.gz"]
    )
    tally = Counter()
    dictionary = lexicon()
    with ZipFile(
        c.check(s.MEDIA / "strips.zip", old["files"]["strips.zip"])
    ) as a, ZipFile(c.check(s.W / "returns.zip", new["files"]["returns.zip"])) as b:
        for l, r in zip(table, items, strict=True):
            assert all(l["ref"][k] == v for k, v in r["request"].items())
            tally["all"] += 1
            prev = l["reply"]
            files = r["files"]
            if r["answer"]["error"]:
                tally["error"] += 1
                continue
            if "source" not in files:
                tally["new_bank"] += 1
                continue
            tally["new_quote"] += 1
            if not l["trace"] or not l["trace"]["boxes"]:
                continue
            tally["two_quotes"] += 1
            same = [v[:4] for v in r["answer"]["meta"]["cuts"]] == l["trace"]["boxes"]
            x = a.read(prev["raw"])
            y = b.read(files["source"])
            assert c.digest(x) == prev["raw"] and c.digest(y) == files["source"]
            tally["identical_boxes"] += same
            tally["identical_files"] += int(x == y)
            # Compare pixel dimensions and RGBA values separately from EQG hashes.
            ca, cb = (Carrier.receive(dictionary, v) for v in (x, y))
            assert ca.corrections == cb.corrections == 0

            def raw(carrier):
                return [(v.width, v.height, v.rgba) for v in carrier.ink.cells]

            equal = raw(ca) == raw(cb)
            tally["same_pixels"] += equal
            tally["same_addresses"] += ca.addresses == cb.addresses
            tally["same_locations_and_pixels"] += equal and same
            tally["tiles_at_same_locations"] += len(cb.ink) if same else 0
            restored = wire.dumps(wire.loads(y, dictionary))
            assert wire.dumps(wire.loads(x, dictionary)) == x
            tally["same_repacked"] += restored == x
            if same:
                assert equal and restored == x and ca.addresses == cb.addresses
    assert (
        tally["all"] == 768
        and tally["identical_boxes"] == result["overall"]["layout_equal"]
        and tally["identical_files"] == result["overall"]["same_source"]
    )
    print(dict(tally), flush=True)
    s.release("packets", t, bindings, summary=dict(tally), prior=PRIOR, grade=TEST)


if __name__ == "__main__":
    main()
