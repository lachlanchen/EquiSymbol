"""First successes, mistakes and erasure changes, retaining original pixel credit."""

import sys
from research.point_and_read.examples import install
from . import study as s
from .study import p, c


def sample(items):
    first = {}
    bycase = {(r["family"], r["direction"], r["view"]): r for r in items}
    for r in items:
        if r["view"] == "erased" and r["family"] % 2 == 0:
            a, b = [r["arms"][k]["issued"] for k in ("control", "absence")]
            if a and not b:
                first.setdefault("safer", [r])
            if b:
                first.setdefault("false_return", [r])
            if b and not a:
                first.setdefault("worse", [r])
            continue
        if r["view"] != "standard" or r["direction"] != "first":
            continue
        twin = bycase[(r["family"], "second", "standard")]
        both = [r, twin]
        missing = bycase[r["family"], "absent", "standard"]
        a, b = [
            all(z["arms"][arm]["hit"] for z in both) for arm in ("control", "absence")
        ]
        if b:
            first.setdefault("right", both)
        else:
            first.setdefault("wrong", both)
        if a != b:
            first.setdefault("gain" if b else "loss", both)
        if missing["arms"]["absence"]["issued"]:
            first.setdefault("invented", [missing])
        if missing["arms"]["absence"]["hit"]:
            first.setdefault("unavailable", [missing])
    return first


def main(pin):
    t, b = s.begin(
        "examples",
        s.R / "examples.py",
        p.R / "examples.py",
        s.path("recount"),
        s.path("result"),
        s.A / "outcomes.jsonl.gz",
    )
    verification = s.read("recount", pin)
    result = s.read("result", verification["result"])
    rows = [
        r
        for r in c.consume(s.A / "outcomes.jsonl.gz", result["ledger"])
        if r["split"] == "fresh"
    ]
    addresses = {}
    cases = {}
    public = s.A / "examples"
    for lang in ("en", "zh"):
        addresses[lang] = {}
        for category, chosen in sample([r for r in rows if r["lang"] == lang]).items():
            tags = []
            for r in chosen:
                tag = f'{r["index"]}-{r["view"]}'
                tags.append(tag)
                if tag in cases:
                    continue
                issued = {}
                base = public / tag
                assert (
                    install(
                        base,
                        "input.png",
                        c.check(s.B / (tag + ".png"), r["source"]).read_bytes(),
                    )
                    == r["source"]
                )
                for arm, x in r["arms"].items():
                    folder = s.W / arm / ("fresh-" + tag)
                    rec = c.read(folder / "reply.json", x["receipt"])
                    files = {}
                    entries = rec.get("sheet", {}).get("entries", [])
                    for e in entries:
                        assert e["addresses"] and all(
                            a["license"] in ("Public domain", "CC0", "CC0 1.0")
                            for a in e["addresses"]
                        )
                    for name, digest in rec["files"].items():
                        raw = c.check(folder / name, digest)
                        if name in ("answer.png", "answer.eqg", "reference.png"):
                            files[name] = install(base / arm, name, raw.read_bytes())
                            assert files[name] == digest
                    issued[arm] = dict(
                        status=x["status"],
                        heading=x["head"],
                        stop=x["stop"],
                        receipt=x["receipt"],
                        files=files,
                        credit=entries,
                        focus=rec["focus"],
                    )
                cases[tag] = dict(
                    input=r["source"],
                    subject=r["head"],
                    erased=r["view"] == "erased",
                    lang=r["lang"],
                    requested=r["fields"],
                    arms=issued,
                )
            addresses[lang][category] = tags
    s.publish("examples", t, b, recount=pin, chosen=addresses, cases=cases)


if __name__ == "__main__":
    main(*sys.argv[1:])
