"""Compare the browser responses with the already measured single-question calls."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from . import study as s, judge
from .study import c


def check_run(data, info):
    assert data["port_closed"]
    earlier = s.load("result", info["dependencies"][0])[0]
    expected = earlier["cases"][::4]
    assert len(expected) == 4
    baseline = earlier["checks"]["before"]
    result = {"plain": {k: v == baseline[k] for k, v in data["plain"].items()}}
    table = {}
    for case in expected:
        prefix = "%02d" % case["id"]
        for k, v in case["answers"].items():
            if k == "different":
                continue
            table[prefix + "-" + k] = (v, prefix)
    if "again" in earlier["checks"]:
        table["again-first"] = (earlier["checks"]["again"], None)
    assert set(table) == set(data["cases"])
    ledger = s.ledger("fixed", s.load("fixed", earlier["phase"])[0]["ledger"])
    for key, (wanted, prefix) in table.items():
        small = data["cases"][key]
        fields = dict(
            stream=small["answer"]["eqg"] == wanted["answer"],
            drawing=small["answer"]["png"] == wanted["png"],
        )
        fields.update(
            {
                k: small[k] == wanted[k]
                for k in ("stop", "index", "final")
                if k in wanted
            }
        )
        if prefix:
            name = key.split("-")[1]
            old = ledger["issued"][prefix][name]
            root = s.W / "fixed" / "output" / old["path"]
            ref = c.read(root / "reply.json", old["manifest"])["files"]
            fields.update(
                source=small["source"]
                == ledger["pages"][earlier["cases"][int(prefix) - 1]["source"]][
                    "pixels"
                ],
                question=small["question"]
                == ref.get("request.png", ref["question.png"]),
            )
            if "command" in small:
                assert set(small["command"]) == {"eqg", "png"}
                for k, h in small["command"].items():
                    fields["command_" + k] = h == ref["command." + k]
        result[key] = fields
    return result


def main(pin):
    t = s.start("display", False)
    info, b = s.load("browser", pin)
    b |= c.pins([s.R / "display.py"])
    raw = s.ledger("browser", info["ledger"])
    comparison = check_run(raw, info)
    assert len(raw["screens"]) == 6
    eligible = all(all(v.values()) for v in comparison.values())
    files = raw["downloads"] | {k + ".png": v for k, v in raw["screens"].items()}
    assert len(files) == len(raw["downloads"]) + len(raw["screens"])
    root = s.W / "browser" / "output"
    for f, key in files.items():
        c.check(root / f, key)
    with TemporaryDirectory(dir=s.A) as work:
        directory = Path(work) / "captures"
        for f in raw["screens"]:
            judge.public(directory, root / (f + ".png"), f + ".png")
        visible = judge.publish(directory, s.A / "browser")
    s.save(
        "display",
        t,
        b,
        browser=pin,
        comparison=comparison,
        matched=eligible,
        downloads=raw["downloads"],
        cases=raw["cases"],
        screens=visible,
    )
    print("compared", len(comparison), "matched", eligible, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
