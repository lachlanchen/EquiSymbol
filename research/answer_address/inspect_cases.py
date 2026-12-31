"""Inspect the first successful or unsuccessful action, retaining failures."""

import sys
from zipfile import ZipFile
from research.paragraph_arithmetic import seal as old
from . import study as s, grade, emit, seal
from .study import c, calc


def specimens(d, out):
    selected = out["decision"]["selected"]
    seen = set()
    a, h = emit.panels()
    entries = iter(emit.photos(a, h))
    pages = iter(calc.rows(a, "dev/inputs.gz"))
    for source, key in zip(
        s.rows(d, emit.DATA), s.rows(out, grade.LEDGER), strict=True
    ):
        assert key["id"] == source["id"]
        if source["view"] == "typed":
            row = next(pages)
            assert row["id"] == source["id"]
            p, q = row["passage"], row["question"]
        else:
            actual, p, q = next(entries)
            assert all(source[k] == v for k, v in actual.items())
        if source["view"] == "moved":
            continue
        result = key[selected]
        item = source.get("parts", {}).get(selected)
        label = "-".join(
            [
                key["corpus"],
                key["view"],
                result["status"],
                "hit" if result["em"] else "miss",
            ]
        )
        if label in seen:
            continue
        seen.add(label)
        yield label, key["i"], item, p, q


def main(pin):
    t, b = s.begin(
        "inspection",
        *grade.dependencies(),
        s.R / "inspect_cases.py",
        s.path("verification"),
        s.path("result"),
    )
    checked = s.read("verification", pin)
    assert checked["verified"]
    result = s.read("result", checked["result"])
    frozen = s.read("freeze", result["freeze"])
    d = seal.read(frozen["read"])
    selected = result["decision"]["selected"]
    with ZipFile(s.file(d, emit.IMAGES)) as archive:
        records = []
        for label, i, case, p, q in specimens(d, result):
            output = case["response"] if case is not None else None

            def place(v):
                return c.digest(v) if v is not None else None

            address = None if output is None else output["output"]["packet"]
            if address is not None:
                ink = old.Carrier.receive(
                    old.lexicon(), old.verify_blob(archive, address)
                )
                assert ink.ink.fingerprint == output["output"]["fingerprint"]
            records.append(
                dict(
                    label=label,
                    index=i,
                    page=place(p),
                    question=place(q),
                    packet=address,
                    reply=None if output is None else output["output"]["text"],
                    operand_sites=[]
                    if output is None
                    else [[k["start"], k["stop"]] for k in output["operands"]],
                )
            )
    file = "inspection.gz"
    files = {file: c.rows(s.W / file, records)}
    assert list(s.rows(dict(files=files), file)) == records
    s.finish(
        "inspection",
        t,
        b,
        verified=True,
        verification=pin,
        policy=selected,
        examples=[{"label": r["label"], "index": r["index"]} for r in records],
        files=files,
    )


if __name__ == "__main__":
    main(sys.argv[1])
