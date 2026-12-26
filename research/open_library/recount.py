"""Cut the reply sheet again and address the pictures against the numbered page."""

from collections import Counter
from io import BytesIO
from zipfile import ZipFile
import json
import sys
import numpy as np
from PIL import Image
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from equisymbol.visual_dialogue import ink, reading, print_run
from research.visual_dialogue import common as c
from research.glyph_citations import study as prior
from . import study as s


def check(z, t, correct, expected):
    info = t["live"]
    if info["answer"] is None:
        assert t["words"] is None and t["selected"] is None
        return False, False

    def read(k):
        h = info["files"][k]
        b = z.read(h + "." + k.split(".")[-1])
        assert c.digest(b) == h
        return b

    with Image.open(BytesIO(read("sheet.png"))) as p:
        same = ink.visual_hash(p) == correct["rgb"]
        cells = [Glyph.from_image(p.crop(b)) for b in info["sheet"]["preview_boxes"]]
        assert [x.digest for x in cells] == t["sheet"]["slots"]
    with Image.open(BytesIO(read("answer.png"))) as p:
        got = print_run.recover(p, info["answer"]["boxes"])
    assert got == reading.opaque(read("answer.eqg"))
    prefix = reading.opaque(read("prefix.eqg"))
    words = reading.opaque(read("words.eqg"))
    assert prefix.cells + words.cells == got.cells
    actions = [int(np.argmax(a)) for a in t["selected"]["logits"]]
    reaches = actions[-1] == 0
    assert [cells.index(x) + 1 for x in prefix.cells] + (
        [0] if reaches else []
    ) == actions
    exact = same and reaches and [x.digest for x in prefix.cells] == expected
    completed = t["words"]["record"]["boundaries"][-1][0] in ("stop", "close")
    try:
        visible = (
            lexicon().alphabet.spelling.bytes(Folio(got.cells[len(prefix) :])).decode()
        )
        assert visible == t["words"]["record"]["text"]
        prose = sum(map(str.isalpha, visible)) >= 8
    except UnicodeDecodeError:
        assert t["words"]["record"]["text"] is None
        prose = False
    return exact, exact and completed and prose


def main(pin):
    start = s.begin("recount")
    grade = s.read("result", pin)
    seal = s.read("mask", grade["mask"])
    run = s.read("write", seal["write"])
    data = prior.read("data", run["data"])
    old = prior.read("result", prior.read("recount", run["control"])["result"])
    votes = json.loads(c.check(s.W / "votes.json", grade["ballot"]).read_bytes())
    sources = c.consume(prior.W / "sources.jsonl.gz", data["sources"])
    labels = c.consume(prior.W / "targets.jsonl.gz", data["references"])
    reference = c.consume(prior.W / "joined.jsonl.gz", old["rows"])
    outcomes = c.consume(s.W / "answers.jsonl.gz", run["outputs"])
    rows = c.consume(s.W / "joined.jsonl.gz", grade["rows"])
    pools = {p: [] for p in ("sign", "word")}
    with ZipFile(c.check(s.W / "packets.zip", run["archive"])) as z:
        for a, b, d, e, r in zip(
            sources, labels, reference, outcomes, rows, strict=True
        ):
            assert (
                len(r["turns"]) == 2
                and a["rank"] == b["rank"] == d["rank"] == e["rank"] == r["rank"]
            )
            for i, t in enumerate(r["turns"]):
                target = b["marks"] if i == 0 else list(reversed(b["marks"]))
                exact, whole = check(z, e["turns"][i], a["supplied"], target)
                assert (exact, whole) == (t["first"]["ordered"], t["first"]["whole"])
                base = d["turns"][i]["methods"]["original"]["actual"]
                assert t["mixed"]["whole"] == base["whole"]
            pools[a["pool"]].append(r)
    gates = []
    for k, items in pools.items():
        assert len(items) == 32
        r = grade["pools"][k]
        delta = []
        for t in items:

            def pair(m):
                return int(all(x[m]["whole"] for x in t["turns"]))

            delta.append(pair("first") - pair("mixed"))
        rng = np.random.default_rng(1200684)
        sample = rng.choice(delta, size=(10000, 32)).sum(1) / 32
        assert np.array_equal(
            np.percentile(sample, [2.5, 97.5]), [r["lower"], r["upper"]]
        )
        assert (sum(delta) / 32, delta.count(1), delta.count(-1)) == (
            r["gain"],
            r["wins"],
            r["losses"],
        )
        gates.append(r["lower"] > 0 and sum(delta) > 0)
    assert all(gates) == grade["advantage"]
    assert Counter(m["grade"] for m in votes.values()) == sum(
        (Counter(g["first"]["meaning"]) for g in grade["pools"].values()), Counter()
    )
    s.publish(
        "recount",
        start,
        grade["bindings"] | s.bind(s.path("result"), s.R / "recount.py"),
        result=pin,
        requests=128,
        comparisons=64,
        intervals=2,
        advantage=all(gates),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
