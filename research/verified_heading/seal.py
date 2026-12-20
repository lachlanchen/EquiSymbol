"""Replay heading verification and all emitted pixels before scoring."""

from collections import Counter
from dataclasses import asdict
import sys
from zipfile import ZipFile
from research.visual_focus.check import verify_row
from .replies import ledger, c, v, verify_name
from . import replies as r


def check(turn, q):
    image = ledger.picture(q)
    record = turn["generated"]["record"]
    match = turn["focus"]["match"]
    proof = verify_name.choose(
        image, record["text"], record["valid"], match["title"] if match else None
    )
    value = c.orjson.loads(c.orjson.dumps(asdict(proof)))
    if "visual" in turn:
        assert turn["visual"] == value
    return value


def seal(pin):
    start = c.start()
    out, model = r.verified(pin)
    abc = r.alphabet.load(model["alphabet"])
    data = {"verification": r.d.fresh(out["source"])}
    seen = set()
    counts = Counter()
    sequence = c.consume(r.DEST / r.FILES[0], out["files"][r.FILES[0]])
    with v.library() as book, ZipFile(r.DEST / r.FILES[1]) as z:
        for panel, rows in data.items():
            for i, item in enumerate(rows):
                entry = next(sequence)
                verify_row(z, seen, book, abc, panel, item, entry, counts)
                for turn, q in zip(entry["turns"], item["questions"], strict=True):
                    assert "visual" in turn
                    proof = check(turn, q)
                    counts["choose_" + proof["route"]] += 1
                if (i + 1) % 32 == 0:
                    print("checked", panel, i + 1, len(seen), flush=True)
        assert next(sequence, None) is None
        assert len(seen) == out["members"] == len(z.namelist())
    assert out["counts"] == {s: counts[s] for s in r.PANELS}
    assert counts["generated"] == counts["point"] == sum(out["counts"].values())
    record = dict(
        emit=pin,
        fit=out["fit"],
        source=out["source"],
        bindings=out["bindings"],
        files=out["files"],
        counts=counts,
        members=len(seen),
        cost=c.cost(start),
    )
    print("sealed", c.save(r.SEAL, record), counts, record["cost"])


if __name__ == "__main__":
    seal(*sys.argv[1:])
