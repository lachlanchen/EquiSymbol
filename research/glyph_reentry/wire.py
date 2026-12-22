"""Check like-for-like answer records and explain the old in-memory flags."""

from pathlib import Path
import json
from . import study as s
from .study import c

PRODUCT = "95fcfce0de7ff73998e252dd7ccbbd398a8aa2c3ff2156fd2c57f8c994785819"


def canonical(x):
    return json.dumps(
        x, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def main():
    current, b = s.read("product", PRODUCT)
    previous = s.prior.read("product", current["previous"])
    c.verify(current["files"])
    c.verify(previous["files"])
    names = sorted(current["items"])
    assert names == sorted(previous["items"]) and len(names) == 29
    rows = {}
    for k in names:
        x = current["items"][k]
        y = previous["items"][k]
        record = x["answer"]
        # Recover the tuple-valued components of surface.Answer.record().
        memory = dict(
            record,
            feedback=tuple(record["feedback"]),
            boundaries=[tuple(v) for v in record["boundaries"]],
        )
        assert x["parity"]["answer"] == (memory == y["reply"])
        assert all(x["parity"][t] for t in ("question", "page", "initial"))
        assert canonical(memory) == canonical(record) == canonical(y["reply"])
        rows[k] = dict(
            record=c.digest(canonical(record)),
            old_flag=x["parity"]["answer"],
            equal=True,
            same_returned_box=x["box"] == y["box"],
        )
    receipt = dict(
        product=PRODUCT,
        prior=current["previous"],
        answers=len(rows),
        equal=sum(d["equal"] for d in rows.values()),
        in_memory_flags=current["model"]["matched"]["answer"],
        fields=["feedback", "boundaries"],
        items=rows,
        bindings=c.pins(
            [
                Path(__file__).relative_to(Path.cwd()),
                s.M / "surface.py",
                s.R / "product.py",
                s.path("product"),
                s.prior.path("product"),
            ]
        ),
    )
    out = s.A / "wire.json"
    if out.exists():
        assert c.read(out) == receipt
    else:
        c.save(out, receipt)
    print(len(rows), c.sha(out))


if __name__ == "__main__":
    main()
