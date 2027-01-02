"""Fresh state hashes and the complete batch from both readers, without timing claims."""

import sys
from . import measure as m


def main(pin):
    t, b, prior, trial, original = m.begin("panel")
    b.update(m.c.pins([m.R / "verify.py", m.A / "cold.json"]))
    cold = m.c.read(m.A / "cold.json", pin)
    m.c.verify(cold["bindings"])
    assert cold["reference"] == m.BASE and cold["verified"]
    replies = []
    states = {}
    pins = {}
    for i, k in enumerate(("stock", "first")):
        r, state = m.submit("panel", i, k, prior, trial, original)
        assert (
            "tensors" in state
            and "extension" in state["tensors"]
            and state["task"] == "translation"
        )
        name = k + "-state.json"
        pins[name] = m.c.save(m.A / name, state)
        states[k] = state
        replies.append(r)
    same = states["stock"] == states["first"]
    checks = dict(
        **cold["criteria"],
        state=same,
        complete=all(
            r["equal"] == r["rows"] == 24 and r["packets"] == 62 for r in replies
        ),
    )
    stock = states["stock"]["tensors"]
    m.save(
        "panel",
        t,
        b,
        cold=pin,
        reference=m.BASE,
        criteria=checks,
        eligible=all(checks.values()),
        runs=replies,
        names=len(stock),
        bytes=sum(v["size"] for v in stock.values()),
        files=pins,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
