"""Decode the complete joint output population before reading a reference."""

import sys
from collections import Counter
from research.visual_dialogue import common as c
from research.twin_print.seal import readable
from . import study as s, write, project


def rows(data, arm, info):
    run = info["output"]
    assert info["arm"] == arm and info["cert"] == s.ROTATION
    assert run["stamp"] == write.stamp(arm, info["bindings"])
    with project.source(data, arm) as source:
        for t, (r, out) in zip(source.turns, write.walk(source, arm, run), strict=True):
            steps = len(r["record"]["feedback"])
            assert r["images"] == [t["shown"]]
            assert 1 <= steps <= 128 and (steps == 128 or out.stop in c.STOP)
            i = r["row"]
            yield dict(
                {k: v for k, v in t.items() if k != "variants"},
                arm=arm,
                packet=r["packet"],
                marks=r["marks"],
                size=r["record"]["size"],
                steps=steps,
                stop=out.stop,
                clear=readable(out.text, out),
                answer=out.text,
                seconds=run["parts"][i // s.PART]["batch_s"][i % s.PART],
            )


def main(a, b):
    tick = s.begin("sealed")
    pins = dict(original=a, plane=b)
    versions = {k: s.read("write-" + k, q) for k, q in pins.items()}
    pin = versions["original"]["data"]
    assert pin == versions["plane"]["data"]
    source = s.read("data", pin)
    bound = versions["original"]["bindings"] | s.bind(
        s.R / "seal.py",
        s.path("write-plane"),
        s.path("write-original"),
        "research/twin_print/seal.py",
    )
    assert versions["original"]["bindings"] == versions["plane"]["bindings"]
    responses = [r for k, v in versions.items() for r in rows(source, k, v)]
    keys = {(r["article"], r["question"], r["layout"], r["mode"]): r for r in responses}
    assert len(keys) == len(responses) == 7 * source["cases"]
    counts = Counter(t["mode"] for t in responses)
    assert counts == dict.fromkeys(s.ALL, source["cases"])
    for (i, q, layout, m), r in keys.items():
        assert r["id"] == keys[i, q, layout, "flow_plane"]["id"]
        if m.startswith("raw"):
            assert (
                r["shown"] == r["source"] == keys[i, q, layout, "raw_plane"]["source"]
            )
        elif m in ("flow_original", "shortest"):
            assert r["shown"] == keys[i, q, layout, "flow_plane"]["shown"]
    h = c.rows(s.LEDGER, responses)
    s.publish(
        "sealed",
        tick,
        bound,
        writes=pins,
        ledger=h,
        panels=source["panels"],
        records=len(responses),
        counts=counts,
        data=pin,
        reserve=source["reserve"],
        labels_read=False,
        closed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
