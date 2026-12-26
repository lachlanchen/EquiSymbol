"""Decode the complete joint output population before reading a reference."""

import sys
from collections import Counter
from research.visual_dialogue import common as c
from research.twin_print.seal import readable
from . import study as s, write, project


def rows(data, arm, info):
    run = info["output"]
    assert info["arm"] == arm and info["cert"] == s.prior.ROTATION
    assert run["stamp"] == write.stamp(arm, info["bindings"])
    with project.Lessons(data, False) as source:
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
                seconds=run["parts"][i // s.CHUNK]["batch_s"][i % s.CHUNK],
            )


def main(*digests):
    tick = s.begin("sealed")
    pins = dict(zip(s.ARMS, digests, strict=True))
    versions = {k: s.read("write-" + k, p) for k, p in pins.items()}
    first = versions["plane"]
    trained = s.read("fit", first["fit"])
    source = s.read("data", first["data"])
    assert trained["data"] == first["data"]
    for k, info in versions.items():
        for field in ("data", "fit", "cert", "cases", "bindings"):
            assert info[field] == first[field]
        assert info["cases"] == source["requests"]
        assert info["weight"] == (
            None if k == "plane" else trained["updates"][k]["sha"]
        )
        assert info["gpu"]["plane"] == trained["gpu"]["plane"]
    bound = first["bindings"] | s.bind(
        s.R / "seal.py",
        *(s.path("write-" + k) for k in pins),
        "research/twin_print/seal.py",
    )
    responses = [r for k, v in versions.items() for r in rows(source, k, v)]
    keys = {
        (r["index"], r["question"], r["layout"], r["mode"], r["arm"]): r
        for r in responses
    }
    assert len(keys) == len(responses) == len(pins) * source["requests"]
    counts = Counter(r["mode"] for r in responses)
    assert counts == dict(
        normal=12 * source["passages"], no_question=768, no_passage=768
    )
    for (i, q, face, mode, k), r in keys.items():
        assert i + 192 == r["article"]
        assert (mode == "normal" or i < 64) and 0 <= i < source["passages"]
        baseline = keys[i, q, face, mode, "plane"]
        assert all(
            r[j] == baseline[j] for j in ("article", "edition", "id", "source", "shown")
        )
    h = c.rows(s.LEDGER, responses)
    s.publish(
        "sealed",
        tick,
        bound,
        writes=pins,
        ledger=h,
        passages=source["passages"],
        records=len(responses),
        counts=counts,
        data=first["data"],
        fit=first["fit"],
        labels_read=False,
        closed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
