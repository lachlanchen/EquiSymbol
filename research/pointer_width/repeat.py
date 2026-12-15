"""Compare discrete drawing and citation decisions before comparing logged probabilities."""

from base64 import b64decode
from collections import Counter
from time import perf_counter
import numpy as np
import sys

from research.pointer_width import draw
from research import replay_ilm_pointer as prior
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write
from radial.stream_written_log import visual, DRAW


def main(pin):
    start = perf_counter()
    group = cpu()
    doc = draw.authenticated(pin)
    old = draw.smaller.authenticated(draw.EARLIER)
    target = draw.BASE / "repeat.json"
    assert not target.exists()
    earlier = (x for x in draw.smaller.ledger(old) if x["split"] == "previous")
    current = (x for x in draw.ledger(doc) if x["split"] == "previous")
    rows = {"original": "original", "full": "full", "narrow": "distilled"}
    stats = {k: Counter() for k in rows}
    where = []
    for i, (x, y) in enumerate(zip(earlier, current, strict=True)):
        assert x["uid"] == y["uid"] == i and all(
            x[k] == y[k] for k in ("question", "page", "layout", "length")
        )
        for key, source in rows.items():
            a, b = x["replies"][source], y["replies"][key]
            assert a["page"] == b["page"]
            d = prior.diff(a, b)
            stats[key].update(
                cases=1,
                actions=int(d["actions"]),
                pixels=int(d["pixels"]),
                stop=int(d["stop"]),
                different_record=int(a != b),
                drawing=int(a["png"] != b["png"]),
            )
            if any(d[k] for k in ("actions", "pixels", "stop")):
                change = dict(uid=i, arm=key, **d)
                if not d["actions"] and d["pixels"]:
                    v, w = (
                        visual.read_sheet(b64decode(r["png"], validate=True)).numpy().astype("int16")
                        for r in (a, b)
                    )
                    idx = [j for j, e in enumerate(a["trace"]) if e["verb"] == DRAW]
                    assert v.shape == w.shape and len(idx) == len(v)
                    delta = np.abs(v - w).reshape(len(v), -1)
                    change.update(
                        steps=[j for j, m in zip(idx, delta, strict=True) if m.any()],
                        peak=int(delta.max()),
                        sites=int((delta != 0).sum()),
                        total=int(delta.sum()),
                    )
                where.append(change)
    for k, v in stats.items():
        assert v["cases"] == 1024 and all(
            v[c] == doc["replays"][k + "_" + c] for c in ("pixels", "stop")
        )
    cost = receipt(group, start)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        target,
        dict(
            previous=draw.EARLIER,
            freeze=pin,
            script=sha(__file__),
            helper=sha(prior.__file__),
            stats=stats,
            where=where,
            cost=cost,
        ),
    )
    print(sha(target), where, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
