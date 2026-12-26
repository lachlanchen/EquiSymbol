"""Measure both regressors on the actual prompt and test causal and mixed decisions."""

import sys
from equisymbol.visual_dialogue import (
    reading_gain as g,
    reading_rotation as r,
    returned_span as p,
    surface,
)
from research.reading_rotation import study as rot
from research.reading_field import study as d
from research.visual_dialogue import common as c, learn, prepare
from research.ink_prediction import learner as l, study as old
from research.writing_span import study as ws, replay as previous
from . import study as s


def runtime(net, record, keep=False):
    earlier = rot.read("fit-plane", record["plane"])
    assert record["plane_sha256"] == earlier["weights"]
    assert g.identity(g.snapshot(net.model)) == earlier["base"]
    device = net.lm_head.weight.device
    plane = r.read("plane", digest=earlier["weights"])
    assert learn.digest(plane.state_dict()) == earlier["terminal"]
    a, b = [p.read(k, record["files"][k], device) for k in p.FORECASTS]
    return previous.Measurements(plane.to(device), a, control=b, keep_features=keep)


def main(pin):
    t = s.begin("replay", True)
    fit = s.read("fit", pin)
    bound = fit["bindings"] | s.bind(
        s.path("fit"),
        s.R / "replay.py",
        ws.R / "replay.py",
        *(s.trained(k) for k in p.FORECASTS),
        c.M / "network.py",
        c.M / "ink_writer.py",
        c.R / "learn.py",
        "research/reading_field/study.py",
    )
    gpu = {}
    with prepare.Planes("fit", old.FIT) as cache, d.restore(old.FOLDER, gpu) as (
        net,
        proc,
    ):
        prepare.address(proc)
        l.classifier(net)
        surface.partner()
        engine = runtime(net, fit, True)
        # Reuse the physical Line audit, including all previous stored hidden hashes.
        line = ws.read("fit", fit["previous_fit"])
        assert line["prefix"] == fit["prefix"]
        log = list(c.consume(s.W / "fit.jsonl.gz", fit["ledger"]))
        earlier = list(c.consume(ws.W / "fit.jsonl.gz", line["ledger"]))
        assert len(log) == 32768 and all(
            i == a["index"] == b["index"] and a["activation"] == b["activation"]
            for i, (a, b) in enumerate(zip(log, earlier, strict=True))
        )
        report = previous.audit(net, engine, cache, line)
        report["fields"] = {"line": "ordered", "token": "inventory"}
    s.publish("replay", t, bound, fit=pin, passed=True, gpu=gpu, checks=report)


if __name__ == "__main__":
    main(*sys.argv[1:])
