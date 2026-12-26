"""Exercise the complete writer, with learned values restricted to presentation."""

from contextlib import ExitStack
import sys
from equisymbol.visual_dialogue import surface, visual_values as v
from research.reading_rotation import write as schedule, study as rotation
from research.visual_dialogue import common as c, prepare, learn
from research.reading_field import study as device
from research.ink_prediction import emit, study as original, learner
from . import study as s, trial


def root(arm, task, i):
    if arm not in s.ARMS or task not in emit.STUDIES or i < 0 or i % emit.PART:
        raise ValueError("Unregistered generation")
    return s.W / "output" / arm / task / f"{i:05d}"


def main(arm, pin):
    name = "write-" + arm
    start = s.begin(name, True)
    replay = s.read("replay-" + arm, pin)
    fit = s.read("fit-" + arm, replay["fit"])
    previous = original.read("preflight", replay["preflight"])
    if replay["arm"] != arm or not replay["passed"] or not previous["passed"]:
        raise ValueError("Training verification required")
    bound = replay["bindings"] | s.bind(
        s.path("replay-" + arm),
        s.R / "write.py",
        rotation.R / "write.py",
        original.R / "emit.py",
        c.R / "responses.py",
        c.M / "ink_writer.py",
        c.M / "surface.py",
    )
    tag = schedule.stamp(arm, bound)
    gpu = {}
    with ExitStack() as stack:
        caches = emit.stages(previous["sources"], stack)
        with device.restore(original.FOLDER, gpu) as (net, proc):
            prepare.address(proc)
            learner.classifier(net)
            surface.partner()
            memory = v.read(arm, fit["weights"], net.lm_head.weight.device)
            assert (
                replay["exact"]
                and replay["removed"]
                and replay["physical"]["unchanged_text"]
            )
            assert learn.digest(memory.state_dict()) == fit["terminal"]
            reports = {
                task: schedule.issue(
                    net, arm, task, caches[task], tag, destination=root, delta=memory
                )
                for task in emit.STUDIES
            }
            assert not trial.document(net) and not memory.busy
    assert sum(r["cases"] for r in reports.values()) == 13271
    s.publish(
        name,
        start,
        bound,
        arm=arm,
        replay=pin,
        fit=replay["fit"],
        weight=fit["weights"],
        reports=reports,
        stamp=tag,
        gpu=gpu,
        sources=previous["sources"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
