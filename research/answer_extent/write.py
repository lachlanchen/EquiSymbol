"""Read every reserved page and erasure from a fresh history under each condition."""

import sys
from research.twin_print import engine
from equisymbol.visual_dialogue import surface
from . import study as s, learning as l, reenter, project, first

WHO = {"plain": ("complete", "visible"), "updated": ("alone", "own", "exchanged")}
PIC = dict(
    complete="bare", visible="own", alone="bare", own="own", exchanged="exchanged"
)


def turns(visits, name):
    result = []
    for t in visits[s.FITTING :]:
        for mode in WHO[name]:
            bare = {
                k: v
                for k, v in t.items()
                if k not in ("row", "bare", "own", "exchanged")
            }
            result.append(
                dict(
                    bare,
                    index=t["row"],
                    row=len(result),
                    mode=mode,
                    variants={"intact": t[PIC[mode]]},
                )
            )
    assert len(result) == s.PANEL * len(WHO[name])
    return result


def supply(data, meta, name):
    store = reenter.Second(data, meta)
    store.turns = turns(reenter.visits(meta), name)
    store.seq = project.pilot.schedule(store.turns)
    return store


def main(pin):
    tick = s.begin("write", True)
    fit = s.read("fit", pin)
    data, meta = l.existing(fit["reentry"])
    bound = fit["bindings"] | s.bind(s.WEIGHTS, s.path("fit"), s.R / "write.py")
    gpu = {}
    output = {}
    with engine.loaded(gpu, fit["cert"]) as net:
        surface.partner()
        for name in WHO:
            u = None if name == "plain" else l.reader(net, fit)
            output[name] = first.run(
                net, supply(data, meta, name), name, first.stamp(name, bound), u
            )
    n = sum(p["cases"] for out in output.values() for p in out["parts"])
    assert n == s.PANEL * len(s.MODES)
    s.publish("write", tick, bound, fit=pin, gpu=gpu, counts=n, outputs=output)


if __name__ == "__main__":
    main(*sys.argv[1:])
