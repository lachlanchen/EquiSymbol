"""Package the two memories and the writing forecast only after full generation, scoring and independent audit."""

from __future__ import annotations

import sys
from pathlib import Path

from equisymbol.visual_dialogue import visual_values as v
from research.visual_dialogue import common as c, learn
from research.writing_span import study as ws, grade as assess
from research.reading_rotation import study as rt
from equisymbol.visual_dialogue import writing_span as span
from equisymbol import gain_release, reading_recipes
from . import study as s, grade

CARD = v.ROOT / "release.json"
LIST = Path("ilm-memory-files.txt")
PREVIOUS = Path("ilm-reader-files.txt")


def installation():
    old = PREVIOUS.read_text().splitlines()
    extra = [
        "/equisymbol/visible_prefix.py",
        "/equisymbol/space_glyphs.py",
        "/equisymbol/visual_dialogue/ink_spacing.py",
        "/equisymbol/ilm_memory.py",
        "/equisymbol/compiled_ink.py",
        "/equisymbol/glyph_tray.py",
        "/equisymbol/ilm_ui/tray.js",
        "/equisymbol/ilm_ui/tray.css",
        "/equisymbol/ilm_ui/tray.html",
        "/equisymbol/visual_dialogue/continuous.py",
        "/equisymbol/visual_dialogue/flow.py",
        "/equisymbol/visual_dialogue/shared_writing.py",
        "/" + str(s.M),
        "/" + str(ws.M),
        "/" + str(ws.trained("line")),
        "/" + str(LIST),
        "/" + str(CARD),
        *("/" + str(s.trained(k)) for k in v.ARMS),
    ]
    names = sorted(set(old + extra))
    if not all(
        x.startswith("/")
        and ".." not in x
        and (x == "/" + str(LIST) or Path(x[1:]).is_file())
        for x in names
    ):
        raise ValueError("Incomplete source release")
    return ("\n".join(names) + "\n").encode()


def build(result_pin, audit_pin):
    r = s.read("result", result_pin)
    a = s.read("recount", audit_pin)
    joint = s.read("sealed", r["sealed"])
    if not (
        a["result"] == result_pin
        and a["passed"]
        and a["distinct"] == 53084
        and joint["fit"] == r["fit"]
        and joint["added"] == 26542
        and grade.decisions(r) == r["decision"]
    ):
        raise ValueError("Audit does not authorize packaging")
    models = {}
    for k in v.ARMS:
        written = s.read("write-" + k, joint["emissions"][k])
        replay = s.read("replay-" + k, written["replay"])
        fit = s.read("fit-" + k, r["fit"][k])
        if not (
            r["fit"][k] == written["fit"] == replay["fit"]
            and replay["passed"]
            and fit["trainable"] == v.COUNT
            and fit["weights"] == written["weight"]
            and fit["arm"] == written["arm"] == replay["arm"] == k
            and fit["frozen"] == 8767123696
        ):
            raise ValueError("Incompatible fitted memory")
        unit = v.read(k, fit["weights"])
        if learn.digest(unit.state_dict()) != fit["terminal"]:
            raise ValueError("Broken memory file")
        models[k] = dict(
            weights=fit["weights"],
            bytes=fit["bytes"],
            fit=r["fit"][k],
            replay=written["replay"],
            emission=joint["emissions"][k],
            conditions=r["decision"]["readers"][k],
        )
    return dict(
        version="visual-values/1",
        backbone="Qwen/Qwen3-VL-8B-Instruct",
        revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        base_parameters=8767123696,
        parameters=v.COUNT,
        models=models,
        protocol=s.PROTOCOL,
        proof=s.PROOF,
        runtime=c.sha(s.M),
        result=result_pin,
        recount=audit_pin,
    )


def controller(result_pin, audit_pin):
    result = ws.read("result", result_pin)
    audit = ws.read("recount", audit_pin)
    joint = ws.read("sealed", result["sealed"])
    written = ws.read("write", joint["write"])
    replay = ws.read("replay", written["replay"])
    fit = ws.read("fit", result["fit"])
    earlier = rt.read("fit-plane", fit["plane"])
    if not (
        audit["result"] == result_pin
        and audit["passed"]
        and result["fit"] == joint["fit"] == written["fit"] == replay["fit"]
        and audit["actual"] == joint["cases"] == 13271
        and fit["plane_sha256"]
        == earlier["weights"]
        == reading_recipes.ROTATIONS["plane"]
        and fit["parameters"] == span.PARAMETERS
        and fit["frozen"] == 8767123696
        and fit["adaptive"] == fit["parameters"] + earlier["trainable"] == 86017
        and earlier["base"] == gain_release.ORIGIN
        and replay["passed"]
        and assess.decision(
            result, result["controls"], result["decision"]["exact_reuse"]
        )
        == result["decision"]
    ):
        raise ValueError("Broken controller chain")
    pin = fit["files"]["line"]
    span.read("line", pin)
    return dict(
        runtime=c.sha(ws.M),
        weights=pin,
        bytes=fit["bytes"]["line"],
        plane=earlier["weights"],
        origin=earlier["base"],
        coefficients=fit["parameters"],
        adaptive=fit["adaptive"],
        fit=result["fit"],
        result=result_pin,
        recount=audit_pin,
        decision=result["decision"],
        replay=written["replay"],
        sealed=result["sealed"],
    )


def main(result_pin, audit_pin, line_result, line_audit):
    t = s.begin("package")
    card = build(result_pin, audit_pin)
    card["forecast"] = controller(line_result, line_audit)
    card_pin = c.save(CARD, card)
    contents = installation()
    listing = c.install(LIST, lambda out: out.write(contents))
    s.publish(
        "package",
        t,
        s.bind(
            s.R / "release.py",
            Path("equisymbol/space_glyphs.py"),
            Path("equisymbol/visual_dialogue/ink_spacing.py"),
            PREVIOUS,
            LIST,
            CARD,
            s.path("result"),
            s.path("recount"),
            ws.path("result"),
            ws.path("recount"),
            ws.M,
            ws.trained("line"),
            rt.trained("plane"),
            *(s.trained(k) for k in v.ARMS),
        ),
        result=result_pin,
        recount=audit_pin,
        card=card_pin,
        listing=listing,
        files=len(contents.splitlines()),
    )
    print("release", card_pin, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
