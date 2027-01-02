"""Read fixed external results. Bind the new local options to their evidence."""

from pathlib import Path
import sys

from equisymbol.field_studio.release import ACTIVE, Modes
from research.visual_dialogue import common as c
from .trial import E, PROFILE, PLAN


def verify(kb, qs, mu):
    bindings = [c.check(E / "protocol.md", PLAN), Path(__file__)]

    def take(key, name, pin):
        file = c.check(c.BASE / key / (name + ".json"), pin)
        bindings.append(file)
        d = c.read(file, pin)
        assert d["verified"] and d["stage"] == name
        return d

    links = {}
    direct = "direct-questions"
    x = take(direct, "check", kb)
    d = take(direct, "grade", x["grade"])
    assert (
        x["eligible"] == d["eligible"] == all(d["criteria"].values())
        and x["answers"] == 4608
    )
    if x["eligible"]:
        r = take(direct, "emit", d["emit"])
        data = take(direct, "ask", r["training"])
        assert data["weights"] == data["files"]["ask.safetensors"]
        assert data["terminal"] == r["modes"]["trained"]["ask"]["state"]
        c.check(c.HOME / direct / "ask.safetensors", data["weights"])
        links["recall"] = d["emit"]
    calc = "calculation-paths"
    y = take(calc, "check", qs)
    g = take(calc, "grade", y["grade"])
    assert (
        y["eligible"] == g["eligible"] == all(g["decisions"].values())
        and y["requests"] == 1969
    )
    if y["eligible"]:
        e = take(calc, "emit", g["emit"])
        assert y["paths"] == 9 * e["eligible"]
        links["paths"] = g["emit"]
    name = "mixed-quotes"
    u = take(name, "application", mu)
    z = take(name, "check", u["check"])
    assert u["eligible"] == (
        z["decision"]["recommend"] and u["repeated"] == 8 and u["replay"]["all_same"]
    )
    if u["eligible"]:
        links["paragraph"] = mu
    settings = Modes(
        data["weights"] if x["eligible"] else None,
        data["terminal"] if x["eligible"] else None,
        y["eligible"],
        u["eligible"],
    )
    if ACTIVE != settings:
        raise RuntimeError("Deployment does not match the evidence")
    assert all(settings.accepts(name) for name in links)
    d = dict(
        verified=True,
        stage="release",
        application=links,
        enabled=settings.flags(),
        bindings=c.pins(bindings),
        decision=dict(recall=kb, paths=qs, paragraph=mu),
    )
    print(E / PROFILE, c.save(E / PROFILE, d), flush=True)


if __name__ == "__main__":
    verify(*sys.argv[1:])
