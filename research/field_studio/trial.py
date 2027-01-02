"""Verify exact application actions with the installed command's own session."""

from pathlib import Path
from time import perf_counter
import fcntl
import os
import sys

from research.vision_paths import gpu_lock
from research.visual_dialogue import common as c

PLAN = "4c5cc55d9c86803f7a43ae40d9ac0f4ea26e57c91e646013d3d9d5ac7b33a478"
E = c.BASE / "field-studio"
W = c.HOME / "field-studio"
A = Path("equisymbol/field_studio")
R = Path("research/field_studio")
PROFILE = "release.json"


def current(pin):
    from equisymbol.field_studio.release import ACTIVE

    receipt = c.read(E / PROFILE, pin)
    assert ACTIVE.any and receipt["enabled"] == ACTIVE.flags()
    c.verify(receipt["bindings"])
    return receipt


def inputs(pin):
    return c.pins(
        [
            c.check(E / "protocol.md", PLAN),
            c.check(E / PROFILE, pin),
            *sorted(R.glob("*.py")),
            *sorted(A.glob("*.py")),
            A / "extra.js",
            *sorted(Path("tools/ready_studio").glob("*.py")),
            *sorted(Path("tools/ready_studio").glob("*.js")),
            *sorted(Path("tools/ready_studio").glob("*.css")),
            *sorted(Path("equisymbol/studio_ink/ui").glob("*")),
            *sorted(Path("equisymbol/studio_ink").glob("*.py")),
            *sorted(Path("equisymbol/glyph_studio").glob("*.py")),
            *sorted(Path("equisymbol/glyph_studio").glob("*.js")),
            "research/ready_studio/workspace.py",
            "research/studio_ink/browser.py",
            "research/single_writer/examples.py",
            "research/studio_ink/cases.py",
            "research/mixed_quotes/examples.py",
            "research/glyph_studio/examples.py",
            "tools/ilm-field-studio",
            "tests/test_field_studio.py",
            "tests/test_field_studio_replay.py",
        ]
    )


def begin(key, pin):
    os.umask(0o077)
    clock = c.start()
    assert int(c.cost(clock)["memory.max"]) <= 14 << 30
    assert not (E / (key + ".json")).exists()
    W.mkdir(exist_ok=True, mode=0o700)
    assert not W.stat().st_mode & 0o077
    from equisymbol.glyph_studio import profile

    profile.enable()
    rel = current(pin)
    return rel, clock, inputs(pin)


def close(clock, key, bindings, assets, **fields):
    verified = {}
    dest = E / key
    dest.mkdir(exist_ok=True)
    assert sum(map(len, assets.values())) <= 350 << 20
    for name, raw in assets.items():
        assert name.endswith((".png", ".eqr")) and Path(name).name == name
        verified[name] = c.install(dest / name, lambda f: f.write(raw))
        assert c.digest(raw) == verified[name]
    cost = c.cost(clock)
    assert cost["wall_s"] < 5400 and cost["memory.swap.peak"] == "0"
    c.verify(bindings)
    file = E / (key + ".json")
    pin = c.save(
        file,
        dict(
            stage=key,
            bindings=bindings,
            assets=verified,
            cost=cost,
            verified=True,
            **fields,
        ),
    )
    print(file, pin, flush=True)


def cpu(pin):
    _, t, b = begin("cpu", pin)
    from research.ready_studio.workspace import simple
    from equisymbol.field_studio.__main__ import opened
    from equisymbol.field_studio.interface import serve
    from .browser import browser, menu
    import torch

    updates = {}
    assets = {}
    assert not torch.cuda.is_initialized()
    with gpu_lock().open("a+b") as hold:
        try:
            fcntl.flock(hold, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        with opened() as desk, serve(desk) as app:
            listener = c.cost(t)["wall_s"]
            with browser(app.url + "/", updates) as visit:
                for i, width in enumerate((1352, 390)):
                    tag = ("desktop", "phone")[i]
                    pg = visit(width)
                    try:
                        menu(pg, desk.enabled)
                        image, trial = simple(pg, i, busy=True)
                        assert not desk.ready.large
                        assets[tag + ".png"] = image
                        updates[tag] = trial
                    finally:
                        pg.close()
    assert not torch.cuda.is_initialized()
    close(t, "cpu", b, assets, listener_s=listener, check=updates, release=pin)


def trial(pin):
    ref = c.read(E / "cpu.json", pin)
    assert ref["verified"]
    rel, t, b = begin("trial", ref["release"])
    c.verify(ref["bindings"])
    b.update(c.pins([E / "cpu.json"]))
    import torch
    from equisymbol.field_studio.__main__ import opened
    from . import evidence, replay, browser
    from research.phrase_ink.learn import signature

    torch.set_num_threads(1)
    assets = {}
    totals = {}
    records = []
    history = {}
    with opened() as desk:
        attempts = dict(evidence.inputs(desk.enabled, assets))

        def controls():
            return evidence.prior(desk)

        started = perf_counter()
        before = controls()
        warm = perf_counter() - started
        app = desk.ready.app.app.base
        body = app.standard.net
        assert app.tasks.net is body
        print("two cold controls", warm, flush=True)
        for action in ("recall", "paths", "paragraph"):
            if not desk.enabled.accepts(action):
                continue
            assert controls() == before
            started = perf_counter()
            binding = rel["application"][action]
            if action == "paragraph":
                totals[action] = replay.paragraphs(desk, binding)
            else:
                summary, rows = replay.protected(desk, action, binding)
                totals[action] = summary
                records.extend(rows)
            history[action] = dict(
                elapsed=perf_counter() - started,
                state=signature(body),
                active=app.tasks.current,
            )
            assert desk.ready.app.app.base.standard.net is body and controls() == before
            print(action, totals[action], flush=True)
        facts = evidence.outputs(desk, attempts, app, assets)
        assert controls() == before
        web = browser.check_ui(desk, assets, facts, desk.enabled)
        assert (
            controls() == before and app.standard.net is body and app.tasks.net is body
        )
        assert desk.ready.app.app.base.standard.net is body
        history["end"] = app.tasks.current
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated(0)
        assert peak <= 18 << 30
    keep = W / "repeat.gz"
    logs = c.rows(keep, records)
    assert len(list(c.consume(keep, logs))) == len(records)
    assert keep.stat().st_size < 128 << 20
    close(
        t,
        "trial",
        b,
        assets,
        control=pin,
        release=ref["release"],
        enabled=rel["enabled"],
        protected=totals,
        files={keep.name: logs},
        first_s=warm,
        allocated=peak,
        checks=before,
        active=history,
        samples=facts,
        web=web,
    )


if __name__ == "__main__":
    {"cpu": cpu, "trial": trial}[sys.argv[1]](sys.argv[2])
