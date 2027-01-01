"""Project the selected terminal state without a training update."""

from pathlib import Path
import shutil
import subprocess
import sys
import time

from safetensors.numpy import load_file
from equisymbol.coherent_reading import bundle as unified
from equisymbol.coherent_reading.restore import ordered
from equisymbol.open_reading import bundle as common
from research.ink_translation import book
from . import study as s
from .study import c, camera, trained, build


def main(plan, writer_pin, camera_pin):
    assert plan == s.PLAN
    t, b = s.begin(
        "export",
        s.R / "export.py",
        camera.E / "restore.py",
        trained.R / "book.py",
        trained.E / "addresses.py",
        "equisymbol/visual_grid.py",
        c.check(trained.path("browser"), writer_pin),
        c.check(camera.path("audit"), camera_pin),
        *[
            p.resolve().relative_to(Path.cwd())
            for p in (*unified.SOURCES, *common.SCRIPT)
        ],
    )
    app = trained.read("browser", writer_pin)
    audit = trained.read("audit", app["audit"])
    score = trained.read("score", app["score"])
    source = trained.read("outputs", audit["outputs"])
    arm = score["gates"]["order"]["preferred"]
    assert (
        audit["score"] == app["score"]
        and app["eligible"] is bool(arm)
        and app["arm"] == (arm or "write")
    )
    arm = app["arm"]
    fit = trained.read(arm, source[arm])
    tables = c.read(trained.file(trained.read("book", fit["book"]), book.FILE))
    checkpoint = trained.file(fit, arm + ".safetensors")
    state = load_file(checkpoint)
    ready = time.perf_counter()
    payload, spec, info = build.package(state, tables)
    assert info["learned"] == fit["params"]
    del state
    packing = time.perf_counter() - ready
    audit2 = camera.read("audit", camera_pin)
    score2 = camera.read("score", audit2["score"])
    original = camera.original("open-reading/site")
    first = original["spec"]
    doc = camera.read("export", score2["export"])
    decision = score2["decision"]
    assert decision == audit2["decision"]
    joint = decision["direct"]
    js = common.js()
    if joint:
        update, model, tilt, key, floor = ordered(camera.update(doc))
        js = unified.editor(update, model, tilt)
        assert c.digest(js) == key and model["base"] == first["sha"]
    compiler = time.perf_counter()
    binary = build.compile_wasm()
    elapsed = time.perf_counter() - compiler
    caller = build.worker_code(binary, spec)
    files = {
        k: s.save(k, d)
        for k, d in ((s.PACKAGE, payload), (s.SOURCE, js), (s.PROGRAM, binary))
    }
    assert files[s.PACKAGE] == spec["sha"]
    assert s.base(dict(base=first)).stat().st_size == first["size"]

    def tool(path):
        return dict(
            sha=c.sha(path),
            version=subprocess.check_output([str(path), "--version"])
            .decode()
            .splitlines()[0],
        )

    runtime = dict(
        node=tool(shutil.which("node")),
        compiler=tool(shutil.which("clang++")),
        linker=tool(build.link()),
    )
    print(arm, joint, spec["size"], info["learned"], flush=True)
    s.finish(
        "export",
        t,
        b,
        files=files,
        arm=arm,
        writer=spec,
        qualified=app["eligible"],
        spec=app["spec"],
        native=writer_pin,
        outputs=audit["outputs"],
        camera=camera_pin,
        base=first,
        joint=joint,
        update=score2["export"] if joint else None,
        cut=(doc["cut"] if decision["optional"] else None),
        tilt=doc["tilt"] if joint else False,
        course=fit["course"],
        book=fit["book"],
        trained=source[arm],
        weights=c.sha(checkpoint),
        javascript=c.digest(caller),
        sizes=dict(
            press=info,
            base=first["size"],
            reader_script=len(js),
            writer_script=len(caller),
            wasm=len(binary),
            weights=checkpoint.stat().st_size,
        ),
        packing_s=packing,
        compiler_s=elapsed,
        runtime=runtime,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
