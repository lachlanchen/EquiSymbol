"""Compile a compact extension without copying the shared language parameters."""

import sys
from time import perf_counter
import shutil
import subprocess
from pathlib import Path

from . import study as s
from .study import c, code
from equisymbol.coherent_reading.reader import Reader
from research.slanted_print import study as geom


def base():
    spec = s.original("open-reading/site")["spec"]
    return c.check(Path("docs") / spec["file"], spec["sha"]).read_bytes(), spec


def append(tag, name):
    config = s.original(tag + "/export")["model"]
    return c.check(c.HOME / tag / name, config["sha"]).read_bytes(), config


def main(protocol, tilt):
    assert protocol == s.PLAN
    t, b = s.begin(
        "export",
        s.R / "export.py",
        geom.R / "study.py",
        c.check(geom.path("audit"), tilt),
    )
    audit = geom.read("audit", tilt)
    use = audit["decision"]["optional"]
    assert audit["decision"] == geom.read("score", audit["score"])["decision"]
    floor = s.original("evidence-pass/calibration")["cut"]["support"]
    before = perf_counter()
    blob, meta, sizes = code.join(
        base(),
        append("script-twins", "script-forms.eqx"),
        append("evidence-pass", "support.eqx"),
    )
    program = code.editor(blob, meta, use)
    built = perf_counter() - before
    assert meta["sha"] == c.digest(blob)
    engine = c.digest(program)
    config = (blob, meta, use, engine, floor)
    node = shutil.which("node")
    check = []
    before = perf_counter()
    with Reader(config) as reader:
        restore = perf_counter() - before
        for page, question in [
            ("Dr Zhou arrived in Paris on Friday.", "Where did Dr Zhou arrive?"),
            ("明天學校休息，晚上我會去圖書館看書。", "我明天晚上去哪裡？"),
        ]:
            value = reader.read(page, question)
            assert (
                reader.read(value.eqr).eqr == value.eqr
                and value.record["support_cut"] == floor
            )
            assert reader.read(reader.read(page).eqr, question).eqr == value.eqr
            check.append(
                dict(
                    source=page,
                    question=question,
                    answer=value.text,
                    eqr=c.digest(value.eqr),
                    support=value.record["support"],
                    accepted=value.record["accepted"],
                )
            )
    s.finish(
        "export",
        t,
        b,
        angle=tilt,
        tilt=use,
        cut=floor,
        sizes=sizes,
        model=meta,
        engine=engine,
        engine_bytes=len(program),
        local=c.digest(code.local()),
        client_bytes=len(code.local()),
        node=dict(
            sha=c.sha(node),
            version=subprocess.check_output([node, "--version"]).decode().strip(),
        ),
        build_s=built,
        load_s=restore,
        smoke=check,
        files={s.EXPORT: c.install(s.W / s.EXPORT, lambda g: g.write(blob))},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
