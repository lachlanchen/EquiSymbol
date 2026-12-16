"""Verify the offline deployment and the existing Studio without opening a listener."""

from __future__ import annotations

from hashlib import sha256
import os
import sys
from time import perf_counter

from radial import stream_visual_desk as studio
from research.check_ilm_workspace_start import HOME
from research.emit_stream_inline import receipt
from research.glyph_law.inputs import bounds
from research.stream_legend import read, write, sha
from . import package, cache

EARLIER = "f42114442ce17ceba28fc8bbfefe93c4d64e454f2d812b6662096e6decc5be69"
REGISTRATION = "c7bfe6bc624cc1aeac44e487ec69b5f00c40e18249d17e1b2246e4f5a30a0df8"
OPTIONS = cache.PRIVATE / "launch-arguments.json"
MODEL = cache.PRIVATE / "studio"
OUT = cache.PUBLIC / "launch.json"
URLS = ("/visual", "/visual.js", "/visual.css")
CANARY = dict(
    op="visual",
    task="read",
    question=dict(parts=[dict(text="Where did Mia find the notebook?")]),
    source=dict(
        parts=[
            dict(
                text="Mia found the notebook in the station cafe. She took it to the lost property office."
            )
        ]
    ),
)


def link(release):
    if not __debug__ or sha(package.OUT) != release or sha(cache.PUBLIC / "studio.md") != REGISTRATION:
        raise ValueError("Check the released wheel and Studio registration")
    info = read(package.OUT)
    spec = info["model"]
    raw = package.wheel.encode(spec)
    pin = info["build"]["model"]
    assert sha256(raw).hexdigest() == pin
    reader, writer = package.emit.model_files()
    names = {
        "reader": reader,
        "writer": writer,
        "joint": package.emit.fit.paths("joint")[1],
        "optical": cache.PATH,
    }
    MODEL.mkdir(exist_ok=True)
    for key, path in names.items():
        assert path.is_file() and sha(path) == spec["weights"][key]
        name = key + (".bin" if key == "optical" else ".safetensors")
        dest = MODEL / name
        if not dest.is_symlink():
            dest.symlink_to(os.path.relpath(path, MODEL))
        assert dest.resolve(strict=True) == path.resolve(strict=True)
    manifest = MODEL / "model.json"
    if not manifest.exists():
        manifest.write_bytes(raw)
    assert sha(manifest) == pin
    return pin


def check(release):
    start = perf_counter()
    cg = bounds(8, False)
    pin = link(release)
    previous = HOME / "expected.json"
    assert sha(previous) == EARLIER
    original = read(previous)
    assert sha(OPTIONS) == original["argv"]
    old = original["loaded"][0]["pages"]
    os.environ.update(EQUISYMBOL_VISUAL_DIRECTORY=str(MODEL.resolve()), EQUISYMBOL_VISUAL_CHECKSUM=pin)
    studio.install()
    base = studio.ui.current.base
    seen = []

    class LocalTest:
        def __init__(self, app, port):
            assert isinstance(app, studio.Studio) and port == 8180
            self.server_address = ("127.0.0.1", port)
            assert app.status()["fingerprint"] == original["existing"]
            assert {p: sha(base.UI[p][1]) for p in old} == old
            current = {p: sha(base.UI[p][1]) for p in URLS}
            answers = []
            app.handle(
                dict(op="workbench", method="prepare", question=dict(parts=[dict(text="水")])),
                answers.append,
            )
            assert len(answers) == 1 and answers[0]["question"]["letters"] == ["水"]
            app.bench.pipe.pages.close()
            app.handle(CANARY, answers.append)
            assert len(answers) == 2
            value = answers[1]
            assert value["model"]["reader_weights"] == read(package.OUT)["model"]["weights"]["reader"]
            independent = app.visual.model.read(
                CANARY["question"]["parts"][0]["text"], CANARY["source"]["parts"][0]["text"]
            )
            assert value["answer"]["fingerprint"] == independent.visual.fingerprint
            value.pop("seconds")
            seen.append(
                dict(
                    original=old, visual=current, model=value["model"], direct=package.probe.stamp(value)
                )
            )

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def serve_forever(self):
            return None

    base.Loopback = LocalTest
    sys.argv[1:] = read(OPTIONS)
    base.main()
    assert len(seen) == 1
    cost = receipt(cg, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 600
    result = dict(
        previous=EARLIER,
        registration=REGISTRATION,
        deployment=release,
        canary=CANARY,
        retained=original["existing"],
        arguments=sha(OPTIONS),
        manifest=pin,
        sources={
            f: sha(f)
            for f in (
                "radial/stream_visual_desk.py",
                "radial/stream_library_desk.py",
                "research/visual_language/studio.py",
            )
        },
        cost=cost,
        **seen[0],
    )
    if OUT.exists():
        raise FileExistsError(OUT)
    write(OUT, result)
    print("studio", pin, sha(OUT), flush=True)


if __name__ == "__main__":
    check(*sys.argv[1:])
