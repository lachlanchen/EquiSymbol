"""Restore each student on its own. No teacher, label or corpus identifier is passed to it."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import torch

from equisymbol import shared_turns as u
from research.reading_reflow import study as reflow
from research.turn_memory import emit as prior
from research.shared_turns import emit as old
from research.shared_turns.emit import (
    cases as cases,
    streams,
    cuts as cuts,
    EXTRA as EXTRA,
)
from . import learning, study as s
from .study import c

POLICIES = s.ARMS


class Transfer(u.Release):
    """A separate directory and name, with unchanged Shared action semantics."""

    def __post_init__(self):
        if self.arm not in POLICIES:
            raise ValueError("Unknown transfer reader")
        u.Release("shared", self.state, self.bank, self.joint, self.camera)


def modes(arm):
    if arm not in POLICIES:
        raise ValueError("Unknown student")
    return (*old.MODES, *old.EXTRA)


def dependencies():
    return [
        *learning.dependencies(),
        s.R / "emit.py",
        s.path("preflight"),
        s.previous.R / "emit.py",
        s.previous.path("roster"),
        *[s.path(a) for a in s.ARMS],
        *prior.old.inputs(),
        prior.s.R / "emit.py",
        prior.s.R / "study.py",
        prior.ARCHIVE,
        prior.census.d.PUBLIC,
        reflow.path("region"),
        reflow.R / "study.py",
    ]


def materials(pin, pins):
    pre = s.read("preflight", pin)
    course = s.previous.read("course", pre["course"])
    assert pre["verified"] and course["verified"]
    sources = s.previous.read("roster", course["roster"])
    assert sources["verified"]
    for k in sources["files"]:
        s.previous.file(sources, k)
    camera = reflow.read("region", prior.CAMERA)
    reflow.file(camera, "region.safetensors")
    items = prior.s.read("course", course["voices"])
    assert items["verified"]
    compat = prior.s.read("census", s.previous.CENSUS)
    files = {
        prior.s.file(compat, k): compat["files"][k]
        for k in (prior.census.SOURCE, prior.census.MEDIA)
    }
    refs = {}
    for j, (arm, h) in enumerate(zip(s.ARMS, pins, strict=True)):
        m = s.read(arm, h)
        assert (
            m["preflight"] == pin and m["previous"] == list(pins[:j]) and m["verified"]
        )
        assert (
            m["plan"] == pre["plan"]
            and m["parameters"] == pre["parameters"]
            and m["initial"] == pre["initial"]
        )
        key = arm + ".safetensors"
        files[s.file(m, key)] = m["files"][key]
        refs[arm] = dict(arm=arm, state=m["files"][key])
    bank = [entry["sha256"] for entry in items["bank"]]
    assert bank[u.UNKNOWN] == course["variant"]
    for doc in refs.values():
        doc.update(bank=bank, joint=s.previous.PIN, camera=camera["final"])
    files.update({Path(k): h for k, h in items["files"].items() if k.endswith(".eqg")})
    files[reflow.W / "region.safetensors"] = camera["final"]
    files[prior.s.path("course")] = course["voices"]
    files[learning.l.ROOT / "release.json"] = s.previous.PIN
    return course["roster"], refs, {str(k): v for k, v in files.items()}


def main(arm, pin, *pins):
    assert __debug__ and arm in POLICIES
    name = "read-" + arm
    t, b = s.begin(name, *dependencies(), gpu=True)
    roster_pin, refs, add = materials(pin, pins)
    c.verify(add)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    board = s.energy.energy()
    limits = cuts()
    start = perf_counter()
    model = u.Reader.restore(
        Transfer(**refs[arm]), root=s.W, device="cuda:0", graphs=True
    )
    prior.sync()
    restore = perf_counter() - start
    warm = prior.warmup(model)
    target = s.W / name
    assert not target.exists()
    profiles = {}
    files = {}
    print(arm, "load", restore, "first page", warm["capture"], flush=True)
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp) / name
        root.mkdir()
        with ZipFile(root / "packets.zip", "x", allowZip64=True) as archive:
            save = prior.Payloads(archive)
            for mode in modes(arm):
                items = streams(model, arm, roster_pin, mode, limits, save, profiles)
                files[name + "/" + mode + ".gz"] = c.rows(root / (mode + ".gz"), items)
        files[name + "/packets.zip"] = c.sha(root / "packets.zip")
        size = sum(x.stat().st_size for x in root.iterdir())
        assert sum(x.stat().st_size for x in s.W.rglob("*") if x.is_file()) < 7 << 30
        root.rename(target)
    prior.sync()
    s.finish(
        name,
        t,
        b | add,
        board=board,
        arm=arm,
        preflight=pin,
        parents=list(pins),
        roster=roster_pin,
        weights=refs[arm],
        cuts=limits,
        load=restore,
        graphs=len(model.system.attention.buffers),
        first=warm,
        files=files,
        profile=profiles,
        unique=len(save.seen),
        raw=save.size,
        bytes=size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
