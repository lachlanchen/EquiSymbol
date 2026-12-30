"""Review every format through a new isolated desktop process."""

from pathlib import Path
import sys
import os

import ilm_client
from research.passage_application import examples as sample
from .install import c, A, R, W, APP, ITEMS, PROTOCOL


def main(pid, pin):
    t = c.start()
    os.umask(0o077)
    server = Path("/proc") / str(int(pid))
    work = (W / "current").resolve()

    def owned():
        args = (server / "cmdline").read_bytes().split(b"\x00")
        assert args[1:4] == [b"-IB", bytes(work / "station.py"), b"serve"], args[:4]
        assert (server / "cwd").resolve().parent == W.resolve()
        cg = Path("/sys/fs/cgroup") / (server / "cgroup").read_text().strip().split(
            "::"
        )[-1].lstrip("/")
        mem = {
            k: (cg / k).read_text().strip()
            for k in (
                "memory.max",
                "memory.swap.max",
                "memory.peak",
                "memory.swap.peak",
            )
        }
        assert (
            mem["memory.swap.max"] == mem["memory.swap.peak"] == "0"
            and int(mem["memory.max"]) <= 10 << 30
        )
        return mem

    owned()
    package = c.read(A / "installation.json", pin)
    expected = c.read(APP / "cpu.json", package["source"])
    assert expected["device"] == "cpu"
    c.verify(package["bindings"])
    c.verify(expected["inputs"])
    items = c.read(APP / "questions.json", ITEMS)
    index = c.read(work / "inventory.json", package["inventory"])
    for key, record in index["files"].items():
        assert c.sha(work / key) == record["sha256"]
    b = c.pins(
        [
            c.check(A / "protocol.md", PROTOCOL),
            A / "installation.json",
            APP / "cpu.json",
            R / "replay.py",
            "research/passage_application/examples.py",
            "ilm_client.py",
        ]
    )
    api = ilm_client.Reader()
    info = api.capabilities()["about"]
    assert (
        info["only"] == "study"
        and info["device"] == "cpu"
        and info["release"] == expected["reader"]
    )
    found = []
    for row in items:
        typed = []
        for method in sample.METHODS:
            found.extend(sample.route(row, method, typed, api, False, {}))
    assert len(found) == 48 and found == expected["entries"]
    screens = {}
    for label, case in sample.nominated(found).items():
        assert case["key"] == expected["selected"][label]["key"]
        actual = sample.screenshot(case, found, False, label)
        screens[label] = dict(
            sha=actual, same_screen=actual == expected["selected"][label]["screenshot"]
        )
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0" and cost["wall_s"] < 3600
    key = c.save(
        A / "replay.json",
        dict(
            stage="replay",
            bindings=b,
            installation=pin,
            identical=len(found),
            complete=sum("reading" in r for r in found),
            server=owned(),
            settings=info,
            cost=cost,
            views=screens,
            verified=True,
        ),
    )
    print("replay", key, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
