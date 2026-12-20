"""Run isolated optical readback with authenticated public assets."""

import json
import subprocess
import sys

from research.visual_dialogue import common as c
from . import assemble as a


def run(pin):
    clock = c.start()
    plan = c.read(a.RECORD, pin)
    c.verify(plan["bindings"])
    a.verify(plan["files"])
    worker = a.C / "camera.py"
    process = subprocess.run(
        [sys.executable, "-B", "-u", "-"],
        input=worker.read_bytes(),
        stdout=subprocess.PIPE,
        cwd=a.BOX,
        check=True,
        env=a.environment(),
        timeout=1200,
    )
    data = json.loads(process.stdout.splitlines()[-1])
    assert all(g["pixel_exact"] == 16 for g in data["groups"].values())
    a.verify(plan["files"])
    refs = c.pins([a.RECORD, a.C / "optics.py", worker])
    c.save(a.E / "camera.json", dict(**data, cost=c.cost(clock), bindings=refs))
    print(data["groups"])


if __name__ == "__main__":
    run(sys.argv[1])
