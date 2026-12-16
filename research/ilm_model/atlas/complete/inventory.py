"""Independent cell enumeration and full local timings for the extended press."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import torch

from radial.stream_raster import unpack, escape
from research.glyph_law.inputs import bounds, receipt
from research.stream_legend import sha, write
from .. import compile as original
from ..compile import require
from ..score import RESULT as PRIMARY

PUBLIC = original.PUBLIC / "complete"
LOCAL = original.LOCAL / "complete"
DIR = original.DIR / "complete"
RULE = PUBLIC / "protocol.md"
MAP = PUBLIC / "inventory.json"
BRIDGE = Path("radial/offline/atlas_index.js")
INITIAL = Path("radial/offline/atlas_bridge.js")
FIXTURE = Path("tests/atlas_index_check.cjs")
RUN = DIR / "check.cjs"
PLAN = "b412f5fb07595f6ee69ed29fffe99721fee7ab5144a7ec01edd7effedac5fe3d"
ORIGINAL = "03950b2aa5a6dfe90bff4b63c360e6384f6032694128ff86add14ee5347d1ee9"


def bindings():
    return {
        str(p): sha(p)
        for p in (
            RULE,
            BRIDGE,
            FIXTURE,
            RUN,
            INITIAL,
            DIR / "inventory.py",
            Path("radial/stream_raster.py"),
            PRIMARY,
            original.RECEIPT,
        )
    }


def load(pin):
    require(sha(MAP) == pin, "Unbound inventory")
    record = json.loads(MAP.read_bytes())
    require(record["bindings"] == bindings(), "Inputs have changed")
    return record, original.authenticate(record["first"])[1]


def expected(data):
    a = data["alphabet"].decode()
    b = data["names"].decode()
    src = dict(
        zip(
            a,
            map(bytes, unpack(np.frombuffer(data["atlas"], dtype="u1").reshape(-1, 32, 8))),
            strict=True,
        )
    )
    dst = dict(
        zip(b, map(bytes, 255 - np.frombuffer(data["tiles"], dtype="u1").reshape(-1, 1024)), strict=True)
    )
    prior = set(a)
    normal = set(src.values())
    for name in b:
        if name not in src:
            src[name] = escape(name).tobytes()
    reverse = {}
    table = defaultdict(set)
    for j, (k, cell) in enumerate(dst.items()):
        reverse.setdefault(cell, j)
        table[src[k]].add(cell)
    counts = Counter()
    keys = []
    before = sha256()
    after = sha256()
    common = sha256()
    changed = sha256()

    def rgba(gray):
        z = np.empty((1024, 4), dtype="u1")
        z[:, :3] = np.frombuffer(gray, dtype="u1")[:, None]
        z[:, 3] = 255
        return z

    for name, cell in src.items():
        choices = table.get(cell, set())
        if len(choices) == 1:
            out = next(iter(choices))
            route = "converted" if out != cell else "identical"
            keys.append(reverse[out])
        else:
            out = cell
            route = "ambiguous" if choices else "unlisted"
            keys.append(-2 if choices else -1)
        counts[route] += 1
        pixels = rgba(cell)
        converted = rgba(out)
        before.update(pixels)
        after.update(converted)
        pixels[-1, 0] ^= 1
        changed.update(pixels)
        if name in dst and cell in normal and name in prior:
            common.update(converted)
    union = len(src)
    extra = union - len(a)
    ref = dict(
        common=len(set(a) & set(b)),
        untouched=counts["unlisted"] + counts["ambiguous"],
        normal=len(a),
        extra=extra,
        flips=union,
        routes=dict(counts),
        original=before.hexdigest(),
        produced=after.hexdigest(),
        changed=changed.hexdigest(),
        check=common.hexdigest(),
        table=sha256(np.array(keys, dtype="<i4").tobytes()).hexdigest(),
    )
    stats = dict(
        normal=len(a),
        extra=extra,
        sourceKeys=len(set(src.values())),
        destination=len(b),
        destinationKeys=len(reverse),
        overlap=sum(name not in prior and cell in normal for name, cell in src.items()),
        resolved=union - ref["untouched"],
        unlisted=counts["unlisted"],
        ambiguous=counts["ambiguous"],
        sourceBytes=256 * union,
        destinationBytes=len(b) * 1024,
    )
    return ref, stats


def main(pin):
    t = perf_counter()
    torch.set_num_threads(1)
    limit = bounds(8, False)
    require(not MAP.exists(), "Existing inventory")
    require(sha(RULE) == PLAN and sha(PRIMARY) == ORIGINAL, "Not the registered extension")
    first, images = original.authenticate(pin)
    bind = bindings()
    subprocess.run(["node", FIXTURE], check=True)
    ref, expected_stats = expected(images)
    with TemporaryDirectory() as name:
        work = Path(name)
        original.save(images, work)
        proc = subprocess.run(["node", "--expose-gc", RUN, work], capture_output=True)
        require(proc.returncode == 0, proc.stderr.decode()[-1200:])
        trial = json.loads(proc.stdout)
    require(trial["audit"] == ref, (ref, trial["audit"]))
    stats = trial["stats"]
    require(all(stats[k] == v for k, v in expected_stats.items()), "Physical key count differs")
    require(ref["common"] == first["enumeration"]["stats"]["common"], "Common inventory differs")
    visits = trial["visits"]
    require(
        [p[0]["type"] for p in visits] == ["initial", "indexed", "initial", "indexed", "initial"],
        "Timing order",
    )
    observed = [q for p in visits for q in p]
    require(len(observed) == 10 and len({x["receipt"] for x in observed}) == 1, "Benchmark populations")
    med = {
        arm: {m: median(x[m] for x in observed if x["type"] == arm) for m in ("compileMs", "ms")}
        for arm in ("initial", "indexed")
    }
    times = all(med["indexed"][k] <= med["initial"][k] for k in med["initial"])
    require(bindings() == bind, "Changed code")
    cost = receipt(limit, t)
    require(cost["seconds"] < 3600 and cost["swap_bytes"] == 0, "Budget")
    write(
        MAP,
        dict(
            schema="atlas.complete.inventory.v1",
            bindings=bind,
            first=pin,
            cost=cost,
            bytes={f.name: f.stat().st_size for f in [INITIAL, BRIDGE]},
            median=med,
            full_median_ms=median(trial["fullTimes"]),
            time_passed=times,
            **trial,
        ),
    )
    print("terminal", sha(MAP), times)


if __name__ == "__main__":
    main(*sys.argv[1:])
