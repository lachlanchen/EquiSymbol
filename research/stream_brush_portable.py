"""Preserve the original inventory locally and export its code keys relative to the project."""

import sys
from pathlib import Path
from research.stream_brush_data import DATA, LOCAL, read, write, sha


def main(first):
    raw = LOCAL / "preparation-machine.json"
    if not first or sha(DATA) != first or raw.exists():
        raise ValueError("Unrecognized local preparation")
    source = read(DATA)
    keys = source["bindings"]
    new = {}
    for p, x in keys.items():
        target = Path(p).resolve().relative_to(Path.cwd())
        if target.as_posix() in new or sha(target) != x:
            raise ValueError("Ambiguous or changed code")
        new[target.as_posix()] = x
    normalized = {
        **source,
        "bindings": new,
        "receipt": {"initial": first, "relative_paths": sha(__file__)},
    }
    raw.write_bytes(DATA.read_bytes())
    if sha(raw) != first:
        raise ValueError("Original changed")
    write(DATA, normalized)
    print("portable", sha(DATA))


if __name__ == "__main__":
    main(*sys.argv[1:])
