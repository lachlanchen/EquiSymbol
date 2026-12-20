"""Relocate absolute project binding names for publication, retaining the original digest."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

E = Path("evidence/stream-v1/linked-pages")
ALLOWED = {"projection", "trial", "prefix", "regular", "fork", "freeze"} | {
    f"replies/{task}/{arm}"
    for arm in ("regular", "fork", "predict")
    for task in ("pages", "order", "everyday")
    if arm != "predict" or task == "order"
}


def encode(obj):
    return (
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False, allow_nan=False)
        + "\n"
    ).encode()


def relocate(row, source, target):
    names = {}
    for name, value in row["bindings"].items():
        key = target + name[len(source) :] if name.startswith(source) else name
        if key in names:
            raise ValueError("Duplicate portable binding")
        names[key] = value
    return dict(row, bindings=names)


def portable(data, pin, root):
    if sha256(data).hexdigest() != pin:
        raise ValueError("Evidence changed")
    base = str(root.resolve()) + "/"
    obj = json.loads(data)
    moved = relocate(obj, base, "$PROJECT/")
    if relocate(moved, "$PROJECT/", base) != obj or encode(obj) != data:
        raise ValueError("Lossy public representation")
    if "original_sha256" in moved:
        raise ValueError("Already exported")
    payload = encode(dict(moved, original_sha256=pin))
    if any(
        s in payload
        for s in (base.encode(), b"/home/", b"/Users/", b"/mnt/", b"/tmp/", b"/root/")
    ):
        raise ValueError("Unexpected machine path")
    return payload


def export(name, pin):
    if name not in ALLOWED:
        raise ValueError(name)
    src = E / (name + ".json")
    dst = E / "records" / (name + ".json")
    data = portable(src.read_bytes(), pin, Path.cwd())
    dst.parent.mkdir(exist_ok=True, parents=True)
    if not dst.exists():
        with dst.open("xb") as f:
            f.write(data)
    if dst.read_bytes() != data:
        raise ValueError("Public record changed")
    print(name, pin, sha256(data).hexdigest())


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("records", nargs="+", help="record name=local_sha256")
    for spec in args.parse_args().records:
        export(*spec.split("="))
