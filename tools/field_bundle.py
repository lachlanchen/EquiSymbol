"""Assemble the local application without evaluation files or a second model copy."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse

from tools import illustrated_port as port

BASE = port.base
ROOT = BASE.ROOT
READER = ROOT / ".local/stream-v1/illustrated-port/edition"
PRIOR = "55ae06078067097c0823af111c2be6309a81529bb2cdf5ac4de906286a196c92"
HERE = "evidence/stream-v1/field-studio/"
FINAL = "evidence/stream-v1/field-batches/run.json"
NEW_MODEL = ".local/stream-v1/direct-questions/ask.safetensors"


def files(enabled):
    if (
        not isinstance(enabled, dict)
        or set(enabled) != {"paths", "recall", "paragraph"}
        or any(not isinstance(on, bool) for on in enabled.values())
        or not any(enabled.values())
        or enabled["paragraph"]
    ):
        raise ValueError("Expected the verified fixed-layout release")
    for package, names in (
        ("tools", ["ilm-field-studio"]),
        (
            "tools/ready_studio",
            ["__init__.py", "runtime.py", "page.py", "choice.css", "choice.js"],
        ),
        (
            "equisymbol/field_studio",
            [
                "__init__.py",
                "__main__.py",
                "answers.py",
                "batch.py",
                "extra.js",
                "interface.py",
                "release.py",
                "workspace.py",
            ],
        ),
    ):
        yield from (f"{package}/{name}" for name in names)
    if enabled["paths"]:
        yield from (
            "equisymbol/calculation_paths/" + fname
            for fname in ("__init__.py", "choice.py", "runtime.py")
        )
    if enabled["recall"]:
        yield "equisymbol/direct_questions/__init__.py"
        yield "equisymbol/direct_questions/forms.py"
        yield NEW_MODEL


def verified(root, descriptor, pin):
    path = BASE.item(root, descriptor)
    data = path.read_bytes()
    if not pin or sha256(data).hexdigest() != pin:
        raise ValueError("The file differs from its receipt")
    return data


def read(root, name, pin):
    item = json.loads(verified(root, name, pin))
    if item.get("verified") is not True:
        raise ValueError("Expected a verified application record")
    return item


def table(root, key):
    from equisymbol.field_studio.release import ACTIVE

    final = read(root, FINAL, key)
    live = read(root, HERE + "installed.json", final["installed"])
    trial = read(root, HERE + "trial.json", live["trial"])
    current = read(root, HERE + "release.json", trial["release"])
    flags = current["enabled"]
    if not (
        flags == live["enabled"] == trial["enabled"] == ACTIVE.flags()
        and final["result"]["ready"]
        and final["command"] == live["command"]
    ):
        raise ValueError("The application checks do not support this edition")
    bindings = trial["bindings"]
    if bindings["tools/ilm-field-studio"] != live["command"]:
        raise ValueError("Changed command")
    for name, h in bindings.items():
        if live["bindings"].get(name) != h:
            raise ValueError("Application bindings changed")
    # Each extra decision uses exactly the code that issued the original trial.
    for capability, folder, prefix in (
        ("paths", "calculation-paths", "equisymbol/calculation_paths/"),
        ("recall", "direct-questions", "equisymbol/direct_questions/"),
    ):
        if flags[capability]:
            emit = read(
                root,
                "evidence/stream-v1/" + folder + "/emit.json",
                current["application"][capability],
            )
            for name, h in emit["bindings"].items():
                if name.startswith(prefix):
                    bindings[name] = h
    if flags["recall"]:
        bindings[NEW_MODEL] = ACTIVE.direct_file
    extra = {}
    for name in files(flags):
        raw = verified(root, name, bindings[name])
        extra[name] = [len(raw), sha256(raw).hexdigest()]
    return extra


def create(dest, receipt, root=ROOT, reader=READER):
    """Take a new, local hard-link snapshot. Do not edit linked files in place."""
    dest = dest.absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    added = table(root, receipt)
    previous = port.verify(reader, expected=PRIOR, external=False)
    if (
        not dest.parent.is_dir()
        or len({d.stat().st_dev for d in (dest.parent, root, reader)}) != 1
    ):
        raise ValueError("Use a new directory on the same disk")
    with TemporaryDirectory(dir=dest.parent, prefix=".field-") as work:
        tree = Path(work) / "stage"
        if port.install(tree, reader) != previous:
            raise ValueError("Prior edition changed")
        original = tree / port.MANIFEST
        spec = json.loads(original.read_bytes())
        for name, record in added.items():
            src = BASE.item(root, name)
            out = BASE.item(tree, name)
            out.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            os.link(src, out, follow_symlinks=False)
            spec["files"][name] = record
        # Original is linked to another verified edition. Give the extension its
        # own manifest inode while retaining all earlier files byte for byte.
        extra = (json.dumps(spec, indent=2, sort_keys=True) + "\n").encode()
        temporary = Path(work) / "new.json"
        temporary.write_bytes(extra)
        temporary.replace(original)
        pin = sha256(extra).hexdigest()
        issued = port.verify(tree, expected=pin, external=False)
        if (
            issued["files"] != previous["files"] + len(added)
            or port.inventory(reader)[1] != PRIOR
        ):
            raise ValueError("Inconsistent application inventory")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        tree.rename(dest)
    return issued


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pin", help="Digest of the linked application replay")
    ap.add_argument(
        "destination", type=Path, help="New private directory on this volume"
    )
    args = ap.parse_args()
    print(json.dumps(create(args.destination, args.pin)))


if __name__ == "__main__":
    main()
