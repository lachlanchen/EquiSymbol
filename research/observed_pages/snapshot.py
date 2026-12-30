"""Materialize the reserved client without changing the current application.

Only two small source files are copied. All code trees, data, weights and
evidence are shared with the caller's checkout. Run both the foreground
server and its collector from the new directory. The service check requires
their working directories to be identical.
"""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile

SOURCE = "5b6b5277cf7216df271a96c392e3a946a5cd70c7"
RESERVATION = "2b2d5a180b403bca5bcff0d0ec975bf0b302cd4fd5146c1ed85d0fd9f7fc30a1"
CLIENT = "ilm_client.py"
LINKS = (
    ".local",
    "evidence",
    "equisymbol",
    "model",
    "models",
    "radial",
    "research",
    "references",
    "assets",
)


def prepare():
    root = Path(__file__).resolve().parents[2]
    ticket = (root / "evidence/stream-v1/observed-pages/reserve.json").read_bytes()
    if sha256(ticket).hexdigest() != RESERVATION:
        raise ValueError("Wrong reservation")
    bindings = json.loads(ticket)["bindings"]
    data = subprocess.run(
        ["git", "show", f"{SOURCE}:{CLIENT}"],
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    for name, expected in bindings.items():
        if (
            sha256(data if name == CLIENT else (root / name).read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError(f"Changed source {name}")
    stage = Path(tempfile.mkdtemp(prefix="eq-picture-source-"))
    if root == stage or root in stage.parents:
        raise ValueError("Use a private temporary directory outside the source tree")
    (stage / CLIENT).write_bytes(data)
    (stage / "tools").mkdir(mode=0o700)
    command = stage / "tools/ilm"
    command.write_bytes((root / "tools/ilm").read_bytes())
    command.chmod(0o700)
    for sub in LINKS:
        if (root / sub).is_dir():
            (stage / sub).symlink_to(root / sub, target_is_directory=True)
    return stage


if __name__ == "__main__":
    os.umask(0o077)
    print(prepare())
