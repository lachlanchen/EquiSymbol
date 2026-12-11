"""Check the terminal base checkpoint before passing it to dialogue training."""
import argparse
import hashlib
import json
from pathlib import Path


def verified_terminal(directory):
    done = json.loads((directory / "exit.json").read_bytes())
    if not done["complete"]:
        return False
    receipt = json.loads((directory / "checkpoint.json").read_bytes())
    for field in ("step", "targets", "domains"):
        if done[field] != receipt[field]:
            raise ValueError(f"Terminal {field} differs from the saved checkpoint")
    for name, field in (("preview.safetensors", "weights"), ("optimizer.pt", "optimizer")):
        with (directory / name).open("rb") as handle:
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != receipt[field]:
            raise ValueError(f"Terminal file failed verification: {name}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", required=True, action="store_true")
    args = parser.parse_args()
    raise SystemExit(0 if verified_terminal(Path(".local/native-glyph-v1")) else 3)
