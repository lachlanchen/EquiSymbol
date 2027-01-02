"""Validate or rebuild this workstation's fixed optical projection from local fonts."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import os
import json


ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / ".local" / "stream-v1/reading-tables/forms.npz"
PREPARATION = "9a1aacd0a209604fabaee89b986845eed3b13afde882b60c52b2098d25a2bfe1"


def checked(path, pin):
    data = path.read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError(f"File differs from the recorded edition: {path}")
    return data


def build(out, receipt):
    from research.reading_tables import forms
    import numpy as np
    from radial.ilm.tokens import lexicon

    for name, h in receipt["bindings"].items():
        checked(ROOT / name, h)
    for font in receipt["fonts"]:
        checked(forms.ROOT / font["file"], font["sha256"])
    labels = sorted(
        ch for ch in lexicon().alphabet.spelling.tiles.table if forms.han(ch)
    )
    code, face, shapes, records = forms.references(labels)
    if records != receipt["fonts"]:
        raise ValueError("Unsupported outline or font version")
    np.savez_compressed(out, code=code, face=face, shapes=shapes)


def prepare():
    receipt = json.loads(
        checked(ROOT / "evidence/stream-v1/reading-tables/forms.json", PREPARATION)
    )
    expected = receipt["files"][FILE.name]
    if FILE.is_symlink():
        raise ValueError("Choose a checkout with a local font cache")
    if FILE.exists():
        checked(FILE, expected)
        return dict(verified=True, rebuilt=False, sha256=expected)
    if Path.cwd() != ROOT:
        raise ValueError("Run from the root of this checkout")
    FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=FILE.parent) as output:
        build(output, receipt)
        output.seek(0)
        if sha256(output.read()).hexdigest() != expected:
            raise ValueError(
                "Raster projection differs. Check the installed Pillow, FreeType and NumPy versions."
            )
        os.link(output.name, FILE)
        checked(FILE, expected)
    return dict(verified=True, rebuilt=True, sha256=expected)


def main():
    os.umask(0o077)
    print(json.dumps(prepare()))


if __name__ == "__main__":
    main()
