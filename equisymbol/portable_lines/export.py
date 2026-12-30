"""Assemble a local, self-contained HTML file. Distribution of weights is separate."""

from __future__ import annotations

from argparse import ArgumentParser
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import json
import re

from .build import HERE, compile_wasm

COEFFICIENTS = "eaba212fc58df6cd4d876458a2e1bceaa8d34375dc09a7f5e9fc3e6707b4cb40"
SCRIPTS = ("kernels.js", "page.js", "exchange.js", "session.js")


def worker():
    return (
        "'use strict';\n"
        + "\n".join((HERE / p).read_text() for p in SCRIPTS)
        + "\nworkerSession();"
    )


def assemble(output: Path, *, manifest: str, weights: bytes):
    spec = json.loads(manifest)
    if spec["digest"] != COEFFICIENTS or sha256(weights).hexdigest() != COEFFICIENTS:
        raise ValueError("Use the verified Lines weights")
    wasm = compile_wasm()
    replacements = {
        "WASM": b64encode(wasm).decode(),
        "STYLES": (HERE / "sheet.css").read_text(),
        "WORKER": worker(),
        "SPEC": manifest,
        "APP": (HERE / "room.js").read_text(),
    }
    body = (HERE / "index.html").read_text()
    for key, value in replacements.items():
        marker = "/*" + key + "*/"
        if (
            body.count(marker) != 1
            or "</script" in value.lower()
            or "</style" in value.lower()
        ):
            raise ValueError(f"Bad placeholder {key}")
        body = body.replace(marker, value)
    left, right = body.split("/*WEIGHTS*/")
    if re.search(r"/\*[A-Z]+\*/", body.replace("/*WEIGHTS*/", "")):
        raise ValueError("Unresolved placeholder")
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    sha = sha256()
    with output.open("xb") as f:
        output.chmod(0o600)
        for part in (left.encode(), b64encode(weights), right.encode()):
            f.write(part)
            sha.update(part)
    return {
        "bytes": output.stat().st_size,
        "sha256": sha.hexdigest(),
        "weights": COEFFICIENTS,
        "code": sha256(wasm).hexdigest(),
        "wasm_bytes": len(wasm),
    }


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    from .pack import embedded, encode, trained

    spec, raw = encode(trained())
    print(json.dumps(assemble(args.output, manifest=embedded(spec), weights=raw)))


if __name__ == "__main__":
    main()
