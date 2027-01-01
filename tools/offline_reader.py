"""Build the complete bilingual reader as a single HTML file, without a network."""

import argparse
from base64 import b64encode
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = ROOT / "evidence" / "stream-v1" / "open-reading"
PAYLOAD = b'<script type="application/octet-stream" id="payload">'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def assemble(target, *, folder=ROOT / "docs", receipts=RECEIPTS):
    """Stream the original weight archive into the unfilled element in the clean app."""
    target = Path(target)
    if target.suffix.lower() != ".html":
        raise ValueError("Use the .html extension")
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    browser = json.loads((receipts / "browser.json").read_bytes())
    site_bytes = (receipts / "site.json").read_bytes()
    site = json.loads(site_bytes)
    spec = site["spec"]
    if (
        not site["eligible"]
        or not browser["passes"]
        or sha(site_bytes) != browser["site"]
        or browser["model"] != spec["sha"]
        or spec["file"] != "read-" + spec["sha"][:16] + ".eqm"
        or not all(c in "0123456789abcdef" for c in spec["sha"])
    ):
        raise ValueError("The page, release and browser checks do not match")
    src = (folder / "read.html").read_bytes()
    if sha(src) != site["files"]["read.html"] or src.count(PAYLOAD + b"</script>") != 1:
        raise ValueError("Expected the clean reader document for this release")
    left, right = src.split(PAYLOAD + b"</script>")
    state = hashlib.sha256()
    n = 0
    # Write to a private file first and publish only if the embedded bytes match.
    with (folder / spec["file"]).open("rb") as model, NamedTemporaryFile(
        dir=target.parent
    ) as temp:
        temp.write(left + PAYLOAD)
        while chunk := model.read(3 * 2**16):
            state.update(chunk)
            temp.write(b64encode(chunk))
            n += len(chunk)
        if n != spec["size"] or state.hexdigest() != spec["sha"]:
            raise ValueError("The installed model does not match this page")
        temp.write(b"</script>" + right)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, target)
    return target


def main():
    p = argparse.ArgumentParser(
        description="Save EquiSymbol Read with the model embedded. Open the file locally."
    )
    p.add_argument("output", type=Path, nargs="?", default=Path("EquiSymbol-Read.html"))
    args = p.parse_args()
    try:
        result = assemble(args.output.expanduser())
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(result.resolve().as_uri())


if __name__ == "__main__":
    main()
