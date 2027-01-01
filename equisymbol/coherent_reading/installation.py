"""Recover the verified joint update from the public single-camera web reader.

The downloaded base and the visible reader share one camera update with
Python. The patch appears once in the browser file, as reviewed.
"""

from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
from .restore import ordered

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "evidence/stream-v1/coherent-reading"
BROWSER = "1e7e5847dcca7d3600f60b22fadab7a1adf549ee148b7825f718d85dc3736481"
PAGE = "read-page.html"


def checked(path, value):
    data = path.read_bytes()
    if sha256(data).hexdigest() != value:
        raise ValueError("Unexpected reader file " + path.name)
    return data


def record(name, pin):
    item = json.loads(checked(RELEASE / (name + ".json"), pin))
    if not item["verified"] or item["stage"] != name:
        raise ValueError("Incomplete reader release")
    return item


def installed():
    browser = record("browser", BROWSER)
    site = record("site", browser["site"])
    export = record("export", site["export"])
    if not (
        site["eligible"]
        and browser["passes"]
        and browser["verified_ui"]
        and site["engine"] == browser["engine"] == export["engine"]
    ):
        raise ValueError("Unavailable joint camera")
    page = checked(ROOT / "docs" / PAGE, site["files"][PAGE])
    marker = b"function loadUpdate(){return "
    if page.count(marker) != 1:
        raise ValueError("Expected exactly one optical update")
    body = page.split(marker, 1)[1].split(b"\n", 1)[0]
    if not body.endswith(b"}}"):
        raise ValueError("Incomplete camera")
    header = json.loads(body[:-1])
    blob = b64decode(header.pop("bytes"), validate=True)
    if (
        header != export["model"]
        or len(blob) != header["size"]
        or sha256(blob).hexdigest() != header["sha"]
    ):
        raise ValueError("Reader update does not match")
    cut = export["cut"] if site["support"] else None
    if cut != site["spec"].get("cut"):
        raise ValueError("Inconsistent threshold")
    return ordered((blob, header, export["tilt"], export["engine"], cut))
