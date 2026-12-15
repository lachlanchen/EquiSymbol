"""Audit the printed repertoire of each volume independently of model scores."""

from __future__ import annotations
import base64
import gzip
import json
from pathlib import Path
import sys

from radial.form_material import PREPARED, DATA, BASE, sha, read
from radial.form_archive import LOCAL, VOLUME, INDEX, FILENAME
from radial.form_ink import print_cell
from radial.build_local_chronicle import INDEX as LOCAL_PIN
from radial.build_chronicle import DEFAULT
from research.chronicle_requests import PRIVATE, RESERVE
from research.chronicle_browser_parity import KEY, RESERVATION
from research.chronicle_sources import save


def font(path):
    body = path.read_bytes()
    boundary = KEY.encode()
    if body.count(boundary) != 1:
        raise ValueError("Need one packaged type case")
    return json.loads(body.split(boundary, 1)[-1].split(b"</script>", 1)[0])


def readback(data):
    mask = data["tiles"]
    raw = gzip.decompress(base64.b64decode(mask["data"], validate=True))
    chars = data["chars"]
    assert len(set(chars)) == len(chars) and len(raw) == 1024 * len(chars) == mask["bytes"]
    assert sha(raw) == mask["sha"]
    return {k: raw[i * 1024 : (i + 1) * 1024] for i, k in enumerate(chars)}


def integrity(path, old, requests, preview):
    ed = font(path)
    assert ed["preview"] == preview
    assert ed["book"] == old["book"]
    cell = readback(ed["font"])
    previous = readback(old["font"])
    assert all(cell[k] == prev for k, prev in previous.items())
    # Independent reprint of every question type. Repeats count in the totals.
    used = set("".join(requests))
    lost = used - set(previous)
    assert used <= set(cell)
    for k in used:
        assert cell[k] == print_cell(k)
    return dict(
        type_case_sha256=ed["font"]["tiles"]["sha"],
        types=len(cell),
        unique_used=len(used),
        questions=len(requests),
        cells=sum(map(len, requests)),
        matched_cells=sum(len(x) for x in requests),
        original_types=len(previous),
        original_lacking=len(lost),
        originally_external=sum(not lost.isdisjoint(s) for s in requests),
        originally_external_cells=sum(c in lost for s in requests for c in s),
    )


def check(mode):
    assert mode in ["preview", "release"]
    preview = mode == "preview"
    cases = json.loads(read(PRIVATE, json.loads(read(RESERVE, RESERVATION))["source"]))
    pub = []
    local = []
    for c in cases:
        (local if c["split"] in ("legacy", "direct") else pub).append(c["question"])
    assert len(pub) == 6882 and len(local) == 192
    previous = json.loads(
        read(PREPARED, "0b1c58b68a23608f29025269e2dadf30221d492bced05bf6ffcebe75495a141f")
    )
    private = json.loads(read(VOLUME, json.loads(read(INDEX, LOCAL_PIN))["volume"]))
    out = dict(
        script=sha(Path(__file__).read_bytes()),
        mode=mode,
        roster=RESERVATION,
        public=integrity(DATA / "reader/preview.html" if preview else DEFAULT, previous, pub, preview),
        local=integrity(LOCAL / "layout.html" if preview else FILENAME, private, local, preview),
    )
    print(out)
    save(BASE / ("reader/type_" + mode + ".json"), out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    check(*sys.argv[1:])
