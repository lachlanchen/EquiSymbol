"""Assemble the six existing addresses. No copying or learning."""

import json
from pathlib import Path
from research.visual_dialogue import common as c

D = Path("evidence/stream-v1/bilingual-desk")
CAMERA = "8e00b76243dcf82e1acde10b897dd777b7306615910228188413741f3cf851be"
JOINT = "4044446e1f9158e5a0a263e7513466dfc2c039b4a672596680b24ec6ba601bf8"
BASIS = "b78264c07b8d3c9ff3835eae39f337c08c4bae83e849ed590af4bfd08df7749e"


def build():
    eye = c.read(c.BASE / "reading-reflow/region.json", CAMERA)
    configuration = c.read(c.HOME / "reading-windows/release.json", JOINT)
    prior = c.read(c.BASE / "direct-reader/cited.json", BASIS)
    names = {
        k: prior["parts"][k]
        for k in ("glyph", "projection", "line", "phrases", "table")
    }
    files = {p: prior["files"][p] for p in names.values()}
    assert files[names["line"]]["sha256"] == eye["final"]
    joint = configuration["arms"]["joint"]
    body = c.HOME / "reading-windows/joint.safetensors"
    assert not body.is_absolute()
    names["state"] = str(body)
    files[str(body)] = dict(bytes=body.stat().st_size, sha256=joint["state"])
    for p, v in files.items():
        c.check(Path(p), v["sha256"])
        assert Path(p).stat().st_size == v["bytes"]
    return dict(
        format="EquiSymbol/Bilingual/1",
        parts=names,
        files=files,
        bytes=sum(r["bytes"] for r in files.values()),
        cuts=joint["cuts"],
        reader=JOINT,
        vision=CAMERA,
        basis=BASIS,
        trainable=configuration["parameters"]["trainable"],
    )


if __name__ == "__main__":
    path = D / "reader.json"
    item = build()
    if path.exists():
        assert json.loads(path.read_bytes()) == item
    else:
        c.save(path, item)
    print(c.sha(path), item["bytes"])
