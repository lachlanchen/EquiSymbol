"""Expose only the attributed public seal that passed through a private browser dialogue."""

import json
from pathlib import Path
import sys
from base64 import b64decode
from io import BytesIO
from PIL import Image
from research.verify_stream_visible_desk import key, sha
from research.stream_legend import sha as digest, write, read
from radial.stream_exchange import loads
from radial.stream_folio import png
from radial.stream_sign_readings import native
from research.emit_stream_inline import cpu, receipt
import time

PROOF = Path("evidence/stream-v1/visible-law/browser.json")
ARCHIVE = Path(".local/stream-v1/visible-law/workspace")
EXPORT = PROOF.parent / "return"
ORIGINAL = "33ebc1b6696e0f1685fa352682c7533b9e7a58826f803f3f2df634661fd89b2f"
SOURCE = Path("references/evidence/seal_radical_assessment/specimens") / (ORIGINAL + ".jpg")


def main(pin, root):
    start = time.perf_counter()
    cg = cpu()
    assert __debug__ and digest(PROOF) == pin
    b = read(PROOF)
    jpeg = (Path(root) / SOURCE).read_bytes()
    assert sha(jpeg) == b["example"] == ORIGINAL
    im = Image.open(BytesIO(jpeg)).convert("RGBA")
    mark = key(*im.size, im.tobytes())
    assert mark == b["incoming_rgba"]
    canon = b["requests"]["substitution"]
    raw = (ARCHIVE / "substitution.ndjson").read_bytes()
    assert sha(raw) == canon["raw_hash"]
    first, *events, last = map(json.loads, raw.splitlines())
    assert first["event"] == "surface" and last["event"] == "result"
    assert last["status"] == canon["stop"] == "eos"
    joint = native()
    layers = {}
    for name, obj, pos in (
        ("article", first["data"], b["input_index"]),
        ("before_readback", last["pre"], b["output_index"]),
        ("answer", last["output"], b["output_index"]),
    ):
        packet = loads(b64decode(obj["eqg"]), joint)
        folio = joint.read(packet).cells
        assert obj["fingerprint"] == folio.fingerprint
        assert folio.fingerprint == canon["input_hash" if name == "article" else "output_hash"]
        cell = folio.cells[pos]
        assert cell.text is None and cell.digest == mark and cell.original().size == im.size
        assert cell.rgba == im.tobytes()
        layers[name] = dict(index=pos, packet=obj["fingerprint"], rgba=mark)
    steps = [(e["step"], m) for e in events for m in e["marks"]]
    which, encoded = steps[b["output_index"]]
    frame = events[which]
    assert frame["step"] == which and frame["boundary"] == "picture"
    pic = b64decode(encoded)
    assert png(cell.visual(44)) == pic
    assert canon["pictures"][0] == mark
    # Only the exact licensed rectangle and the matching mark event can leave the archive.
    EXPORT.mkdir(exist_ok=False)
    assets = {"returned.png": png(cell.original()), "preview.png": pic}
    for name, data in assets.items():
        (EXPORT / name).write_bytes(data)
    report = dict(
        browser=pin,
        source=str(SOURCE),
        original=ORIGINAL,
        visible_layers=layers,
        size=list(im.size),
        step=which,
        assets={k: sha(v) for k, v in assets.items()},
        literal=mark,
        version=1,
        code=digest(__file__),
        cost=receipt(cg, start),
    )
    write(EXPORT / "receipt.json", report)
    print(digest(EXPORT / "receipt.json"))


if __name__ == "__main__":
    main(*sys.argv[1:])
