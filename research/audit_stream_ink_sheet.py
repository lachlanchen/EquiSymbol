"""Verify a paper against every frozen pre-spelling forecast in both models."""

from __future__ import annotations

from base64 import b64decode
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import time

from PIL import Image
from radial.stream_ink_sheet import sheet, unpack
from radial.stream_folio import Folio, Glyph
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

HERE = Path("evidence/stream-v1/visible-law")
FOLDER = Path(".local/stream-v1/visible-law")
EXPECTED = dict(
    native="9d1d9ad51de2917bacc74dc99ed9931d100dfbe6289039b44725f6e54309cd24",
    small="de1cd4386b117768aebc11df554a6065353baf0a6880864246d64622a83a32c9",
)
RESULT = HERE / "sheets/replay.json"


def independent(doc):
    raw = doc.partition(b"<main>")[2].partition(b"</main>")[0]
    assert not re.sub(rb"<[^>]*>", b"", raw)
    defs = re.findall(rb'<image id="g([0-9]+)".*?href="data:image/png;base64,([^"]+)"/>', doc)
    objects = []
    for k, ref in defs:
        assert int(k) == len(objects)
        with Image.open(BytesIO(b64decode(ref, validate=True))) as im:
            assert im.mode == "RGBA" and im.format == "PNG"
            objects.append(Glyph(im.width, im.height, im.tobytes()))
    slots = re.findall(rb'<use href="#g([0-9]+)"/>', raw)
    return Folio(tuple(objects[int(j)] for j in slots))


def study(model):
    assert sha(HERE / (model + ".json")) == EXPECTED[model]
    ledger = read(HERE / (model + ".json"))["ledger"]
    src = FOLDER / model
    digest = sha256()
    times = Counter()
    counts = Counter()
    summary = Counter()
    for row in load_rows(src / "replies.jsonl.gz", ledger):
        if row["policy"] == "ordinary":
            assert not row["files"]["visible"]
            continue
        files = row["files"]["visible"]
        frames = []
        for v in files:
            path = src / v["path"]
            assert sha(path) == v["sha"]
            frames.append(path.read_bytes())
        visual = Folio.join(frames)
        expected = []
        for p in row["trace"]:
            assert p["end"] == p["branches"][-1]["label"] and len(p["branches"]) == 1 + p["marks"]
            expected.extend([event["label"] for event in p["branches"][:-1]])
        assert expected == [g.digest for g in visual.cells]
        counts[row["policy"]] += 1
        summary["surfaces"] += 1
        if not len(visual):
            summary["empty"] += 1
            continue
        start = time.perf_counter()
        html = sheet(visual)
        step = time.perf_counter()
        recovered = unpack(html)
        times["read"] += time.perf_counter() - step
        times["write"] += step - start
        reverse = independent(html)
        assert recovered.cells == reverse.cells == visual.cells
        assert recovered.fingerprint == visual.fingerprint
        summary.update(
            dict(
                addresses=len(visual),
                bytes=len(html),
                visible_pngs=len(frames),
                unique_within=sum(1 for _ in set(expected)),
            )
        )
        for item in (bytes.fromhex(visual.fingerprint), sha256(html).digest()):
            digest.update(item)
    return dict(inputs=ledger, totals=summary, modes=counts, pair_digest=digest.hexdigest(), s=times)


def main():
    t = time.perf_counter()
    cg = cpu()
    if not __debug__ or RESULT.exists():
        raise ValueError("verification already exists")
    result = {m: study(m) for m in EXPECTED}
    write(
        RESULT,
        dict(
            inputs=EXPECTED,
            code=sha("radial/stream_ink_sheet.py"),
            replay=sha(__file__),
            models=result,
            cost=receipt(cg, t),
        ),
    )
    print(sha(RESULT), {m: x["totals"] for m, x in result.items()}, flush=True)


if __name__ == "__main__":
    main()
