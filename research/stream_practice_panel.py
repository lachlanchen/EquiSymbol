"""Build the disjoint assessment from physical handwriting. Persist the key separately."""

from __future__ import annotations
from hashlib import sha256
import io
import sys
import time
import resource
import numpy as np
from PIL import Image
from radial.stream_atlas import normalize, luminance
from radial.stream_folio import Glyph, Folio
from radial.stream_local_words import prepare, realize
from research.stream_legend import read, write, sha
from research.stream_cursive_sources import photos
from research.stream_practice import assets, enroll, SOURCE, OUTPUT, LOCAL, lookup_tables, same
from research.stream_mixed_material import language
from research.stream_mixed_cases import lookup
from research.stream_exam_kit import load_rows, save_rows

PANEL = OUTPUT / "panel.json"
DIRE = LOCAL / "test"
BANK = DIRE / "originals.jsonl.gz"
REQUESTS = DIRE / "prompts.jsonl.gz"
KEY = DIRE / "key.jsonl.gz"


def build(pin):
    start = time.perf_counter()
    if PANEL.exists() or DIRE.exists():
        raise FileExistsError(PANEL)
    h, *_ = assets(pin)
    rec, pixels = enroll(SOURCE)
    data = rec["Test"]
    schedule = lookup_tables(data, 724023)
    if same(schedule) != h["test_schedule"]:
        raise RuntimeError("Changed sample")
    images = []
    rows = []
    for r, raw in zip(data, photos(p["oid"] for p in data), strict=True):
        if sha256(raw).hexdigest() != r["sha"]:
            raise ValueError("recording changed")
        with Image.open(io.BytesIO(raw)) as im:
            g = Glyph.from_image(im)
        if not np.array_equal(normalize(luminance(g)), pixels[r["index"]]):
            raise ValueError("Changed optical plane")
        images.append(g)
        rows.append(dict(index=len(rows), w=g.width, h=g.height, rgba=g.rgba.hex(), digest=g.digest))
    prompts = []
    answers = []
    _, joint = language()
    words = joint.alphabet.encode
    for i, z in enumerate(schedule.tolist()):
        query, at, cluster, zh, variant = z[16:]
        message = lookup(list(zip(z[:16:2], z[1:16:2], strict=True)), query, at, zh, variant=variant)
        gold = z[2 * at + 1]
        request = message.bind(words)
        first, ask, reply = [
            s.render(joint.alphabet.spelling, images.__getitem__)
            for s in (message.page, message.user, message.answer)
        ]
        physical_ = prepare(joint, first, ask)
        a = physical_.bind(joint)
        if a.prompt != request.prompt or len(request.objects) != 17 or len(physical_.images) != 17:
            raise ValueError("Pixel stream changed sequence")
        target = realize(joint, physical_.images, request.target)
        if (
            target.visual.fingerprint != reply.fingerprint
            or reply.fingerprint != Folio((images[gold],)).fingerprint
            or target.stop != "eos"
        ):
            raise ValueError("Changed target or wrong boundaries")
        prompts.append(
            dict(
                id=i,
                bank=physical_.images.fingerprint,
                objects=request.objects,
                visual=request.prompt,
                surfaces=[first.fingerprint, ask.fingerprint],
            )
        )
        answers.append(
            dict(
                id=i,
                key=at,
                cluster=cluster,
                lang="zh" if zh else "en",
                answer=gold,
                expected=reply.fingerprint,
            )
        )
    a = save_rows(BANK, rows)
    b = save_rows(REQUESTS, prompts)
    c = save_rows(KEY, answers)
    write(
        PANEL,
        dict(
            inputs=pin,
            images=a,
            requests=b,
            key=c,
            count=len(prompts),
            drawings=len(images),
            classes=len(set(z["cluster"] for z in answers)),
            source=sha(__file__),
            template=sha("research/stream_mixed_cases.py"),
            duration=time.perf_counter() - start,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print("enrolled", sha(PANEL), len(prompts))


def load(pin):
    if not pin or sha(PANEL) != pin:
        raise ValueError("panel digest")
    h = read(PANEL)
    if h["source"] != sha(__file__) or h["template"] != sha("research/stream_mixed_cases.py"):
        raise ValueError("Changed provenance")
    images = []
    for i, r in enumerate(load_rows(BANK, h["images"])):
        g = Glyph(r["w"], r["h"], bytes.fromhex(r["rgba"]))
        if g.digest != r["digest"] or i != r["index"]:
            raise ValueError("drawing drift")
        images.append(g)
    prompts = list(load_rows(REQUESTS, h["requests"]))
    for i, p in enumerate(prompts):
        if (
            set(p) != {"id", "bank", "objects", "visual", "surfaces"}
            or p["id"] != i
            or p["bank"] != Folio(tuple(images[k] for k in p["objects"])).fingerprint
        ):
            raise ValueError("prompt order")
    if len(prompts) != h["count"] or len(images) != h["drawings"]:
        raise ValueError("incomplete panel")
    return h, images, prompts


if __name__ == "__main__":
    build(*sys.argv[1:])
