"""Decode observations from the four-byte field and every emitted action from its pixels."""

from __future__ import annotations
from base64 import b64decode
from collections import Counter
from hashlib import sha256
from time import perf_counter
import math
import sys
from zipfile import ZipFile

import numpy as np

from radial.stream_codec import END, LIMIT, V
from radial.stream_exchange import loads
from radial.stream_optical_words import ROWS
from radial.stream_selection_base import lexicon
from research import emit_stream_reading_transfer as out
from research import project_stream_reading_transfer as src
from research import emit_stream_visual_selection as prior
from research.prepare_stream_reading_layer import FILES
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

HERE = "research/verify_stream_reading_transfer.py"
VERIFIED = src.PUBLIC / "confirmation.json"
OLDER = "98b79fc57419c7cc3a6f81f14d4a0a54adde1324d1eecad11dd923ab5fdaf1fc"
ORIGINAL = "cea3f20153e679af976a09ab7dca8d8378cfa4240024571fc62f339557a1cc59"


def unpack(alphabet, line, n):
    codes = (
        np.frombuffer(b64decode(line["code"], validate=True), np.uint8).reshape(n, 4).astype(np.int32)
    )
    p = np.frombuffer(b64decode(line["belief"], validate=True), "<f4").reshape(2, n)
    assert np.all(codes < 193) and np.isfinite(p).all()
    assert np.all((p[0] >= p[1]) & (p[1] >= 0.0) & (p[0] <= 1.0)) and np.all(p[0] + p[1] < 1.00002)
    # Decode from the last two positions, then compare the leading pair.
    b = (codes[:, 3] - codes[:, 2]) % 193
    a = (codes[:, 2] - b) % 193
    assert np.array_equal(a, codes[:, 0]) and np.array_equal(b, codes[:, 1])
    key = 193 * a + b
    assert np.all(key < ROWS)
    assert "".join(alphabet[j] for j in key) == line["text"]
    return key


def visual(inputs, projection, selected, joint):
    inventory = (FILES / "alphabet.txt").read_text()
    assert len(inventory) == ROWS
    bank = src.load_ink(joint, inputs)
    requested = {(name, x["print"]) for x in inputs for name in out.NAMES}
    requested.update((selected, a) for a in bank)
    points = {}
    totals = Counter()
    for line in projection:
        m, k = line["model"], line["address"]
        assert (m, k) not in points
        image = bank[k]
        assert image.fingerprint == line["source"]
        decoded = unpack(inventory, line, len(image))
        totals[m] += len(decoded)
        points[m, k] = line
    assert set(points) == requested
    return points, dict(totals)


def historical():
    d, w = prior.verify(OLDER)
    reads = {
        ("read/" + str(z["document"]), z["pair"]): v["arms"][prior.CONTROL]
        for z, v in zip(d, w, strict=True)
        if z["prompt"] is not None
    }
    summary = src.parallel.PUBLIC / "replies/ordinary-translate.json"
    assert sha(summary) == ORIGINAL
    name = src.parallel.FOLDER / "outputs/ordinary-translate.jsonl.gz"
    t = list(load_rows(name, read(summary)["rows"]))
    assert len(t) == 256
    return reads, t


def check_reply(archive, alpha, joint, r):
    cap = out.CAP[r["task"]]
    ids = r["ids"]
    assert 0 < len(ids) <= cap and len(r["prompt"]) + cap <= 1024
    assert len(r["logps"]) == len(ids) and all(math.isfinite(p) for p in r["logps"])
    assert all(0 <= k < LIMIT for k in ids[:-1]) and 0 <= ids[-1] < V
    stop = "eos" if ids[-1] == END else "control" if ids[-1] >= LIMIT else "cap"
    assert r["stop"] == stop and (stop != "cap" or len(ids) == cap)
    body = b"".join(alpha.words[i] for i in ids if i < LIMIT)
    raw = archive.read(r["wire"])
    assert sha256(raw).hexdigest() == r["wire"]
    ink = joint.read(loads(raw, joint)).cells
    assert alpha.spelling.bytes(ink) == body
    assert len(ink) == len(expected := alpha.spelling.render(body))
    assert all(
        (a.width, a.height, a.rgba) == (b.width, b.height, b.rgba)
        for a, b in zip(ink.cells, expected.cells, strict=True)
    )
    try:
        decoded = body.decode("utf8")
        assert r["valid_utf8"]
    except UnicodeError:
        decoded = body.decode("utf8", "replace")
        assert not r["valid_utf8"]
    assert r["text"] == decoded
    return len(ink)


def confirmed(freeze, pin):
    if not pin or sha(VERIFIED) != pin:
        raise ValueError("No permission to join answers before verification")
    x = read(VERIFIED)
    assert x["freeze"] == freeze and x["script"] == sha(HERE)
    assert x["total"] == 5920 and x["materials"] == read(out.FROZEN)["materials"]
    return out.verify(freeze)


def main(freeze):
    group = cpu()
    start = perf_counter()
    if VERIFIED.exists():
        raise FileExistsError("Keep first confirmation")
    info, inputs, req, responses, projection = out.verify(freeze)
    strategy = info["selected"]
    codec, joint = lexicon()
    points, measurements = visual(inputs, projection, strategy, joint)
    print("positions", measurements, flush=True)
    admissible, pool, counts = out.questions(codec, inputs, points, strategy)
    assert admissible == req and all(info["counts"][k] == v for k, v in counts.items())
    assert len(responses) == sum(map(len, pool.values()))
    answers = {}
    rendered = 0
    with ZipFile(out.FOLDER / "pixels.zip") as z:
        assert len(z.namelist()) == len(set(z.namelist()))
        assert set(z.namelist()) == {v["wire"] for v in responses}
        for j, r in enumerate(responses):
            k = r["task"], r["key"]
            assert k not in answers and r["prompt"] == pool[k[0]][k[1]]
            rendered += check_reply(z, joint.alphabet, joint, r)
            answers[k] = r
            if (j + 1) % 1024 == 0:
                print("replies", j + 1, rendered, flush=True)
    old, trans = historical()
    rows = {t["id"]: t for t in inputs}
    totals = Counter()
    for v in req:
        if v["arm"] != "typed":
            continue
        a = answers[v["task"], v["answer"]]
        tag = v["task"]
        if tag == "translate":
            t = rows[v["id"]]
            archived = trans[t["index"]]
            assert archived["id"] == t["request"]
            former = archived["response"]
        else:
            former = old[v["id"], v["number"]]
        totals[tag] += 1
        if former["ids"] != a["ids"]:
            totals[tag + "_changed_ids"] += 1
        if former["text"] != a["text"] or former["stop"] != a["stop"]:
            totals[tag + "_changed_reply"] += 1
    assert totals["read"] == 344 and totals["translate"] == 256 and len(req) == 5920
    doc = dict(
        freeze=freeze,
        materials=info["materials"],
        script=sha(HERE),
        previous_read=OLDER,
        previous_translate=ORIGINAL,
        comparison=totals,
        total=len(req),
        observations=measurements,
        surfaces=len(responses),
        cells=rendered,
        cost=receipt(group, start),
    )
    write(VERIFIED, doc)
    print(sha(VERIFIED), totals, doc["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
