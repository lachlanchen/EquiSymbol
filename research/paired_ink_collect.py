"""Freeze six readers on the same unlabelled images. No answer input."""

from base64 import b64encode
from hashlib import sha256
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import sys

import numpy as np

from radial import paired_ink as optical
from radial.build_pocket import require
from research import paired_ink_sources as source
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write

PUBLIC = source.PUBLIC
PRIVATE = source.PRIVATE
SHELL = source.old.data.PRIVATE / "reader/bilingual.html"
EDITION = source.old.data.PUBLIC / "reader/build.json"
EDITION_PIN = "1027ba8926caa7178919a0bd80461fc683f29deab3beb989199dbd1e48477d75"
FREEZE = PUBLIC / "freeze.json"
STORE = PRIVATE / "responses.gz"
OUTPUTS = PRIVATE / "samples.zip"
CODE = (
    "radial/paired_ink.py",
    "radial/stream_print_link.py",
    "radial/stream_edges.py",
    "radial/stream_glance_cpu.py",
    "radial/stream_glance_cpu.cpp",
    "radial/stream_thumbnail.cpp",
    "research/paired_ink_collect.py",
    "research/paired_ink_sources.py",
    "research/emit_stream_glance.py",
)


def bind(seal):
    assert __debug__ and sha(source.META) == seal
    doc = read(source.META)
    assert source.sources() == doc["source"]
    assert sha(EDITION) == EDITION_PIN and sha(SHELL) == read(EDITION)["page_sha256"]
    assert sha(source.old.data.PUBLIC / "more.json") == source.MORE
    assert read(EDITION)["arms"]["more"]["fit"] == source.MORE
    assert read(EDITION)["arms"]["more"]["data_sha256"] == optical.WEIGHTS["more"]
    matcher = source.prints.PUBLIC / "fit.json"
    require(matcher, optical.MATCHER)
    assert sha(read(matcher)["file"]) == read(matcher)["sha256"]
    return dict(
        sources=seal,
        edition=EDITION_PIN,
        reader=source.MORE,
        matcher=optical.MATCHER,
        bindings={f: sha(f) for f in CODE},
    )


def rows(net, zipper, seal, stats):
    used = set()
    for r, q, p in source.reopen(seal):
        obs = net.eye.observe(q, p)
        links = net.match.infer(obs.pictures, obs.index, obs.query)
        variants = {}
        for method in optical.METHODS:
            v = optical.prepare(obs, links, method)
            scores = net.eye.logits(v)
            assert np.all(np.isfinite(scores) == (np.arange(len(p))[:, None] + np.arange(96) < len(p)))
            selected = optical.cpu.decode(scores, p)
            answer = selected.pictures
            a, b = selected.start, selected.stop
            assert answer == p.take(range(a, b)).strip_labels()
            payload = source.old.base.serialize(answer)
            sig = sha256(payload).hexdigest()
            if sig not in used:
                zipper.writestr(sig, payload)
                used.add(sig)
            variants[method] = dict(
                ink=answer.fingerprint,
                image=sig,
                left=a,
                right=b,
                confidence=selected.probability,
                factors=b64encode(selected.coordinate).decode(),
                first=sha256(v.pictures.tobytes()).hexdigest(),
                geometry=sha256(v.margins.tobytes()).hexdigest(),
                matrix=sha256(scores.tobytes()).hexdigest(),
            )
            stats["scores"] += int(np.isfinite(scores).sum())
            stats["answers"] += 1
        if not links:
            assert all(v == variants["raw"] for v in variants.values())
        yield dict(**r, links=list(map(list, links.items())), returns=variants)
        if (r["ordinal"] + 1) % 256 == 0:
            print("collected", r["ordinal"] + 1, flush=True)
    stats["distinct"] = len(used)


def restore(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Require the external output digest")
    doc = read(FREEZE)
    assert doc["inputs"] == bind(doc["inputs"]["sources"])
    assert doc["pixels"] == sha(OUTPUTS) and sha(STORE) == doc["rows"]
    return doc, list(load_rows(STORE, doc["rows"]))


def main(seal):
    start = perf_counter()
    cg = cpu()
    if any(f.exists() for f in (STORE, OUTPUTS, FREEZE)):
        raise FileExistsError("Retain first predictions")
    inputs = bind(seal)
    net = optical.Reader.load(path=SHELL)
    packed = optical.cpu.packed(source_state())
    assert np.array_equal(packed, net.eye.weights)
    stats = dict(answers=0, scores=0)
    with ZipFile(OUTPUTS, "x", compression=ZIP_DEFLATED) as f:
        key = save_rows(STORE, rows(net, f, seal, stats))
    assert stats["answers"] == source.TOTAL * len(optical.METHODS)
    write(
        FREEZE,
        dict(
            inputs=inputs,
            rows=key,
            pixels=sha(OUTPUTS),
            counts=stats,
            parameters=optical.PARAMETERS,
            assets=dict(
                packed_bytes=packed.nbytes,
                matcher_bytes=read(source.prints.PUBLIC / "fit.json")["bytes"],
            ),
            cost=receipt(cg, start),
        ),
    )
    print(sha(FREEZE), stats)


def source_state():
    from radial.build_bilingual import stored

    return stored("more")


if __name__ == "__main__":
    main(*sys.argv[1:])
