"""Write camera measurements in source order, using only pretraining material."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from time import perf_counter

import numpy as np

from research import stream_crop_material as material
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write
from research.stream_exam_kit import save_rows

HERE = "research/prepare_stream_crop_learning.py"


def make(lines, folder):
    start = perf_counter()
    alpha = material.alphabet()
    stats = defaultdict(Counter)
    total = Counter()
    counts = Counter()
    last = None
    addresses = []
    used = set()
    bodies = set()
    cursor = 0
    faces = Counter()
    with ExitStack() as managers:
        image, tone, words = [
            managers.enter_context((folder / name).open("wb"))
            for name in ("matrix.u8", "contrast.f16", "targets.u16")
        ]
        for m in lines:
            assert m["identity"] not in used
            used.add(m["identity"])
            group = m["collection"]
            if last != group:
                corpus = material.flow.Corpus(group, "fit")
                last = group
            text = material.document(corpus, m)
            partition = "validation" if m["validation"] else "fit"
            key = partition + "/" + group
            exact = material.flow.h("".join(text.split()).casefold())
            duplicate = exact in bodies
            bodies.add(exact)
            if duplicate:
                detail = dict(lines=[], counts=dict(repeated=1), original=None)
                n = 0
            else:
                pixels, radiometry, y, detail = material.generate(text, m["identity"], alpha)
                n = len(y)
                assert pixels.shape == (n, material.WIDTH) and pixels.dtype == np.uint8
                assert radiometry.shape == (n, material.EXTRA) and np.isfinite(radiometry).all()
                assert n == detail["counts"].get("printed", 0)
                assert np.all(y < len(alpha)) and y.dtype == np.dtype("<u2")
                assert (
                    cursor * material.WIDTH == image.tell()
                    and cursor * material.EXTRA * 2 == tone.tell()
                )
                assert words.tell() == cursor * 2
                image.write(pixels.tobytes())
                tone.write(radiometry.tobytes())
                words.write(y.tobytes())
                for _, _, i, _, k in detail["lines"]:
                    faces[material.FACES[i][0]] += k
            stats[key].update(detail["counts"])
            stats[key].update(selected=1, used=int(n > 0))
            counts[partition] += n
            total.update(detail["counts"])
            addresses.append(
                dict(
                    identity=m["identity"],
                    collection=group,
                    partition=partition,
                    index=m["index"],
                    offset=cursor,
                    n=n,
                    body=exact,
                    **detail,
                )
            )
            cursor += n
            if len(addresses) % 250 == 0:
                print(len(addresses), cursor, round(perf_counter() - start, 1), flush=True)
    saved = save_rows(folder / "addresses.jsonl.gz", addresses)
    assert saved == sha(folder / "addresses.jsonl.gz")
    assert sum(faces.values()) == sum(counts.values()) == total["printed"] == cursor
    assert all(v["used"] for v in stats.values()) and len(stats) == 2 * len(material.flow.COLLECTIONS)
    return dict(
        totals=total, groups=stats, partitions=counts, primary_faces=faces, selected=len(addresses)
    )


def main(protocol):
    t = perf_counter()
    unit = cpu()
    if protocol != material.STUDY or material.LEDGER.exists() or material.FOLDER.exists():
        raise ValueError("Need original preregistration and new destination")
    sig = material.signature()
    material.STORE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=material.STORE) as tmp:
        folder = Path(tmp)
        report = make(material.sample(), folder)
        hashes = {f.name: sha(f) for f in folder.iterdir()}
        assert material.signature() == sig
        folder.rename(material.FOLDER)
    cost = receipt(unit, t)
    write(material.LEDGER, dict(script=sha(HERE), bindings=sig, files=hashes, cost=cost, **report))
    print(sha(material.LEDGER), dict(report["totals"]), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
