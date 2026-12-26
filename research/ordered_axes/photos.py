"""How often does the print controller move an unrelated natural scene?"""

from collections import Counter
from time import perf_counter
import sys

from PIL import Image
import pyarrow.parquet as pq

from equisymbol.visual_dialogue import ordered_axes as a, page_phase as phase
from research.question_contrast import fetch, corpus
from research.visual_dialogue import common as c
from . import study as s


def images():
    for f, (n, h) in sorted(fetch.FILES.items()):
        if not f.startswith("test-"):
            continue
        path = c.check(fetch.W / f, h)
        assert path.stat().st_size == n
        stream = pq.ParquetFile(path)
        index = 0
        for batch in stream.iter_batches(
            columns=["image"], batch_size=8, use_threads=False
        ):
            for row in batch.column(0).to_pylist():
                raw = row["bytes"]
                yield f, index, c.digest(raw), corpus.image(raw)
                index += 1
        assert index == stream.metadata.num_rows


def sweep(net, tally):
    seen = set()
    for f, i, h, im in images():
        digest = corpus.identity(im)
        tally["all"] += 1
        if digest in seen:
            tally["duplicates"] += 1
            continue
        seen.add(digest)
        row = dict(file=f, index=i, bytes=h, source=digest, size=im.size)
        if not a.supported(im):
            tally["skipped"] += 1
            yield dict(row, skip=True)
            continue
        t = perf_counter()
        out, back, report = net.read(im)
        elapsed = perf_counter() - t
        flip, _ = a.features(im.transpose(Image.Transpose.TRANSPOSE))
        g, d = net.predict(flip)
        assert g == report["paper"] and d == -report["direction"]
        recovered = back.recover(out) if back else out
        assert recovered.size == im.size and recovered.tobytes() == im.tobytes()
        moved = corpus.identity(out) != digest
        tally["inputs"] += 1
        tally["moved"] += moved
        tally["positive"] += report["positive"]
        tally["transpose"] += min(g, d) > 0
        tally["decision_s"] += elapsed
        if tally["inputs"] % 256 == 0:
            print("scene", tally["inputs"], flush=True)
        yield dict(
            row,
            skip=False,
            decision=report,
            view=phase._sha(out),
            changed=moved,
            seconds=elapsed,
        )


def main(pin):
    t = s.begin("photos")
    check = s.read("restore", pin)
    state = s.read("fit", check["fit"])
    net = a.Model.load(s.MODEL, state["state"])
    bound = check["bindings"] | s.bind(
        s.path("restore"),
        s.R / "photos.py",
        "research/question_contrast/fetch.py",
        "research/question_contrast/corpus.py",
    )
    tally = Counter(dict(duplicates=0, skipped=0, inputs=0))
    out = c.rows(s.W / "natural.jsonl.gz", sweep(net, tally))
    assert (
        tally["inputs"] > 0
        and tally["all"] == tally["duplicates"] + tally["skipped"] + tally["inputs"]
    )
    s.publish(
        "photos",
        t,
        bound,
        restore=pin,
        fit=check["fit"],
        state=state["state"],
        revision=fetch.REV,
        files={k: v for k, v in fetch.FILES.items() if k.startswith("test-")},
        counts=tally,
        rows=out,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
