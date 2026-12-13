"""Prepare the line-break study. Keep published counts separate from raw pages."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
from zipfile import ZipFile, ZipInfo
import numpy as np

from research import stream_flow_material as base
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write
from research.stream_exam_kit import save_rows
from research.prepare_stream_paper_questions import editions, digest
from radial.stream_flow import FEATURES

LIMIT = 4096


def roster(seed, n):
    rng = np.random.Generator(np.random.PCG64(seed))
    yield from map(int, rng.permutation(n))


def body(x):
    return base.h("".join(x.split()).casefold())


def train(root):
    report = {}
    members = []
    keys = set()
    found = set()
    v = np.zeros((2, 3), np.int64)
    with (root / "fit.f16").open("wb") as x, (root / "labels.u8").open("wb") as y:
        for i, k in enumerate(base.COLLECTIONS):
            corpus = base.Corpus(k, "fit")
            count = Counter()
            offset = base.SEED + 100 * i
            for j in roster(offset, corpus.count):
                tag, text = corpus.get(j, 1024)
                count["inspected"] += 1
                if len(text) < 60:
                    count["short"] += 1
                    continue
                key = body(text)
                if tag in keys or key in found:
                    count["repeated"] += 1
                    continue
                seed = int(base.h(tag + "/" + str(offset))[:15], 16)
                obs, labels = base.teach(text, seed)
                if not obs:
                    count["one_line"] += 1
                    continue
                part = int(tag[:8], 16) % 20 == 0
                array = np.asarray(obs, dtype="<f2")
                assert array.shape == (len(labels), FEATURES) and np.isfinite(array).all()
                assert y.tell() * FEATURES * 2 == x.tell()
                members.append(
                    dict(
                        collection=k,
                        index=j,
                        identity=tag,
                        body=key,
                        address=base.h(text),
                        seed=seed,
                        offset=y.tell(),
                        n=len(labels),
                        validation=part,
                    )
                )
                x.write(array.tobytes())
                y.write(bytes(labels))
                v[int(part)] += np.bincount(labels, minlength=3)
                count["documents"] += 1
                count["gaps"] += len(labels)
                count["characters"] += len(text)
                count["validation"] += int(part)
                found.add(key)
                keys.add(tag)
                if count["documents"] == LIMIT:
                    break
            assert count["documents"]
            print(k, dict(count), flush=True)
            report[k] = dict(count)
    save_rows(root / "prepared.jsonl.gz", members)
    return dict(labels=v.tolist(), sources=report, documents=len(keys), gaps=int(v.sum())), keys, found


def pages(root, keys, found):
    results = []
    photos = []
    counts = {}
    fonts = [base.Press(j, p) for j, p in enumerate((24, 28, 31))]
    with ZipFile(root / "images.zip", "w") as store:
        added = set()
        for i, k in enumerate(base.COLLECTIONS):
            corpus = base.Corpus(k, "dev")
            count = Counter()
            for j in roster(base.SEED + i * 100 + 1, corpus.count):
                count["inspected"] += 1
                tag, text = corpus.get(j, 480)
                key = body(text)
                if tag in keys or key in found:
                    count["repeated"] += 1
                    continue
                if len(text) < 144:
                    count["short"] += 1
                    continue
                font = fonts[(i + count["documents"]) % len(fonts)]
                seed = int(base.h(tag + "printed")[:15], 16)
                obj = font.print(text, seed)
                if obj is None:
                    count["no_complete_print"] += 1
                    continue
                gray, lines = obj
                keys.add(tag)
                found.add(key)
                count["documents"] += 1
                count["paragraphs"] += text.count("\n")
                count["characters"] += len(text)
                images = {}
                for kind, blob in zip(("clean", "noisy"), editions(gray), strict=True):
                    address = digest(blob)
                    if address not in added:
                        store.writestr(ZipInfo(address), blob)
                        added.add(address)
                    images[kind] = address
                rid = len(photos)
                results.append(
                    dict(
                        id=rid,
                        collection=k,
                        index=j,
                        identity=tag,
                        body=key,
                        address=base.h(text),
                        seed=seed,
                        font=font.index,
                        size=font.pt,
                        lines=lines,
                        text=text,
                    )
                )
                photos.append(dict(id=rid, images=images))
                if count["documents"] == 24:
                    break
            counts[k] = dict(count)
    write(root / "images.json", photos)
    save_rows(root / "held.jsonl.gz", results)
    return dict(
        sources=counts,
        documents=len(results),
        distinct_png_and_jpeg=len(added),
        hard_breaks=sum(r["text"].count("\n") for r in results),
        multi=sum("\n" in r["text"] for r in results),
    )


def main(pin):
    t = perf_counter()
    cg = cpu()
    if pin != base.PLAN or base.SOURCE.exists() or base.RECEIPT.exists():
        raise ValueError("Check source registration or existing release")
    fixed = base.bindings()
    base.DEVICE.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=base.DEVICE) as tmp:
        path = Path(tmp)
        a, files, used = train(path)
        b = pages(path, files, used)
        eligible = b["documents"] >= 128 and b["multi"] >= 24
        assert fixed == base.bindings()
        hashes = {f.name: sha(f) for f in sorted(path.iterdir())}
        path.rename(base.SOURCE)
    report = dict(
        training=a,
        held=b,
        eligible=eligible,
        bindings=fixed,
        files=hashes,
        seed=base.SEED,
        cost=receipt(cg, t),
    )
    write(base.RECEIPT, report)
    print(sha(base.RECEIPT), eligible, b["documents"], b["multi"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
