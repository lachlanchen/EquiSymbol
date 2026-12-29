"""Reuse verified photographs of exactly the same editions, never previous questions."""

from contextlib import closing
from time import perf_counter as now
import sys
import numpy as np

from research.document_eye.study import s
from research.reading_shelf import fetch
from research.long_documents import encode as earlier, rank as old
from equisymbol.document_eye import embedding, pages, library, routes
from . import study as u
from .study import c, d

STAGE = "vectors"


def stem(job):
    return f'vectors/{job["group"]:03d}'


def prior(plan, previous):
    vectors, native, _, jobs, indexes = old.inputs(previous)
    assert native["reservation"] == u.SINGLE == plan["single"]
    return vectors, {
        j["name"]: (j, table) for j, table in zip(jobs, indexes, strict=True)
    }


def encode(model, job, prior_data, pins):
    path = u.W / (stem(job) + ".npz")
    meta = u.W / (stem(job) + ".json")
    if not meta.exists():
        measures = []
        vectors, old_docs = prior_data
        cached = old_docs.get(job["name"])
        tic = now()
        if cached is not None:
            source, doc = cached
            assert (
                source["sha"] == doc["sha"] == job["sha"]
                and source["count"] == job["count"]
            )
            frames, _, _ = earlier.validate(vectors, source, doc)
        with closing(library.photos(library.source(d.document(job)))) as photos:
            images = []
            columns = {k: [] for k in earlier.NAMES}
            for j, photo in enumerate(photos):
                ink = pages.identity(photo)
                images.append(ink)
                if cached is not None:
                    assert frames.identities[j] == ink
                else:
                    vec, call = model.encode(photo, query=False)
                    columns["pages"].append(vec)
                    measures.append(dict(what="pages", key=ink, **call))
            assert len(images) == job["count"]
        middle = now()
        for q in job["questions"]:
            pic = earlier.picture(q["text"])
            assert pages.identity(pic) == q["ink"]
            for k, value in zip(u.ENCODERS, (pic, q["text"]), strict=True):
                vec, call = model.encode(value, query=True)
                columns[k].append(vec)
                measures.append(
                    dict(
                        what=k,
                        key=q["ink"] if k == "picture" else c.digest(q["text"]),
                        **call,
                    )
                )
        end = now()
        arrays = {k: np.stack(v) for k, v in columns.items() if v}
        sha = c.install(path, lambda h: np.savez(h, **arrays))
        c.save(
            meta,
            dict(
                sha=sha,
                pins=pins,
                group=job["group"],
                images=images,
                calls=measures,
                cached=cached is not None,
                page_s=middle - tic,
                question_s=end - middle,
                invocation=c.cost(c.timeline())["invocation"],
            ),
        )
    saved = c.read(meta)
    assert saved["pins"] == pins
    c.check(path, saved["sha"])
    return {stem(job) + ".npz": saved["sha"], stem(job) + ".json": c.sha(meta)}


def validate(job, receipt, prior_data):
    meta = c.read(u.file(receipt, stem(job) + ".json"))
    loaded = u.file(receipt, stem(job) + ".npz")
    assert (
        meta["group"] == job["group"]
        and meta["pins"] == receipt["bindings"]
        and meta["sha"] == c.sha(loaded)
    )
    vectors, docs = prior_data
    assert (job["name"] in docs) == meta["cached"]
    expected = {
        k: [
            q["ink"] if k == "picture" else c.digest(q["text"])
            for q in job["questions"]
        ]
        for k in u.ENCODERS
    }
    if not meta["cached"]:
        expected["pages"] = meta["images"]
    with np.load(loaded, allow_pickle=False) as z:
        assert set(z.files) == set(expected)
        arrays = {k: z[k] for k in z.files}
    for k, values in expected.items():
        calls = [a for a in meta["calls"] if a["what"] == k]
        assert [r["key"] for r in calls] == values
        assert all((r["patches"] > 0) == (k != "typed") for r in calls)
        routes._unit(arrays[k], (len(values), embedding.WIDTH))
    if meta["cached"]:
        source, table = docs[job["name"]]
        assert source["sha"] == table["sha"] == job["sha"]
        frame, _, _ = earlier.validate(vectors, source, table)
        frame.check(meta["images"])
    else:
        frame = routes.Frames(tuple(meta["images"]), arrays.pop("pages"))
    assert len(frame.identities) == job["count"]
    return frame, arrays, meta


def main(pin, previous):
    import torch

    tick, bind = u.begin(
        STAGE,
        u.path("reservation"),
        u.R / "encode.py",
        d.path("vectors"),
        d.R / "rank.py",
        d.R / "encode.py",
        d.R / "study.py",
        "research/reading_shelf/fetch.py",
        *(u.S / (k + ".py") for k in ("library", "embedding", "pages", "routes")),
        "equisymbol/visual_dialogue/print_run.py",
        pages.FONT,
        gpu=True,
    )
    plan = u.read("reservation", pin)
    jobs = u.roster(plan)
    prior_data = prior(plan, previous)
    assets = fetch.verify()
    assert prior_data[0]["assets"] == assets and set(assets) == {
        p.name for p in fetch.ROOT.iterdir()
    }
    dest = u.W / "vectors"
    dest.mkdir(mode=0o700, exist_ok=True)
    assert not dest.is_symlink() and not dest.stat().st_mode & 0o077
    before = s.energy()
    tic = now()
    model = embedding.Encoder(fetch.ROOT)
    torch.cuda.synchronize()
    start = now()
    stats = []
    files = {}
    for i, job in enumerate(jobs):
        hashes = encode(model, job, prior_data, bind)
        _, _, r = validate(job, dict(files=hashes, bindings=bind), prior_data)
        files.update(hashes)
        stats.append(r)
        print(
            i + 1,
            len(jobs),
            len(r["images"]),
            int(r["cached"]),
            round(now() - start, 1),
            flush=True,
        )
    measured = s.measure(before)
    calls = {
        k: sum(a["what"] == k for j in stats for a in j["calls"]) for k in earlier.NAMES
    }
    shared = sum(len(j["images"]) for j in stats if j["cached"])
    assert (
        calls["pages"] + shared == plan["eligible_sheets"]
        and sum(r["cached"] for r in stats) == plan["shared"]
    )
    assert all(calls[k] == plan["questions"] for k in u.ENCODERS)
    u.publish(
        STAGE,
        tick,
        bind,
        reservation=pin,
        previous=previous,
        files=files,
        assets=assets,
        calls=calls,
        shared_pages=shared,
        measured=measured,
        parameters=model.parameters,
        weight_bytes=fetch.TOTAL,
        load_s=start - tic,
        invocations=len({r["invocation"] for r in stats}),
        page_s=sum(r["page_s"] for r in stats),
        query_s=sum(r["question_s"] for r in stats),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
