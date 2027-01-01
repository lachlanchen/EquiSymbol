"""Freeze the browser program and compare it with both original networks on FIT."""

import base64
from collections import Counter
from itertools import islice
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load_file
import torch

from equisymbol import paired_type, phrase_runs, phrase_reader, visual_grid as g
from equisymbol.open_reading import bundle
from equisymbol.open_reading.observations import local_ink, tiles
from equisymbol.paired_stream import PairedStrip
from . import camera, corpus, course, driver, lines, reader, reserve as r, study as s
from .study import c

NOTICES = [
    s.E / "ORIGINS.txt",
    s.E / "MiniLM-NOTICE.txt",
    s.L / "tiles/fonts-noto-cjk.LICENSE.txt",
    s.L / "tiles/fonts-hanazono.LICENSE.txt",
]
VERSION = "open-reader-v1"


def notice():
    return "\n\n".join(f.read_text().rstrip() for f in NOTICES) + "\n"


def sources():
    return [
        *NOTICES,
        *(p.relative_to(Path.cwd()) for p in bundle.SOURCES),
        *driver.SOURCES,
        *s.TILES,
        s.R / "export.py",
        s.R / "reader.py",
        s.R / "corpus.py",
        s.R / "course.py",
        s.R / "camera.py",
        s.R / "lines.py",
        s.R / "reserve.py",
        "equisymbol/paired_stream.py",
        "equisymbol/visible_reply.py",
        "radial/stream_exchange.py",
        "radial/stream_folio.py",
        "radial/stream_tape.py",
        "radial/stream_codec.py",
        "radial/stream_actions.py",
        "radial/stream_raster.py",
    ]


def restore(camera_pin, reader_pin):
    lens = s.read("camera", camera_pin)
    book = s.read("reader", reader_pin)
    assert lens["reservation"] == book["reservation"]
    papers = s.read("reservation", lens["reservation"])
    state = s.read("course", book["course"])
    doc = s.read("strips", lens["strips"])
    grid = g.Grid.load(s.W / r.GRID, papers["files"][r.GRID])
    trie = c.read(s.file(state, course.TRIE))
    model = reader.deep(len(trie["keys"]))
    eye = paired_type.Eye("pair")
    for net, weights, pin in (
        (eye, s.file(lens, camera.WEIGHTS), lens["terminal_parameters"]),
        (model, s.file(book, reader.WEIGHTS), book["terminal"]),
    ):
        net.load_state_dict(load_file(weights), strict=True)
        net.eval()
        assert reader.code(net) == pin
    return lens["reservation"], eye, model, grid, trie, doc


def optical(eye, papers, ask):
    dims = (32, 768)
    images = np.memmap(s.file(papers, lines.X), "u1", "c", shape=(lines.N * 2, *dims))
    diff = Counter()
    for start in (0, lines.N):
        part = images[start : start + 16]
        _, labels = eye(torch.from_numpy(np.asarray(part)))
        for im, ids in zip(part, labels.tolist(), strict=True):
            z = ask(dict(op="frames", ink=base64.b64encode(im.tobytes()).decode()))
            a = np.array(ids) != np.array(z["ids"])
            diff["frames"] += len(a)
            diff["differences"] += int(a.sum())
            diff["lines"] += 1
            diff["identical"] += int(not a.any())
    assert diff["differences"] / diff["frames"] < 0.03
    return dict(diff)


def qa(net, grid, trie, ask):
    optics = local_ink(tiles(grid))
    lex = phrase_runs.Lexicon(trie["keys"], trie["scores"])
    results = []
    for lang in s.LANG:
        for index, (_, p, items) in enumerate(
            islice(corpus.lesson(lang, Counter()), 6)
        ):
            # A training window can start or end on a space. Compare the
            # same full typed input after the public adapter folds whitespace.
            offered = p
            p = corpus.clean(offered)
            q = corpus.clean(items[0]["q"])
            sizes = np.asarray([[len(q), len(p)]], "<i4")
            shape = np.fromiter((grid.codes.get(ch, 0) for ch in q + p), "<u2")
            grouped = lex.group(shape, sizes)
            valid = int(grouped.lengths[0])
            field = phrase_reader.Field(
                torch.tensor(grouped.words[:, :valid].astype("i4")),
                torch.tensor(grouped.owners[None, :].astype("i4")),
                torch.tensor(optics[shape][None]),
                torch.tensor(course.layout(shape, len(q))[None]) / 255.0,
                torch.tensor(sizes).long(),
            )
            logits = net(field).flatten()
            addr = int(logits.argmax())
            first, sub = divmod(addr, 96)
            first -= len(q)
            logmass = float(logits.log_softmax(0)[addr])
            tag = f"{lang}-{index}"
            found = ask(
                dict(
                    page=dict(kind="text", text=offered),
                    pageId="p" + tag,
                    query=dict(kind="text", text=q),
                    queryId="q" + tag,
                )
            )
            assert found["status"] == "chosen" and valid == found["runs"]
            assert found["p"]["text"] == p and found["q"]["text"] == q
            reply = PairedStrip.loads(base64.b64decode(found["eqr"]))
            assert (
                reply.original.fingerprint == reply.reading.fingerprint == found["view"]
            )
            assert p[found["first"] : found["end"]] == found["answer"]
            results.append(
                dict(
                    lang=lang,
                    window=len(offered),
                    typed=len(p),
                    runs=valid,
                    same=first == found["first"] and first + sub + 1 == found["end"],
                    logmass_difference=abs(found["logMass"] - logmass),
                )
            )
    hits = sum(x["same"] for x in results)
    assert hits >= 10
    return dict(fit=len(results), identical=hits, observations=results)


@torch.inference_mode()
def main(camera_pin, reader_pin):
    t, b = s.begin(
        "export",
        *sources(),
        c.check(s.path("camera"), camera_pin),
        c.check(s.path("reader"), reader_pin),
    )
    torch.set_num_threads(1)
    panel, eye, model, grid, trie, papers = restore(camera_pin, reader_pin)
    start = perf_counter()
    data, identity, counts = bundle.encode(eye, model, grid, trie, notice())
    script = bundle.js()
    print(identity, counts, flush=True)
    files = {}
    for name, value in [
        (bundle.MODEL, data),
        (bundle.WORKER, script),
        (driver.ENGINE, driver.run(script)),
    ]:
        files[name] = c.install(s.W / name, lambda f: f.write(value))
    assert (
        identity["sha"] == files[bundle.MODEL]
        and counts["engine"] == files[bundle.WORKER]
    )
    build = perf_counter() - start
    with driver.session(files, identity) as (init, ask):
        sensor = optical(eye, papers, ask)
        print("camera", sensor, flush=True)
        # Drive a printed line through alignment as well as the raw camera.
        from PIL import Image, ImageDraw, ImageFont
        from io import BytesIO

        sheet = Image.new("L", (330, 50), 255)
        ImageDraw.Draw(sheet).text(
            (10, 5),
            "Reading in print.",
            fill=0,
            font=ImageFont.truetype("DejaVuSans.ttf", size=30),
        )
        buf = BytesIO()
        sheet.save(buf, format="PNG")
        trial = ask(
            dict(
                pageId="ink",
                page=driver.picture(buf.getvalue()),
                queryId="demo",
                query=dict(kind="text", text="Reading where?"),
            )
        )
        assert trial["status"] == "chosen" and len(trial["p"]["keys"]) >= 5
        sensor["print_cells"] = len(trial["p"]["keys"])
        field = qa(model, grid, trie, ask)
        print("reader", field["identical"], field["fit"], flush=True)
    s.finish(
        "export",
        t,
        b,
        camera=camera_pin,
        reader=reader_pin,
        reservation=panel,
        version=VERSION,
        model=identity,
        files=files,
        parts=counts,
        build_seconds=build,
        fit=dict(camera=sensor, reader=field, runtime=init),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
