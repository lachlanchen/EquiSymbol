"""All modes are run on the same locked reader before scoring any response."""

from collections import Counter
from collections.abc import Callable
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_STORED, ZIP_DEFLATED, ZipFile

import torch
from safetensors.torch import load_file
from equisymbol import story_writer
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from research.stream_camera import emit as printed
from research.screen_energy.readers import ledger
from . import learning as l, materials, render, reserve, study as s, train
from .study import c
from . import accelerator

ART = "answers/ink.zip"
ROWS = "answers/replies.jsonl.gz"
TRIALS = ("clean", "stream", "displaced")
CONDITIONS = ("restart", "continue", "off")


def bindings():
    return [
        *l.dependencies(),
        s.path("restart"),
        s.path("continue"),
        s.path("restore"),
        s.path("screens"),
        s.R / "render.py",
        s.R / "emit.py",
        "research/stream_camera/emit.py",
        "research/screen_energy/readers.py",
        "equisymbol/story_writer.py",
        "radial/stream_folio.py",
        *["equisymbol/" + key + ".py" for key in printed.SOURCES],
    ]


def inventory(pin, pictures):
    auth = s.read("restore", pin)
    kit = s.read("materials", auth["materials"])
    source = s.read("source", kit["source"])
    images = s.read("screens", pictures)
    assert auth["verified"] and auth["source"] == images["source"] == kit["source"]
    assert set(auth["fits"]) == set(CONDITIONS[:2])
    fits = {k: s.read(k, d) for k, d in auth["fits"].items()}
    assert fits["continue"]["control"] == auth["fits"]["restart"]
    assert all(r["materials"] == auth["materials"] for r in fits.values())
    return (kit, fits), (source, images)


def feed(source, images):
    items = list(s.records(source, reserve.INPUT))
    media = list(s.records(images, render.INDEX))
    donors = list(render.donors(items))
    assert len(items) == len(media) == source["inputs"]
    with ZipFile(s.file(images, render.PIXELS)) as archive:

        def read(line, slot):
            k = media[line][slot]["png"]
            if k is not None:
                data = archive.read(k)
                assert c.digest(data) == k
                return data

        for i, (q, m, d) in enumerate(zip(items, media, donors, strict=True)):
            assert (
                i == q["ordinal"] == m["ordinal"]
                and m["donor"] == d
                and q["id"] == m["id"]
            )
            image = read(i, "question")
            yield q, "clean", i, q["passage"], q["question"]
            yield q, "stream", i, read(i, "passage"), image
            yield q, "displaced", d, read(d, "passage"), image


def load(kit, fits):
    raw = s.file(kit, materials.ALPHABET).read_bytes()
    alphabet = Carrier.receive(lexicon(), raw)
    assert not alphabet.corrections and not alphabet.unidentified
    body, camera = printed.native("cuda:0", False)
    desk = story_writer.Desk(camera, alphabet.ink)
    models = {}
    for k, doc in fits.items():
        model = l.initial(kit, k == "continue")
        model.load_state_dict(load_file(str(s.file(doc, k + "/" + train.TABLES))))
        model.requires_grad_(False).eval()
        assert l.original.signature(model) == doc["terminal"]
        models[k] = model
    assert body is desk.camera.base
    return desk, models


def timed():
    torch.cuda.synchronize()
    return perf_counter()


def packaged(reply, add):
    def address(tape):
        return None if tape is None else printed.encoded(tape, add, display=True)

    return dict(
        answer=address(reply.surface),
        original=address(reply.evidence),
        trace=reply.trace,
        stop=reply.stop,
        crossings=reply.crossings,
    )


def modes(trial):
    return ("continue",) if trial == "displaced" else CONDITIONS


def predict(desk, models, request, add: Callable):
    row, trial, i, source, query = request
    start = timed()
    try:
        if source is None or query is None:
            raise ValueError("Missing photograph")
        page = desk.read(source, query)
    except ValueError as problem:
        read = timed() - start
        fail = dict(stop="unavailable", message=str(problem))
        root = fail
        arms = {arm: dict(**fail, seconds=0.0) for arm in modes(trial)}
    else:
        read = timed() - start
        root = printed.packet(page.observation, add, page.question)
        root["cuts_between_views"] = sorted(page.ends)
        arms = {}
        for arm in modes(trial):
            writer = models["continue" if arm == "off" else arm]
            begin = timed()
            reply = page.write(writer, disable=arm == "off")
            delay = timed() - begin
            arms[arm] = dict(**packaged(reply, add), seconds=delay)
    return dict(
        id=row["id"],
        group=row["group"],
        ordinal=row["ordinal"],
        trial=trial,
        source=i,
        root=dict(**root, seconds=read),
        writers=arms,
        whole=timed() - start,
    )


def main(pin, pictures):
    start = accelerator.start("read", *bindings(), gpu=True)
    tables, pages = inventory(pin, pictures)
    then = timed()
    desk, models = load(*tables)
    startup = timed() - then
    base = ledger(desk.camera)
    deployed = ledger((desk.camera, models["continue"]))
    loaded = ledger((desk.camera, models))
    assert base["parameters"] == 32165390
    assert (
        deployed["parameters"]
        == base["parameters"] + tables[1]["continue"]["parameters"]
    )
    assert (
        loaded["parameters"]
        == deployed["parameters"] + tables[1]["restart"]["parameters"]
    )
    stats = Counter()
    written = set()
    with TemporaryDirectory(dir=s.W) as tmp:
        work = Path(tmp)
        (work / "answers").mkdir()
        with ZipFile(work / ART, "x", allowZip64=True) as archive:

            def add(data, small=False):
                key = c.digest(data)
                if key not in written:
                    archive.writestr(
                        key, data, compress_type=ZIP_DEFLATED if small else ZIP_STORED
                    )
                    written.add(key)
                return key

            def runs():
                for req in feed(*pages):
                    reply = predict(desk, models, req, add)
                    stats[reply["trial"]] += 1
                    stats[reply["root"]["stop"]] += 1
                    stats["decodes"] += len(reply["writers"])
                    if reply["trial"] == "displaced" and reply["ordinal"] % 50 == 49:
                        print(
                            reply["ordinal"] + 1,
                            round(timed() - then, 2),
                            dict(stats),
                            flush=True,
                        )
                    yield reply

            c.rows(work / ROWS, runs())
        assert (
            stats["clean"]
            == stats["stream"]
            == stats["displaced"]
            == pages[0]["inputs"]
        )
        assert not (s.W / "answers").exists()
        (work / "answers").rename(s.W / "answers")
    files = {k: c.sha(s.W / k) for k in (ART, ROWS)}
    s.finish(
        "read",
        start,
        files=files,
        restore=pin,
        screens=pictures,
        counters=stats,
        payloads=len(written),
        resident=dict(base=base, deployed=deployed, both=loaded),
        load=startup,
        methods=CONDITIONS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
