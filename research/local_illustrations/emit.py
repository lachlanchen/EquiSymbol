"""Count and time the same illustrated service, from original photos to the emitted EqG packet."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
from zipfile import ZipFile
import torch
from equisymbol.visual_dialogue import illustrated_reading as r, ink
from research.reading_field import fetch
from research.pictured_catalogue.emit import Store
from research.train_stream_corpus import energy
from . import study as s
from .study import c

ROOT = Path("models/glyph-stream")


def process_duration():
    ticks = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
    return float(Path("/proc/uptime").read_text().split()[0]) - ticks / os.sysconf(
        "SC_CLK_TCK"
    )


def dependencies(policy, fit, proof, networks):
    assert proof == s.PROOF and networks == s.PROJECTION
    table = c.read(s.NETWORKS, networks)
    c.verify(table["bindings"])
    schema = c.read(s.path("proof"), proof)
    for path, data in schema["modules"].items():
        c.check(path, data["source"])
    trained = table["networks"]
    files = {
        "caption.safetensors": trained["caption"]["sha256"],
        "point.safetensors": fit["weights"],
    }
    if policy == "local":
        files["direction.safetensors"] = trained["direction"]["sha256"]
    assets = [c.check(s.original.MODEL / k, h) for k, h in files.items()]
    return c.pins(
        [
            s.A / "protocol.md",
            s.NETWORKS,
            s.path("proof"),
            s.R / "study.py",
            s.R / "emit.py",
            s.R / "portable.py",
            "equisymbol/sightline_model.py",
            *schema["modules"],
            *(
                c.M / (name + ".py")
                for name in (
                    "order_paths",
                    "illustrated_reading",
                    "visible_subject",
                    "subject_patches",
                    "atlas_book",
                )
            ),
            *assets,
        ]
    )


def sizes(reader, fit, gpu):
    atlas, _ = s.original.load("alphabet", fit["alphabet"])
    font = reader.pointer.alphabet
    models = [
        "visible-subject/" + name + ".safetensors"
        for name in (["point", "caption"] if gpu else ["point", "caption", "direction"])
    ]
    common = [
        "layout.safetensors",
        "compass.safetensors",
        "line.safetensors",
        "flow/small-print.safetensors",
    ]
    classes = {
        "networks": models + common,
        "letter_prior": ["flow/letter-prior.int8"],
        "camera_info": ["alphabet.json", "vision.json"],
        "glyphs": ["bytes.json", "tiles/manifest.json", "tiles/palette.bin"],
    }
    files = {
        k: {p: (ROOT / p).stat().st_size for p in names} for k, names in classes.items()
    }
    files["book"] = {
        p.name: p.stat().st_size for p in (r.volume.CATALOGUE, r.volume.TILES)
    }
    files["templates"] = {
        "printed.npz": c.check(s.original.W / "printed.npz", atlas["file"])
        .stat()
        .st_size
    }
    files["fonts"] = {p: (ink.FONT_HOME / p).stat().st_size for p, _ in ink.FACES}
    if gpu:
        files["foundation"] = {
            name: spec["size"] for name, spec in fetch.spec()["files"].items()
        }
    byte = {k: sum(x.values()) for k, x in files.items()}
    model = reader.reader.camera.eye.model
    assert (
        not model.training
        and r.count(model) == reader.about["components"]["camera"]
        and model.prior.size == 27**4
    )
    items = dict(
        files=files,
        bytes=byte,
        total=sum(byte.values()),
        optical_prior=int(model.prior.size),
        alphabet=dict(
            count=len(font.names),
            unique=len(set(font.names)),
            alias_slots=len(font.aliases),
            layers={
                key: dict(bytes=int(x.nbytes), values=int(x.size))
                for key, x in (
                    ("face", font.face),
                    ("keys", font.keys),
                    ("shapes", font.shapes),
                )
            },
        ),
    )
    return items


def run(actors, raw, q, i, put):
    if c.digest(raw) != q["png"]:
        raise ValueError("Altered photograph")
    policies = list(actors)
    if "joint" in actors:
        policies = (
            ["deferred"]
            if i >= s.SAMPLE
            else (["deferred", "joint"] if i % 2 else ["joint", "deferred"])
        )
    rows = {}
    for key in policies:
        a = actors[key]
        t = s.synchronized(a)
        out = a.ask(raw)
        dt = s.synchronized(a) - t
        assert dt > 0 and ink.visual_hash(out.question.picture()) == q["rgb"]
        rows[key] = dict(**s.physical(out, put), seconds=dt, clocks=out.view.clocks)
    return dict(**q, index=i, order=policies, arms=rows)


def all_requests(reader, folder, questions, source, gpu):
    t = perf_counter()
    actors = {reader.policy: reader}
    if gpu:
        actors["joint"] = r.Reader(
            reader.reader,
            reader.pointer,
            reader.caption,
            reader.book,
            "fit",
            "joint",
            eye=reader.eye,
        )
        assert actors["joint"].about["parameters"] == reader.about["parameters"]
    first = {}
    with ZipFile(source) as z, ZipFile(
        folder / s.FILES[1], "x", allowZip64=True
    ) as archive:
        saved = Store(archive)

        def lines():
            for i, q in enumerate(questions):
                row = run(actors, z.read(q["png"] + ".png"), q, i, saved.put)
                if i == 0:
                    first.update(
                        second_since_start=process_duration(), arms=row["order"]
                    )
                if not i or (i + 1) % 64 == 0:
                    print("served", i + 1, round(perf_counter() - t, 2), flush=True)
                yield row

        c.rows(folder / s.FILES[0], lines())
    return dict(
        cases=len(questions),
        first=first,
        packets=len(saved.seen),
        wall_s=perf_counter() - t,
    )


def main(policy, verification, proof, networks):
    assert policy in {"local", "deferred"}
    gpu = policy != "local"
    t = s.begin(policy, gpu)
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    _, release, model, _, questions, source, b = s.inputs(verification)
    bound = b | dependencies(policy, model, proof, networks)
    dest = s.HOME / policy
    if dest.exists():
        raise FileExistsError(dest)
    boards = [energy([0])] if gpu else []
    with TemporaryDirectory(dir=s.HOME) as work:
        folder = Path(work) / "output"
        folder.mkdir()
        start = perf_counter()
        with r.opened(release["fit"], policy, "fit") as actor:
            restore_s = s.synchronized(actor) - start
            about = actor.about
            footprint = sizes(actor, model, gpu)
            if gpu:
                assert (
                    about["adapter_sha256"] is None
                    and about["revision"] == release["read"]["model"]["revision"]
                )
                boards.append(energy([0]))
            totals = all_requests(actor, folder, questions, source, gpu)
            s.synchronized(actor)
            if gpu:
                boards.append(energy([0]))
                totals.update(
                    device=torch.cuda.get_device_name(),
                    allocated=torch.cuda.max_memory_allocated(),
                    reserved=torch.cuda.max_memory_reserved(),
                )
            else:
                assert not torch.cuda.is_initialized()
        files = {k: c.sha(folder / k) for k in s.FILES}
        c.verify(bound)
        folder.rename(dest)
    s.publish(
        policy,
        t,
        bound,
        verification=verification,
        source=release["source"],
        fit=release["fit"],
        files=files,
        model=about,
        board=boards,
        restore_s=restore_s,
        totals=totals,
        assets=footprint,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
