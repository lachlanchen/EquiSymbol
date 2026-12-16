"""Compile the camera references once. Share every underlying fitted weight file."""

from __future__ import annotations
import gc
import os
import sys
from time import perf_counter
import torch
from safetensors.torch import save_file

from equisymbol.scan import ScanReader
from equisymbol import scan_plane as p, visual_features as f
from radial.stream_unlabelled_reader import CAMERA_SHA
from research.glyph_law.inputs import bounds
from research.stream_legend import read, write, sha
from research.stream_runtime import job
from research.train_stream_glance import signature
from . import selector as s, optics as o, archives as a, enroll as e, larger

ARMS = ("spatial", "flat")
OUT = a.PUBLIC / "bundles.json"
K = a.PRIVATE / "directions.safetensors"
FILES = (
    "research/document_reading/release.py",
    "research/document_reading/selector.py",
    "research/document_reading/optics.py",
    "equisymbol/scan.py",
    "equisymbol/visual_features.py",
    "equisymbol/scan_reader.py",
    "equisymbol/scan_plane.py",
    "equisymbol/scan_intervals.py",
    "equisymbol/scan_vision.py",
    "equisymbol/scan_pixels.py",
    "equisymbol/context_reader.py",
    "radial/stream_unlabelled_reader.py",
    "radial/stream_attention_transfer.py",
    "radial/stream_typebank.py",
    "radial/stream_folio.py",
    "radial/stream_field.py",
    "radial/stream_selection_input.py",
    "radial/stream_image_pointer.py",
    "radial/stream_visual_quotation.py",
    "radial/stream_visual_encoder.py",
    "radial/stream_reading_pixels.py",
    "radial/ilm/paper.py",
)


def header(arm):
    if arm not in ARMS:
        raise ValueError("Trained scan model only")
    return a.PRIVATE / (arm + ".json")


def identity(originals, detector, camera, parent, flat, spatial):
    if not __debug__ or not all((originals, detector, camera, parent, flat, spatial)):
        raise ValueError("Need all trained weights")
    fields = {}
    for role, pin in zip(
        ("locate", "read", "flat", "spatial"), (detector, camera, flat, spatial), strict=True
    ):
        meta, path = o.paths(role) if role in ("locate", "read") else s.path(role)
        if sha(meta) != pin:
            raise ValueError("Invalid model " + role)
        record = read(meta)
        if sha(path) != record["weights"] or record["bytes"] != path.stat().st_size:
            raise ValueError("Wrong data " + role)
        fields[role] = dict(
            pin=pin, weights=record["weights"], bytes=record["bytes"], final=record["final"]
        )
    if sha(s.prior.paths("interaction")[0]) != parent or sha(e.PUBLIC) != originals:
        raise ValueError("Wrong original model or panel")
    r = [read(s.path(arm)[0]) for arm in ARMS]
    ref = read(e.PUBLIC)["binding"]
    training = s.authenticated(r[0]["trial"])
    if (
        r[0]["trial"] != r[1]["trial"]
        or r[0]["order"] != r[1]["order"]
        or r[0]["steps"] != r[1]["steps"]
        or training["binding"]["parent"] != parent
    ):
        raise ValueError("Unmatched training")
    for role in ("locate", "read"):
        if read(o.paths(role)[0])["binding"]["projection"] != ref["train_pages"]:
            raise ValueError("Wrong training archive")
    align = read(s.s.OUT)["binding"]["alignment"]
    from . import align as prior

    if sha(prior.OUT) != align:
        raise ValueError("Scan training source changed")
    earlier = read(prior.OUT)
    if earlier["binding"]["locate"] != detector or earlier["binding"]["camera"] != camera:
        raise ValueError("Camera changed")
    return dict(
        pins=[originals, detector, camera, parent, flat, spatial],
        files=fields,
        protocol=e.RULE,
        eye=CAMERA_SHA,
        code={k: sha(k) for k in FILES},
        torch=str(torch.__version__),
        alphabet=p.signature(p.atlas()),
    )


def check(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Unknown scan release")
    out = read(OUT)
    b = out["binding"]
    if not out["complete"] or b != identity(*b["pins"]) or out["directions"] != sha(K):
        raise ValueError("Fitted assets changed")
    for arm in ARMS:
        if sha(header(arm)) != out["models"][arm]["sha256"]:
            raise ValueError("Private release changed")
    return out


def compile_all(device, b):
    _, detect, read_pin, parent, *_ = b["pins"]
    detector, _ = o.restore("locate", detect, device)
    line, data = o.restore("read", read_pin, device)
    original, reader = s.replay("original", parent, device)
    space = f.Space.build(reader)
    keys, bank, glyphs = o.chosen(reader, space)
    keys = keys.detach().clone().contiguous()
    if (
        o.digest(keys) != data["camera"]["active"]
        or o.digest(bank) != data["camera"]["bank"]
        or p.signature(glyphs) != b["alphabet"]
    ):
        raise ValueError("Original Joint visual directions cannot be recovered from the source reader")
    del space, bank
    save_file({"ink": keys.cpu()}, str(K))
    models = {}

    def attached(arm):
        net, prior = s.replay(arm, b["files"][arm]["pin"], device)
        if signature(net) != b["files"][arm]["final"]:
            raise ValueError("Compilation state")
        return ScanReader(net, prior.eye, detector, line, keys)

    for arm in ARMS:
        trained = attached(arm)
        inventory = trained.inventory()
        if inventory["parameters"] != 17067273:
            raise ValueError(inventory)
        files = {name + ".safetensors": b["files"][name]["weights"] for name in ("locate", "read", arm)}
        files[K.name] = sha(K)
        payload = dict(
            format="scan-reader/1",
            arm=arm,
            eye=b["eye"],
            alphabet=b["alphabet"],
            files=files,
            inventory=inventory,
        )
        write(header(arm), payload)
        digest = sha(header(arm))
        model = ScanReader.load(header(arm), digest, device=device)
        for name in ("net", "camera", "detector"):
            if signature(getattr(trained, name)) != signature(getattr(model, name)):
                raise ValueError("Weight replay")
        if (
            not torch.equal(model.initial, trained.initial)
            or not torch.equal(model.directions, trained.directions)
            or signature(model.context.eye) != signature(trained.context.eye)
        ):
            raise ValueError("Compilation changed optical frame")
        models[arm] = dict(
            sha256=digest,
            inventory=inventory,
            weights=files,
            bytes=sum((a.PRIVATE / item).stat().st_size for item in files) + header(arm).stat().st_size,
            shared_eye=b["eye"],
            directions=o.digest(keys),
            observations=o.digest(model.initial),
        )
        del model, trained
        gc.collect()
    return models


def main(*pins):
    os.umask(0o077)
    bounds(20, True)
    start = perf_counter()
    if any(path.exists() for path in (K, OUT, *map(header, ARMS))):
        raise FileExistsError("Already compiled")
    b = identity(*pins)
    with job(0.84) as run:
        if run.world != 1:
            raise ValueError("One card only")
        models = compile_all(run.device, b)
        write(
            OUT,
            dict(binding=b, models=models, complete=True, directions=sha(K), cost=larger.guard(start)),
        )
        check(sha(OUT))
        print("terminal", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
