"""Construct a finished reading network without loading its ancestors.

The case-sensitive path map describes only inference assets. A caller supplies
a trusted digest independently of the map. No training or validation set is
loaded. The latent spelling proposal stays distinct from the original ink.
"""

from __future__ import annotations
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from radial.stream_unlabelled_reader import CAMERA, CAMERA_SHA

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "EquiSymbol/DirectReader/1"
PARTS = {"phrases", "projection", "table", "state", "line", "glyph"} | {
    f"word{i}" for i in range(8)
}
SUPPORTED = {"english": "motion", "cited": "words"}


def digest(path):
    value = sha256()
    with path.open("rb") as fd:
        for block in iter(lambda: fd.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def location(raw):
    if not isinstance(raw, str):
        raise ValueError("Require a named file")
    name = Path(raw)
    if (
        name.is_absolute()
        or ".." in name.parts
        or name.as_posix() != raw
        or not name.name
    ):
        raise ValueError("Expected a project-relative asset path")
    return ROOT / name


def read(path, *, pin):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Unexpected reader manifest")
    item = json.loads(raw)
    role = item.get("network")
    if (
        item.get("format") != FORMAT
        or role not in SUPPORTED
        or item.get("arm") != SUPPORTED[role]
    ):
        raise ValueError("This model has no direct constructor")
    if set(item["parts"]) != PARTS or len(set(item["parts"].values())) != len(PARTS):
        raise ValueError("Incomplete reader")
    files = item["files"]
    for key, p in item["parts"].items():
        if p not in files:
            raise ValueError("Missing asset " + key)
    if (
        item["parts"]["glyph"] != CAMERA.as_posix()
        or files[CAMERA.as_posix()]["sha256"] != CAMERA_SHA
    ):
        raise ValueError("Incompatible optical encoder")
    for name, entry in files.items():
        p = location(name)
        if p.stat().st_size != entry["bytes"] or digest(p) != entry["sha256"]:
            raise ValueError("Incorrect reader asset " + p.name)
    return item


def _load(item):
    import torch
    from torch import nn
    from safetensors.torch import load_file
    from radial.ilm.tokens import lexicon
    from radial.stream_unlabelled_reader import camera
    from . import turn_reader, visual_cache, visual_features
    from .evidence_reader import EvidenceReader
    from .page_reflow import Continuous
    from .phrase_runs import Lexicon
    from .phrase_system import load_part
    from .pipeline import Pipeline
    from .vision import VisualInput

    files = item["files"]

    def path(k):
        return location(item["parts"][k])

    def pin(k):
        return files[item["parts"][k]]["sha256"]

    device = torch.device("cpu")
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        groups = json.loads(path("phrases").read_bytes())
        dictionary = Lexicon(groups["keys"], groups["scores"])
        # The whole trunk, including its original word grouping, is stored
        # in the last state. No need to restore the body it was trained from.
        net = turn_reader.law.Network(EvidenceReader(len(dictionary.scores), depth=12))
        load_part(net, load_file(str(path("state"))))
        projection = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
        )
        load_part(projection, load_file(str(path("projection"))), "encoder.optical.")
        cache = visual_cache.Table.restore(
            visual_cache.references(), path("table").read_bytes(), pin("table")
        )
        view = SimpleNamespace(
            device=device,
            layer=SimpleNamespace(encoder=SimpleNamespace(optical=projection)),
        )
        space = cache.space(view)
        lens = camera(device=device)
        reader = visual_features.FeatureReader(
            load_part(visual_features.Camera(), load_file(str(path("line")))),
            space,
            pin("line"),
        )
        eye = VisualInput(device=device, reader=reader, match=False)
        # Input-only use of the vision pipeline. The question and page lookups
        # access the same glyph camera as the pen, without a spelling decoder.
        optical = SimpleNamespace(writer=SimpleNamespace(camera=lens))
        source = Pipeline(layer=eye, writer=optical, correction=None, device=device)
        field = Continuous(
            net.base,
            layer=source,
            cache=cache,
            projection=projection,
            lexicon=dictionary,
            hashes=groups["hashes"],
            capture=False,
        )
        field.restore_spaces = True
        field.extra = ()
        field.attention = turn_reader.Run(net, dictionary, False)
        words = []
        for i in range(turn_reader.law.WORDS):
            row = turn_reader.Carrier.receive(lexicon(), path(f"word{i}").read_bytes())
            if row.corrections or not 1 <= len(row.ink) <= turn_reader.BAND:
                raise ValueError("Corrupt bank entry")
            words.append(row.ink)
        return turn_reader.Reader(field, item["arm"], words)


def load(path, *, pin, reader=None):
    item = read(path, pin=pin)
    if reader is not None and item["reader"] != reader:
        raise ValueError("That model is from another release")
    return _load(item)
