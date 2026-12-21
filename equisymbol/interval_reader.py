"""A multiscale visual reader for short quotations.

Connect the pretrained embedding codes to the certified optical trie. A
query can be typed or supplied as marks. Source pages may be unsegmented.
"""

from __future__ import annotations
import json
from types import SimpleNamespace
from safetensors.torch import load_file
import torch
from torch import nn
from . import phrase_system as base, interval_fibres as cuts, run_prior as rp
from .phrase_runs import Lexicon
from . import interval_numerics as strict

# State and law are deliberately independent. Crosses change a single normalizer.
LAWS = {
    "conserve": ("conserve", 0),
    "flat": ("flat", 1),
    "remove": ("conserve", 1),
    "add": ("flat", 0),
    "prior": (None, None),
}


class Readout(nn.Module):
    extra = ()  # no auxiliary training layers on this reader

    def __init__(self, prior, branch, law):
        super().__init__()
        if law not in (0, 1, None) or (branch is None) != (law is None):
            raise ValueError(
                "Expected a trained branch and its law or the frozen prior"
            )
        self.prior = prior
        self.refine = branch
        self.law = law

    @property
    def book(self):
        # The shared optical execution contract inspects the number of rows.
        return SimpleNamespace(codes=self.prior.book.weight)

    def inventory(self):
        return dict(floating=sum(p.numel() for p in self.parameters()), assignments=0)

    def forward(self, field):
        with torch.autocast("cuda", enabled=False):
            observation = self.prior(field.words)
            geometry = cuts.bands(field)
            if self.law is None:
                # Tie-breaking support is confined to the leading run pair(s).
                return cuts.frozen(observation.raw, geometry)
        if field.words.is_cuda:
            with strict.scores():
                return self.refine(field, geometry, observation)[self.law]
        return self.refine(field, geometry, observation)[self.law]


def assemble(
    *,
    phrases,
    pen,
    projection,
    vision,
    table,
    weights,
    assignment,
    law,
    device="cpu",
    capture=False,
):
    """All file arguments except assignment are (path, sha256). Use None for weights in prior mode."""
    from radial.stream_unlabelled_reader import CAMERA, CAMERA_SHA

    base.verified(CAMERA, CAMERA_SHA)
    if (weights is None) != (law is None):
        raise ValueError("Missing or extra refiner")
    entries = json.loads(base.verified(*phrases).read_bytes())
    trie = Lexicon(entries["keys"], entries["scores"])
    if len(trie.scores) != rp.V:
        raise ValueError("Wrong number of visual runs")
    dtype = torch.device(device)
    if dtype.type == "cuda":
        strict.prepare()
    prior = rp.Prior.load(assignment, device=dtype)
    refiner = None
    if weights is not None:
        state = load_file(str(base.verified(*weights)))
        refiner = base.load_part(cuts.CutReader(), state).to(dtype)
    predictor = Readout(prior, refiner, law).eval().requires_grad_(False)
    layer, cache, front = base.language(pen, projection, vision, table, dtype)
    system = base.System(
        predictor,
        layer=layer,
        cache=cache,
        projection=front,
        lexicon=trie,
        hashes=entries["hashes"],
        capture=capture,
    )
    system.inventory()
    return system


@torch.inference_mode()
def load(reference, weights, assignment, *, law=0, device="cpu", capture=False):
    """Open the unchanged physical camera parts of a previous reader with one chosen law.

    The previous language layers are never opened. Before interpreting the
    frozen rule's tie score, note that it measures neither calibration nor
    the probability of a correct quotation.
    """
    header = base.verified(*reference)
    spec = json.loads(header.read_bytes())
    for file, v in spec["alphabet"].items():
        if base.verified(file, v["sha256"]).stat().st_size != v["bytes"]:
            raise ValueError("Wrong physical alphabet")
    shared = {
        k: (header.parent / v["path"], v["sha256"])
        for k, v in spec["files"].items()
        if k != "reader"
    }
    if set(shared) != {"phrases", "pen", "projection", "vision", "table"}:
        raise ValueError("Missing camera component")
    return assemble(
        **shared,
        weights=weights,
        assignment=assignment,
        law=law,
        device=device,
        capture=capture,
    )
