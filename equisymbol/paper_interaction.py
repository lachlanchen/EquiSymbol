"""Score the visual interaction relative to the same passage without its direct matches."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load
from . import article, paper_index, paper_routes

DIRECT_NAMES = (
    "bm25",
    "coverage",
    "weighted",
    "frequency",
    "best",
    "density",
    "distinct",
    "pairs",
    "pairs_idf",
    "triples",
    "triples_idf",
    "sequence",
    "coordination",
    "nearby",
    "first",
    "novelty",
)
DIRECT = tuple(paper_index.NAMES.index(x) for x in DIRECT_NAMES)
if len(paper_index.NAMES) != 40 or DIRECT != (*range(15), 39):
    raise RuntimeError("Passage feature definitions changed")
ARMS = ("match", "link", "erase", "plain", "length", "bm25")


def contextual(x):
    """Remove the direct cross terms without perturbing neighbors or the query."""
    if x.shape[-1] != 40:
        raise ValueError("Expected all 40 observations")
    null = x.clone()
    null[..., :15] = 0
    null[..., 39] = 0
    return null


class Interaction(paper_routes.Predictor):
    """Use shared weights and identical nonlocal features on both passes."""

    def __init__(self):
        super().__init__(False)

    def forward(self, pair, query, field):
        # Keep the shapes identical. Stacking the two blocks puts identical
        # rows under different kernels near a vector tail on some CPUs.
        erased = contextual(pair)
        actual = self.local(pair * self.scale)
        control = self.local(erased * self.scale)
        fixed = (pair == erased).all(dim=-1)
        score = (actual - control).squeeze(-1).masked_fill(fixed, 0.0)
        return score, None, None


def restore(path, pin):
    blob = Path(path).read_bytes()
    if sha256(blob).hexdigest() != pin:
        raise ValueError("Incompatible interaction head")
    model = Interaction()
    model.load_state_dict(load(blob), strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Damaged interaction head")
    return model.eval().requires_grad_(False)


def all_scores(original, fit, index, features):
    """The six preregistered treatments. The same masks and breaks apply to all."""
    pair = features[0]
    if pair.ndim != 2 or pair.shape != (len(index.sources), 40):
        raise ValueError("Inconsistent segment order")
    with torch.inference_mode():
        x = torch.from_numpy(pair).unsqueeze(0)
        y = contextual(x)
        baseline = article.classify(original, *features)
        no_links = original.local(y * original.scale)[0, :, 0].numpy()
        plain = fit.local(x * fit.scale)[0, :, 0].numpy()
        difference = article.classify(fit, *features)
    mass = np.asarray(
        [max(1, len(r.visual)) if r is not None else 1 for r in index.sources],
        dtype=np.float64,
    )
    scores = dict(
        match=baseline,
        link=difference,
        erase=np.where(np.any(pair[:, DIRECT] != 0, axis=1), baseline - no_links, 0.0),
        plain=plain,
        length=baseline.astype(np.float64) + np.log(mass),
        bm25=pair[:, 0].copy(),
    )
    if any(not np.isfinite(x).all() for x in scores.values()):
        raise ArithmeticError("Nonfinite relevance")
    return scores


def ranked(paper, query, fit):
    """Use the fitted rule for the ordinary immutable visible article."""
    from .printed_paper import Search

    index = paper.index
    scores = article.classify(fit, *index.features(query))
    return Search(paper, query, index.choose(scores, k=len(paper.addresses)), "link")
