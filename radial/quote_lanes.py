"""Read a complete page once or integrate predictions over four group alignments."""

import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from .stream_selection_base import ROOT, asset
from .stream_glance_reader import Reader, Selector
from .stream_passage_pointer import decisions
from .stream_unlabelled_reader import ink_output
from .stream_lanes import reader

CARDS = Path("evidence/stream-v1/page-encoder/glance")


class Integrated(Reader):
    """One optical pass with shared weights and four executions. Thread-independent lanes."""

    def __init__(self, net, *, fit=None, compiled=None):
        super().__init__(net, fit=fit, compiled=compiled)
        import copy

        # Share all parameter and buffer storage across independent executors.
        storage = {id(t): t for t in [*net.parameters(), *net.buffers()]}
        layers = []
        for r in range(4):
            layer = copy.deepcopy(net, storage.copy())
            layer.field.origin = r
            layers.append(layer)
        self.executors = tuple(layers)

    @torch.inference_mode()
    def choose(self, pairs, view, *, record=None):
        if view.page.sizes.tolist() != [[len(q), len(p)] for q, p in pairs]:
            raise ValueError("Wrong visual measurements")
        scores = torch.stack([m(view.page, view.bank) for m in self.executors], 0)
        # Sort to keep operand order independent of the chosen starting phase.
        logps = scores.double().log_softmax(-1).sort(dim=0).values
        score = logps.logsumexp(0) - 1.3862943611198906
        if record is not None:
            record(view, score)
        return [ink_output(p, d) for (_, p), d in zip(pairs, decisions(score, view.page), strict=True)]


def load(arm, fit, *, pooled=False, root=ROOT, device="cpu", weights=None, compiled=None):
    if arm not in ("lanes", "more"):
        raise ValueError("Need lanes or more")
    root = Path(root).resolve()
    path = CARDS / ("lanes/fit.json" if arm == "lanes" else "parallel/more.json")
    meta = json.loads(asset(root, path, fit).read_bytes())
    if meta["arm"] != arm or meta["steps"] != meta["total"] or meta["parameters"] != 381666:
        raise ValueError("Incompatible fit")
    model = reader() if pooled else Selector("shift")
    source = asset(root, weights or meta["file"], meta["weights"])
    model.load_state_dict(load_file(str(source)), strict=True)
    return (Integrated if pooled else Reader)(
        model.eval().to(device).requires_grad_(False), fit=fit, compiled=compiled
    )
