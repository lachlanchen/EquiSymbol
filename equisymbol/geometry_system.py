"""One trained visual reader. The stored layer addresses determine the depth."""

from __future__ import annotations
import json

import torch
from safetensors.torch import load_file

from .evidence_reader import EvidenceReader
from .phrase_runs import Lexicon
from .phrase_system import System as PhraseSystem, verified, language, load_part


def reconstruct(count, weights):
    """Accept only the complete four- or twelve-block deployment state."""
    indices = {int(k.split(".", 2)[1]) for k in weights if k.startswith("layers.")}
    if indices != set(range(len(indices))) or len(indices) not in (4, 12):
        raise ValueError("Incomplete block sequence")
    # load_part validates every tensor, including integer assignments. An
    # extra training layer or a nonfinite parameter invalidates the file.
    return load_part(EvidenceReader(count, depth=len(indices)), weights)


class System(PhraseSystem):
    """Keep the same sealed inventory, physical alphabet and writing interface."""

    @classmethod
    @torch.inference_mode()
    def assemble(cls, *, phrases, reader, pen, projection, vision, table, device="cpu", capture=False):
        lexicon = json.loads(verified(*phrases).read_bytes())
        trie = Lexicon(lexicon["keys"], lexicon["scores"])
        net = reconstruct(len(trie.scores), load_file(str(verified(*reader))))
        device = torch.device(device)
        layer, cache, front = language(pen, projection, vision, table, device)
        result = cls(
            net.to(device),
            layer=layer,
            cache=cache,
            projection=front,
            lexicon=trie,
            hashes=lexicon["hashes"],
            capture=capture,
        )
        result.inventory()
        return result
