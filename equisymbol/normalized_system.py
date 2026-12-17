"""Physical image interface for the narrow twelve-stage reader."""

from __future__ import annotations
import json

import torch
from safetensors.torch import load_file

from .normalized_reader import Reader
from .phrase_runs import Lexicon
from .phrase_system import System as PhraseSystem, verified, language, load_part


class System(PhraseSystem):
    """Keep the same sealed inventory, physical alphabet and writing interface."""

    @classmethod
    @torch.inference_mode()
    def assemble(cls, *, phrases, reader, pen, projection, vision, table, device="cpu", capture=False):
        lexicon = json.loads(verified(*phrases).read_bytes())
        trie = Lexicon(lexicon["keys"], lexicon["scores"])
        net = load_part(Reader(len(trie.scores)), load_file(str(verified(*reader))))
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
