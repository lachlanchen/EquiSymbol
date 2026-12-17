"""Restore a five-block page reader, without its target network or its auxiliary heads."""

import json
import torch
from safetensors.torch import load_file

from .page_first import Reader
from .phrase_runs import Lexicon
from .phrase_system import System as PhraseSystem, verified, load_part, language


class System(PhraseSystem):
    @classmethod
    @torch.inference_mode()
    def assemble(
        cls, arm, *, phrases, reader, pen, projection, vision, table, device="cpu", capture=False
    ):
        lexicon = json.loads(verified(*phrases).read_bytes())
        trie = Lexicon(lexicon["keys"], lexicon["scores"])
        if arm not in ("joint", "page", "predict"):
            raise ValueError("Unknown page reader variant")
        net = Reader(len(trie.scores), joint=arm == "joint")
        load_part(net, load_file(str(verified(*reader))))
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

    @classmethod
    def load(cls, manifest, checksum, *, device="cpu", capture=False):
        """Verify the complete inference package before allocating the reader."""
        from radial.stream_unlabelled_reader import CAMERA, CAMERA_SHA

        path = verified(manifest, checksum)
        saved = json.loads(path.read_bytes())
        if saved["format"] != "equisymbol.page_first.v1" or saved["eye"] != CAMERA_SHA:
            raise ValueError("Incorrect manifest or pen camera")
        verified(CAMERA, CAMERA_SHA)
        table = saved["files"]
        if set(table) != {"phrases", "reader", "pen", "projection", "vision", "table"}:
            raise ValueError("Incomplete phrase system")
        parts = {}
        for k, info in table.items():
            file = path.parent / info["path"]
            if file.stat().st_size != info["bytes"]:
                raise ValueError("Incorrect asset size")
            parts[k] = (file, info["sha256"])
        for k, info in saved["alphabet"].items():
            file = verified(k, info["sha256"])
            if file.stat().st_size != info["bytes"]:
                raise ValueError("Incorrect printed glyph table")
        result = cls.assemble(saved["arm"], **parts, device=device, capture=capture)
        if result.inventory()["parameters"] != saved["parameters"]:
            raise ValueError("Incompatible reader size")
        return result
