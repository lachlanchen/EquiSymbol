"""Pinned, offline PARSeq comparison. The external model is never a writer."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import string
import sys
import unicodedata
import numpy as np
from PIL import Image
import torch

ROOT = Path.home() / ".cache/equisymbol/ocr-pair"
SOURCE = "https://github.com/baudm/parseq"
REV = "1902db043c029a7e03a3818c616c06600af574be"
URL = "https://github.com/baudm/parseq/releases/download/v1.0.0/parseq-bb5792a6.pt"
WEIGHT = "parseq-bb5792a6.pt"
SHA = "bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00"
FILES = {
    "data/utils.py": "75b5e7e66b20d490e4aa00ca0d2dbbc415d693312a803f06e36c269ccd6226c8",
    "models/utils.py": "2c6ac08edeeb8585ca78f7d8c655ee9b2c68589f96e240c2f0b36907eb13e747",
    "models/parseq/model.py": "27420f5b51887fd8763e4902019beb4d09303c82fde2a959e3e21dc84bad791b",
    "models/parseq/modules.py": "923dad8df6aa1e379a12794866c96f1133d82fd09ca856c8e3dbfdcf03421680",
    **{
        k + "__init__.py": sha256(b"").hexdigest()
        for k in ("", "data/", "models/", "models/parseq/")
    },
}
CHARS = string.digits + string.ascii_letters + string.punctuation
MAX_LEN = 25


def clean(s):
    return " ".join(unicodedata.normalize("NFKC", s).split())


def normal(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def cases(s):
    text = clean(s)
    words = (text, text.casefold(), text.upper(), text.title())
    return tuple(
        x
        for x in dict.fromkeys(words)
        if 0 < len(x) <= MAX_LEN and set(x) <= set(CHARS)
    )


def crop(photo, boxes):
    return np.stack(
        [
            np.asarray(
                photo.crop(tuple(box))
                .convert("RGB")
                .resize((128, 32), Image.Resampling.BICUBIC)
            )
            for box in boxes
        ]
    )


def pixels(rgb, device):
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[1:] != (32, 128, 3):
        raise ValueError("Expected original PARSeq input")
    x = torch.as_tensor(rgb, device=device)
    return x.permute(0, 3, 1, 2).contiguous().float().div_(255).sub_(0.5).div_(0.5)


def check(root):
    home = Path(root) / "parseq"
    for key, digest in {
        **{"parseq/strhub/" + f: h for f, h in FILES.items()},
        WEIGHT: SHA,
    }.items():
        if sha256((Path(root) / key).read_bytes()).hexdigest() != digest:
            raise ValueError("Incorrect PARSeq source or weights")
    return home


def sources(root):
    home = check(root).resolve()
    if home not in [Path(x).resolve() for x in sys.path]:
        sys.path.insert(0, str(home))
    if (home.parent / "packages/timm").is_dir():
        sys.path.insert(0, str(home.parent / "packages"))
    import timm

    if timm.__version__ != "0.9.16":
        raise RuntimeError("Use the reference requirement timm==0.9.16")
    import strhub

    if Path(strhub.__file__).resolve() != home / "strhub/__init__.py":
        raise RuntimeError("Different strhub installation in process")
    from strhub.data.utils import Tokenizer
    from strhub.models.parseq.model import PARSeq

    for key in FILES:
        path = key[:-3].replace("/", ".")
        tag = ("strhub." + path).removesuffix(".__init__")
        if Path(sys.modules[tag].__file__).resolve() != home / "strhub" / key:
            raise RuntimeError("Mixed PARSeq sources")
    return Tokenizer, PARSeq


class Reference:
    def __init__(self, net, tokenizer, device):
        self.net = net
        self.tokenizer = tokenizer
        self.device = device

    @classmethod
    def load(cls, device="cpu", root=ROOT):
        Tokenizer, PARSeq = sources(root)
        t = Tokenizer(CHARS)
        assert len(t) == 97 and t.eos_id == 0
        net = PARSeq(
            num_tokens=len(t),
            max_label_length=25,
            img_size=(32, 128),
            patch_size=(4, 8),
            embed_dim=384,
            enc_num_heads=6,
            enc_mlp_ratio=4,
            enc_depth=12,
            dec_num_heads=12,
            dec_mlp_ratio=4,
            dec_depth=1,
            decode_ar=True,
            refine_iters=1,
            dropout=0.1,
        )
        data = torch.load(Path(root) / WEIGHT, map_location="cpu", weights_only=True)
        net.load_state_dict(data, strict=True)
        if not all(x.isfinite().all().item() for x in net.parameters()):
            raise ValueError("Nonfinite external network")
        return cls(net.eval().requires_grad_(False).to(device), t, torch.device(device))

    @torch.inference_mode()
    def greedy(self, rgb):
        x = pixels(rgb, self.device)
        scores = self.net(self.tokenizer, x)
        arg = scores.float().softmax(-1).argmax(-1).cpu().tolist()
        out = []
        for steps in arg:
            n = steps.index(0) if 0 in steps else len(steps)
            out.append(
                dict(text="".join(CHARS[k - 1] for k in steps[:n]), end=n < len(steps))
            )
        return out

    def steps(self, memory, name):
        n = len(memory)
        ids = self.tokenizer.encode([name], device=self.device)
        width = len(name) + 1
        mask = torch.ones(width, width, dtype=torch.bool, device=self.device).triu_(1)
        logits = self.net.head(
            self.net.decode(
                ids[:, :-1].expand(n, -1), memory, tgt_mask=mask, tgt_query_mask=mask
            )
        )
        logp = logits.double().log_softmax(-1)
        return logp.gather(-1, ids[:, 1:].expand(n, -1).unsqueeze(-1)).squeeze(-1)

    @torch.inference_mode()
    def force(self, rgb, names):
        if not names:
            return np.zeros(len(rgb), dtype=np.float64)
        if len(set(names)) != len(names):
            raise ValueError("Case aliases")
        z = self.net.encode(pixels(rgb, self.device))
        paths = torch.stack([self.steps(z, name).sum(-1) for name in names], dim=0)
        return torch.logsumexp(paths, dim=0).cpu().numpy()

    def sites(self, photo, boxes, names):
        if not names:
            return np.zeros(len(boxes), np.float64)
        return self.force(crop(photo, boxes), names)
