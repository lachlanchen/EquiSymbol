"""One learned choice of alphabet per pictured question.

No tokenization of the user's words or inspection of the requested page.
The session lock also protects the hook on the shared decoder.
"""

from hashlib import sha256
from pathlib import Path
from math import log, sqrt

import numpy as np
import torch
from PIL import ImageStat
from safetensors.numpy import load as unpack
from . import ink, network, prompt, session

ACTIONS = ("write", "quote", "compose")
BASIS = np.array(
    [[2 / sqrt(6), 0], [-1 / sqrt(6), 1 / sqrt(2)], [-1 / sqrt(6), -1 / sqrt(2)]]
)
PATH = Path(".local/stream-v1/answer-choice/head.safetensors")
WIDTH = 2048


def normalized(rows):
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or not np.isfinite(rows).all():
        raise ValueError("Expected finite rows of activations")
    n = np.linalg.norm(rows, axis=1, keepdims=True)
    if np.any(n <= 0) or not np.isfinite(n).all():
        raise ValueError("Empty visual feature")
    return rows / n


def contrasts(rows, head):
    return (normalized(rows) @ head[:-1] + head[-1]) @ BASIS.T


def make(proc, pic, plane=None):
    if plane is None:
        plane = prompt.Plane.prepare(proc, pic, prompt.ASK)
    ids = prompt.script(proc.tokenizer, prompt.roles(None, False, True), [plane.length])
    return prompt.Prompt(ids, (plane,))


def geometry(pic, request):
    stats = ImageStat.Stat(pic.convert("L"))
    w, h = pic.size
    return [
        log(w),
        log(h),
        log(request.planes[0].length),
        log(w / h),
        1.0 - stats.mean[0] / 255.0,
        stats.stddev[0] / 255.0,
    ]


@torch.inference_mode()
def extract(model, requests):
    with model.lock:
        params, lengths, _ = prompt.batch(
            model.trunk, requests, device=model.trunk.device
        )
        hidden = network.encode(model.trunk, params)
        h = hidden[
            torch.arange(len(requests), device=hidden.device),
            torch.tensor(lengths, device=hidden.device) - 1,
        ]
        if h.shape != (len(requests), WIDTH):
            raise ValueError("Unexpected activation size")
        return h.float().cpu().numpy()


class Choice:
    """The scores are ridge contrasts. They are not posterior probabilities."""

    def __init__(self, head, checksum):
        if (
            head.shape != (WIDTH + 1, 2)
            or not np.isfinite(head).all()
            or head.dtype != np.float64
        ):
            raise ValueError("Wrong decision map")
        self.head = head
        self.checksum = checksum

    @classmethod
    def load(cls, expected, path=PATH):
        raw = Path(path).read_bytes()
        digest = sha256(raw).hexdigest()
        if digest != expected:
            raise ValueError("Answer alphabet weights do not match")
        ((name, head),) = unpack(raw).items()
        if name != "choice":
            raise ValueError("Unknown weights")
        return cls(head, digest)

    def select(self, model, value):
        with model.lock, torch.inference_mode():
            view = session.show(model.proc, model.detector, value, prompt.ASK)
            req = make(model.proc, view.picture, view.plane)
            z = extract(model, [req])
        scores = contrasts(z, self.head)[0]
        return dict(
            action=ACTIONS[int(scores.argmax())],
            scores=dict(zip(ACTIONS, scores.tolist(), strict=True)),
            image=ink.visual_hash(view.picture),
            head=self.checksum,
        )
