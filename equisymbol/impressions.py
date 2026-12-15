"""Train a reusable visual metric directly from tapes of paired impressions.

Columns supply correspondence, not permanent names. Repeated identity columns
must first be merged. The optimizer and auxiliary network are training-only.
"""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from math import isfinite
from pathlib import Path

import numpy as np
from safetensors.torch import save
import torch

from radial.ilm.language import Tape
from radial.ilm.impressions import mask
from radial.ilm.mark_learning import Course, ARMS, square, perturb
from .alphabet import encoder

__all__ = ["Impressions", "Trainer", "ARMS", "square"]


class Impressions:
    """Canonical locations and optional, physically aligned variants.

    Blank columns are skipped, blank variants unavailable. Equal drawings at
    two distinct addresses would train a false negative and are rejected.
    """

    def __init__(self, reference, *variants):
        tapes = (reference,) + variants
        if len(tapes) > 16 or not all(isinstance(x, Tape) and len(x) == len(reference) for x in tapes):
            raise ValueError("Supply one to sixteen aligned glyph tapes")
        entries = []
        offsets = []
        owners = {}
        for i, values in enumerate(zip(*(x.cells for x in tapes), strict=True)):
            samples = tuple(map(mask, values))
            if samples[0] is None:
                if any(x is not None for x in samples):
                    raise ValueError(f"Missing canonical mark in column {i}")
                continue
            distinct = list(dict.fromkeys(x for x in samples if x is not None))
            for x in distinct:
                prev = owners.setdefault(x, i)
                if prev != i:
                    raise ValueError(f"Identical measured mark in columns {prev} and {i}")
            entries.append(tuple(distinct))
            offsets.append(i)
        if len(entries) < 2:
            raise ValueError("Use at least two different visible marks")
        self.addresses = tuple(offsets)
        self.examples = tuple(entries)
        self.counts = tuple(map(len, entries))

    def __len__(self):
        return len(self.examples)

    def _draw(self, n, rng):
        idx = rng.choice(len(self), n, replace=False)
        rows = [self.examples[i] for i in idx]
        targets = [a[0] for a in rows]
        views = [a[int(rng.integers(1, len(a)))] if len(a) > 1 else a[0] for a in rows]
        return tuple(self.addresses[i] for i in idx), np.frombuffer(
            b"".join(targets + views), np.uint8
        ).reshape(2, n, 32, 32)


class Trainer:
    """Stream one mini-batch per call, optionally starting with a local encoder.

    A new trainer resets optimizer, auxiliary weights and random streams.
    snapshot() makes a frozen model. save() writes only the serving state.
    """

    def __init__(self, *, arm="detached", initial=None, rate=1e-4, seed=42, device="cpu"):
        if arm not in ARMS or not isfinite(rate) or not 0 < rate <= 1:
            raise ValueError("Use a named objective and positive finite step size up to one")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("Seed is an integer in [0,2**63)")
        self.device = torch.device(device)
        self.arm = arm
        self.step = 0
        self.rng = np.random.default_rng(seed)
        self.jitter = torch.Generator(device=self.device).manual_seed(seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = Course()
        if initial is not None:
            model.net.load_state_dict(encoder(initial).state_dict())
            model.teacher.load_state_dict(model.net.stem.state_dict())
        self.course = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=rate, weight_decay=0.02
        )

    def update(self, examples, *, batch=None):
        """Use one target and one perturbed observation of each sampled column.

        The optional 'predict' loss returns gradients from the masked branch.
        'detached' lets the predictor learn without changing the encoder.
        'moved' rotates the target examples by one as a negative control.
        """
        if not isinstance(examples, Impressions):
            raise TypeError("Supply paired Impressions")
        n = min(256, len(examples)) if batch is None else batch
        if not isinstance(n, int) or isinstance(n, bool) or not 2 <= n <= min(2048, len(examples)):
            raise ValueError("Use two to 2048 distinct columns available in this batch")
        addresses, raw = examples._draw(n, self.rng)
        clean, view = torch.tensor(raw, dtype=torch.float32, device=self.device).div_(255)
        noisy = perturb(view, self.jitter)
        sites, pixels = square(*torch.randint(3, (2, n), device=self.device, generator=self.jitter))
        self.optimizer.zero_grad(set_to_none=True)
        objective, stats = self.course(self.arm, clean, noisy, sites, pixels)
        if not bool(torch.isfinite(objective)):
            raise ArithmeticError("Nonfinite objective")
        objective.backward()
        for block in (self.course.net, self.course.head):
            torch.nn.utils.clip_grad_norm_(block.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.course.follow()
        self.step += 1
        pair, prediction, accuracy, cosine, centre = stats.tolist()
        return dict(
            step=self.step,
            arm=self.arm,
            positions=addresses,
            alignment=pair,
            prediction=prediction,
            correct_fraction=accuracy,
            mean_cosine=cosine,
            squared_mean_norm=centre,
        )

    def snapshot(self):
        """Clone so later updates cannot change an indexed alphabet."""
        return deepcopy(self.course.net).eval().requires_grad_(False)

    def save(self, path):
        """Write a new safetensors file and return its absolute path and digest."""
        state = {k: t.detach().cpu().contiguous() for k, t in self.course.net.state_dict().items()}
        if not all(torch.isfinite(t).all() for t in state.values()):
            raise ArithmeticError("Nonfinite weights")
        buf = save(state)
        file = Path(path).absolute()
        file.parent.mkdir(exist_ok=True, parents=True)
        with file.open("xb") as f:
            f.write(buf)
        return file, sha256(buf).hexdigest()
