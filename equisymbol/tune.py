"""Fine-tune a Shared visual writer. The supplied camera and starting model stay fixed."""

from __future__ import annotations
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from copy import deepcopy
from tempfile import TemporaryDirectory
from math import isfinite
import json

import torch
from safetensors.torch import save_file, load_file

from radial import stream_written_page as native, stream_visible_reply as net
from radial import glyph_law as law
from radial.ilm.checkpoint import _checked
from .lessons import VisualLoss
from .horizon import Horizon


def _signature(path):
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _identity(module):
    """Bind the actual tensors, including nonpersistent buffers such as the alphabet."""
    h = sha256()
    for name, p in (*module.named_parameters(), *module.named_buffers()):
        h.update(json.dumps([name, str(p.dtype), list(p.shape)], separators=(",", ":")).encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _writer(p):
    if isinstance(p, native.Writer):
        return p
    return p.writer.writer


def _finite(state):
    if any(v.is_floating_point() and not v.isfinite().all() for v in state.values()):
        raise ValueError("Nonfinite checkpoint")


class Workshop:
    """Continue learning on private examples, without altering the parent.

    Scope 'actions' adapts the action, drawing and interval projections.
    'decoder' also trains the entire causal network. 'all' includes the
    page reader. The camera never changes. For a positive forecast weight
    use the original model as a stop-gradient teacher. Only the visual
    model is required to write a reply after training.
    """

    @torch.inference_mode(False)
    def __init__(
        self, pipe, *, scope="actions", rate=1.0e-4, forecast=0.0, horizon=8, mode="ahead", seed=42
    ):
        parent = _writer(pipe)
        if (
            not isinstance(parent, native.Writer)
            or type(parent.model) is not net.Writer
            or type(parent.model.paint) is not law.Shared
            or parent.model.training
            or parent.camera.training
        ):
            raise TypeError("Supply an ordinary Shared writer in evaluation mode")
        if scope not in ("actions", "decoder", "all") or (scope == "actions" and forecast):
            raise ValueError("Use actions, decoder or all. Forecasts need decoder or all.")
        if not (0 < rate <= 1 and isfinite(forecast) and forecast >= 0 and mode in Horizon.modes):
            raise ValueError("Invalid learning rate, forecast weight or mode")
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or not 0 <= seed < 2**63
            or isinstance(horizon, bool)
            or not isinstance(horizon, int)
            or not 0 < horizon <= parent.model.cfg.groups
        ):
            raise ValueError("Invalid seed or forecast distance")
        self.options = dict(
            scope=scope, rate=rate, forecast=forecast, horizon=horizon, mode=mode, seed=seed
        )
        self.parent = parent
        self.original = dict(model=_identity(parent.model), camera=_identity(parent.camera))
        model = deepcopy(parent.model).eval().requires_grad_(False)
        self.writer = native.Writer(parent.camera, model)
        self.loss = VisualLoss(self.writer)
        for name, p in model.named_parameters():
            root = name.split(".")[0]
            enable = (
                scope == "all"
                or (scope == "decoder" and root not in ("page", "format", "marker"))
                or root in ("paint", "stroke", "choose", "slots", "start", "end", "length")
            )
            p.requires_grad_(enable)
        self.trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
        self.parameters = sum(v.numel() for v in self.trainable.values())
        self.head = None
        self.teacher = None
        self._student = tuple(self.trainable.values())
        if forecast:
            self.teacher = parent.model
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                self.head = Horizon(model.cfg.width, horizon=horizon).to(parent.device)
            self.trainable.update({f"forecast.{k}": v for k, v in self.head.named_parameters()})
        self.opt = torch.optim.AdamW(
            self.trainable.values(), lr=rate, betas=(0.9, 0.95), weight_decay=0.01, foreach=False
        )
        self.updates = 0
        self.actions = 0

    def objective(self, lessons):
        """Expose the decomposed differentiable objective for custom loops."""
        return self.loss(lessons, teacher=self.teacher, predictor=self.head, mode=self.options["mode"])

    @torch.inference_mode(False)
    @torch.enable_grad()
    def step(self, lessons):
        self.opt.zero_grad(set_to_none=True)
        terms = self.objective(lessons)
        loss = (terms.nll + self.options["forecast"] * terms.direction) / terms.actions
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite objective")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self._student, 1.0, error_if_nonfinite=True)
        if self.head is not None:
            torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.updates += 1
        self.actions += terms.actions
        return dict(
            update=self.updates,
            actions=terms.actions,
            marks=terms.marks,
            intervals=terms.intervals,
            occurrences=terms.occurrences,
            forecast_sites=terms.forecasts,
            forecast_distance=terms.direction.item(),
            nats=terms.nll.item(),
            objective=loss.item(),
            gradient=norm.item(),
        )

    def save(self, folder):
        """Write inference weights and separable, data-free training state. Return manifest hash."""
        dest = Path(folder)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if self.original != dict(
            model=_identity(self.parent.model), camera=_identity(self.parent.camera)
        ):
            raise RuntimeError("Starting writer or camera changed")
        netstate = self.writer.model.state_dict()
        tensors = {}
        for key, p in self.trainable.items():
            for kind, v in self.opt.state.get(p, {}).items():
                tensors[f"{kind}.{key}"] = v
        if self.head is not None:
            tensors.update({"predictor." + k: p for k, p in self.head.state_dict().items()})
        _finite(netstate)
        _finite(tensors)
        with TemporaryDirectory(dir=dest.parent, prefix=".lesson-") as tmp:
            root = Path(tmp) / "checkpoint"
            root.mkdir()
            save_file(netstate, str(root / "writer.safetensors"))
            save_file(tensors, str(root / "course.safetensors"))
            info = dict(
                format="visual-lessons/1",
                base=self.original,
                options=self.options,
                updates=self.updates,
                actions=self.actions,
                trainable=self.parameters,
                architecture=asdict(self.writer.model.cfg),
                torch=str(torch.__version__),
                files={n: _signature(root / n) for n in ("writer.safetensors", "course.safetensors")},
            )
            p = root / "manifest.json"
            p.write_text(json.dumps(info, sort_keys=True, indent=2, allow_nan=False) + "\n")
            digest = _signature(p)
            root.rename(dest)
        return digest

    @classmethod
    def resume(cls, pipe, folder, digest):
        """Require the same starting model and camera, then restore AdamW and any predictor."""
        root = Path(folder)
        meta = json.loads(_checked(root / "manifest.json", digest).read_bytes())
        if meta["format"] != "visual-lessons/1" or meta["torch"] != str(torch.__version__):
            raise ValueError("Unsupported course version")
        course = cls(pipe, **meta["options"])
        if (
            meta["base"] != course.original
            or meta["architecture"] != asdict(course.writer.model.cfg)
            or meta["trainable"] != course.parameters
        ):
            raise ValueError("A different writer or camera started this course")

        def read(name):
            state = load_file(str(_checked(root / name, meta["files"][name])))
            _finite(state)
            return state

        course.writer.model.load_state_dict(read("writer.safetensors"), strict=True)
        state = read("course.safetensors")
        if course.head is not None:
            course.head.load_state_dict(
                {k: state.pop("predictor." + k) for k in course.head.state_dict()}, strict=True
            )
        for k, p in course.trainable.items():
            if "step." + k not in state:
                continue
            entry = course.opt.state[p]
            entry["step"] = state.pop("step." + k)
            if entry["step"].numel() != 1 or not 1 <= entry["step"].item() <= meta["updates"]:
                raise ValueError("Unexpected optimizer cursor")
            for field in ("exp_avg", "exp_avg_sq"):
                value = state.pop(field + "." + k)
                if value.dtype != p.dtype or value.shape != p.shape:
                    raise ValueError("Optimizer moment shape or dtype")
                entry[field] = value.to(p.device)
        if state or meta["actions"] < meta["updates"] or meta["updates"] < 0:
            raise ValueError("Inconsistent course record")
        course.updates, course.actions = meta["updates"], meta["actions"]
        return course
