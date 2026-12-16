"""A compact bidirectional-page writer with the same visible program as Shared."""

from dataclasses import asdict, replace
from pathlib import Path
import json

from safetensors.torch import load_file
import torch

from . import surfaces as model
from ..stream_visible_reply import Configuration, Page, Writer

SETTINGS = Configuration(
    page=Page(channels=40, depth=6, hidden=384, heads=5),
    depth=5,
    width=160,
    heads=5,
    hidden=384,
    pointer=64,
)
PARAMETERS = 4107678
PEN = 193440
ARMS = ("solo", "guided")
PROTOCOL = "d066efd9590e468aaf2e9d5fe482b9615c955d599aa82a203a3070dfe963ee23"
TEACHER = "ed3c2ff3d74d79f7c1ca8f5e99b514ad7b0921dd761453efe66e6eb9b808369f"
WEIGHTS = "ed99201b0c30a76536f7b10c378ff2d981467f48b66d77a95b66b6f35e0702e6"


def new_writer(bank):
    return Writer(SETTINGS, canvas=model.glyph_law.Shared(bank))


def _receipt(arm, release, root):
    if arm not in ARMS:
        raise ValueError("Choose solo or guided")
    card = json.loads(
        model.asset(root, model.PUBLIC / "student" / arm / "fit.json", release).read_bytes()
    )
    if (
        card["arm"] != arm
        or card["parent"] != TEACHER
        or card["inherited"] != WEIGHTS
        or card["protocol"] != PROTOCOL
        or card["architecture"] != asdict(SETTINGS)
        or card["inventory"] != model.BANK
        or card["updates"] != 165707
        or card["requests"] != 34164584
        or card["active"] != 2004016578
        or card["draws"] != card["checked_pixels"]
        or not 0 < card["draws"] <= card["active"]
        or card["guided"] != (arm == "guided")
        or card["variant"]["parameters"] != PARAMETERS
        or card["variant"]["paint"] != PEN
    ):
        raise ValueError("Incomplete or mismatched small writer")
    return card


class SmallPen(model.SurfacePen):
    """Restore only the trained small model, frozen camera and drawing assets."""

    def __init__(self, arm, release, *, root=model.ROOT, device="cpu", file=None):
        self.root = root = Path(root).resolve(strict=True)
        self.mode, self.device = arm, device
        self.card = _receipt(arm, release, root)
        where = model.LOCAL / "student" / arm / "writer.safetensors" if file is None else file
        path = model.asset(root, where, self.card["weights"])
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            net = new_writer(model.stream_whole_ink.read_pictures(model.BANK, root=root))
            camera = model.redraw.native.visual.camera(root=root, device=device)
        net.load_state_dict(load_file(str(path)), strict=True)
        if net.sizes()["total"] != PARAMETERS or sum(p.numel() for p in camera.parameters()) != 908352:
            raise ValueError("Unexpected small writer or camera parameter count")
        self.writer = model.redraw.native.Writer(camera, net.eval().requires_grad_(False).to(device))

    def write(self, question, source=None, **kwargs):
        reply = super().write(question, source, **kwargs)
        return replace(
            reply,
            trace=dict(
                reply.trace,
                parent=WEIGHTS,
                original=model.redraw.WEIGHTS,
                guided=self.mode == "guided",
                teacher_loaded=False,
            ),
        )
