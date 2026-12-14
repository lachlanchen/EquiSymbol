"""Two separable halves of a page model. Only actual 8-bit pictures cross the seam.

A drawing has no required spelling. The optional second half cannot observe the
source, masks, book, latent state or pre-rounding channels. It can also read
a caller-edited sheet without a page model.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image
from safetensors import safe_open
import torch

from .stream_folio import Folio, Glyph
from .stream_picture_check import pack, unpack
from .stream_reading_pixels import coarse, glyph_views
from .stream_scalar import join
from .stream_selection_base import asset, ROOT
from .stream_unlabelled_reader import camera, CAMERA_SHA
from .stream_typebank import embed
from .stream_visual_encoder import (
    Context,
    Paint,
    Names,
    pick,
    Configuration,
    GLYPH,
    MASK,
    TURN,
    PAD,
    INK,
)

ROOT_DOC = Path("evidence/stream-v1/page-encoder")
FILE = Path(".local/stream-v1/page-encoder/pretrain/painter-174592.safetensors")
STUDY = "309137f52350d041257e0eb269d7983722bbdd734cf34b43d2f55dd936189dcb"
PLAN = "8a9b8377a0b8261a0f619c859e00fa86ba610892b3bd4e5a23e1ef8c4c57ba10"
RELEASE = "08c0555724a85fb6fd2777ead5ed69c8c51e89c92ccb45f6d9c495a4214ba070"
WINDOW = 768
MAXIMUM = 4096


def receipt(pin, *, root=ROOT, file=None):
    root = Path(root).resolve()
    report = json.loads(asset(root, ROOT_DOC / "ink-replay.json", pin).read_bytes())
    fit = json.loads(asset(root, ROOT_DOC / "fit.json", report["fit"]).read_bytes())
    test = report["conditions"]
    if not (
        report["method"] == STUDY
        and report["schedule"] == fit["schedule"] == PLAN
        and fit["steps"] == fit["selected"]["step"] == 174592
        and fit["selected"]["file"] == FILE.name
        and fit["camera"] == report["camera"] == CAMERA_SHA
        and report["weights"] == fit["selected"]["weights"]
        and test["eligible"] is True
        and all(test["conditions"].values())
    ):
        raise ValueError("This page model did not pass its original replay")
    return asset(root, FILE if file is None else file, report["weights"]), fit


def load_parts(pin, root, file, device, modules):
    path, meta = receipt(pin, root=root, file=file)
    if Configuration(**meta["configuration"]) != Configuration():
        raise ValueError("Unexpected configuration")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        names = set(f.keys())
        for name, m in modules.items():
            prefix = name + "."
            own = {
                key.removeprefix(prefix): f.get_tensor(key) for key in names if key.startswith(prefix)
            }
            m.load_state_dict(own, strict=True)
            if sum(x.numel() for x in m.parameters()) != meta["sizes"][name]:
                raise ValueError("Parameter count changed")
            m.eval().requires_grad_(False).to(device)
    return meta["selected"]["weights"]


def validate(x, limit):
    ids = tuple(x)
    if any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < limit for i in ids):
        raise ValueError("Use in-range integer cell addresses")
    if len(set(ids)) != len(ids):
        raise ValueError("A cell can be addressed once per request")
    return ids


def read_sheet(blob):
    """Accept exactly a row of complete greyscale stamps from paper or disk."""
    if not isinstance(blob, bytes) or not 0 < len(blob) <= 3 << 20:
        raise ValueError("Bounded PNG bytes required")
    try:
        with Image.open(BytesIO(blob)) as image:
            if (
                image.format != "PNG"
                or image.height != INK
                or image.width % INK
                or image.width // INK > MAXIMUM
                or image.mode != "L"
                or getattr(image, "n_frames", 1) != 1
            ):
                raise ValueError("Expected one horizontal row of 16 by 16 greyscale PNG cells")
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("Invalid stamp file") from error
    return unpack(blob)[0].view(-1, INK, INK)


def page_of(blob):
    return Folio(tuple(Glyph.from_image(Image.fromarray(255 - x)) for x in read_sheet(blob).numpy()))


def as_sheet(cells):
    if not isinstance(cells, Folio) or not 0 < len(cells) <= MAXIMUM:
        raise ValueError("One to 4096 complete stamps required")
    stack = []
    for g in cells.cells:
        if g.width != INK or g.height != INK:
            raise ValueError("Keep 16 by 16 pixel cells")
        rgba = g.pixels()
        if np.any(rgba[:, :, 3] != 255) or np.any(rgba[:, :, :3] != rgba[:, :, 0:1]):
            raise ValueError("Use opaque greyscale ink")
        stack.append(255 - rgba[:, :, 0])
    return pack(torch.from_numpy(np.stack(stack)).view(1, -1, INK * INK))


@dataclass(frozen=True)
class TextView:
    scalar: tuple[int, ...]
    logp: tuple[float, ...]
    image: str

    @property
    def text(self):
        return "".join(chr(u) for u in self.scalar)

    def suggestions(self, minimum=0.0):
        if not 0 <= minimum <= 1:
            raise ValueError("Use an optical threshold between 0 and 1")
        return tuple(
            c if np.exp(p) >= minimum else None for c, p in zip(self.text, self.logp, strict=True)
        )


class Interpreter:
    """Purely local readback. Each stamp maps independently to an optional name."""

    def __init__(self, net, weights=None):
        if net.training:
            raise ValueError("Use a frozen spelling head")
        self.net = net
        self.device = next(net.parameters()).device
        self.weights = weights

    @classmethod
    def load(cls, pin=RELEASE, *, root=ROOT, device="cpu", file=None):
        part = Names()
        weights = load_parts(pin, root, file, device, {"names": part})
        return cls(part, weights)

    @torch.inference_mode()
    def read(self, png):
        images = read_sheet(png).to(self.device)
        indices, scores = self.net.interpret(images)
        if not torch.isfinite(scores).all():
            raise ArithmeticError("Nonfinite readback")
        return TextView(
            tuple(map(join, indices.tolist())), tuple(scores.tolist()), sha256(png).hexdigest()
        )


@dataclass(frozen=True)
class Drawing:
    marks: bytes
    order: tuple[int, ...]
    length: int

    def __post_init__(self):
        if (
            not isinstance(self.order, tuple)
            or not 0 < self.length <= MAXIMUM
            or len(validate(self.order, self.length)) != len(read_sheet(self.marks))
        ):
            raise ValueError("The number of addresses and marks must agree")

    def apply(self, page, override=None):
        """Replace these positions only. Leave even unnamed, full-resolution shapes intact."""
        if not isinstance(page, Folio) or len(page) != self.length:
            raise ValueError("The page length changed")
        artwork = page_of(self.marks if override is None else override)
        if len(artwork) != len(self.order):
            raise ValueError("One image per returned position required")
        result = list(page.strip_labels().cells)
        for i, glyph in zip(self.order, artwork.cells, strict=True):
            result[i] = glyph
        return Folio(tuple(result))


def spans(n):
    """Use 512-site blocks inside 768-cell windows, aligned with the true edges."""
    if not 1 <= n <= MAXIMUM:
        raise ValueError("Use 1 to 4096 source cells")
    if n + 2 <= WINDOW:
        yield 0, n, 0, n + 2
        return
    # Absolute group phase is invariant across windows. Ranges describe the
    # augmented sequence including both real edge positions.
    for a in range(1, n + 1, 512):
        b = min(a + 512, n + 1)
        first = min(max(0, a - 129), ((n + 2 - WINDOW + 3) // 4) * 4)
        end = min(n + 2, first + WINDOW)
        assert first % 4 == 0 and first <= a < b <= end
        yield a - 1, b - 1, first, end


def optical(eye, page, holes):
    # Erasure happens *before* even deduplicating or visiting pixels. Discard
    # labels, guesses and layout fields. Neither source text nor the code table
    # is reachable from the tensor network.
    positions = []
    bank = {}
    visible = []
    for i, g in enumerate(page.cells):
        if i in holes:
            continue
        raw = g.anonymous()
        positions.append((i, bank.setdefault(raw, len(bank))))
        if positions[-1][1] == len(visible):
            visible.append(raw)
    rows = torch.zeros(len(page), 384, dtype=torch.float32)
    if positions:
        measured = []
        for start in range(0, len(visible), 512):
            views = np.stack([glyph_views(g) for g in visible[start : start + 512]])
            detail = embed(eye, views[:, 1].copy())
            pooled = torch.from_numpy(coarse(views[:, 0])).reshape(len(views), -1).float() / 255
            measured.append(torch.cat((detail, pooled), 1).half().float())
        inds, ids = zip(*positions)
        rows[list(inds)] = torch.cat(measured)[list(ids)]
    return rows


class Restorer:
    """Image to image only. No names head or vocabulary is built by load()."""

    def __init__(self, eye, context, canvas, weights=None):
        if any(c.training for c in (eye, context, canvas)):
            raise ValueError("Use frozen modules")
        self.eye, self.context, self.canvas = eye, context, canvas
        self.device = next(context.parameters()).device
        self.weights = weights

    @classmethod
    def load(cls, pin=RELEASE, *, root=ROOT, device="cpu", file=None):
        config = Configuration()
        core, canvas = Context(config), Paint(config)
        weights = load_parts(pin, root, file, device, {"context": core, "canvas": canvas})
        return cls(camera(root=root, device=device), core, canvas, weights)

    @torch.inference_mode()
    def render(self, page, holes, *, sites=None):
        """Withhold all holes simultaneously. Optionally probe other visible positions."""
        if not isinstance(page, Folio) or not 1 <= len(page) <= MAXIMUM:
            raise ValueError("Use a page of 1 to 4096 cells")
        holes = validate(holes, len(page))
        order = holes if sites is None else validate(sites, len(page))
        if not order:
            raise ValueError("Select at least one position to render")
        n = len(page)
        observed = optical(self.eye, page, set(holes)).to(self.device)
        image = torch.zeros(n + 2, 384, device=self.device)
        image[1:-1] = observed
        roles = torch.full((n + 2,), GLYPH, device=self.device, dtype=torch.long)
        roles[[0, -1]] = TURN
        if holes:
            roles[[i + 1 for i in holes]] = MASK
        result = torch.empty(len(order), INK * INK, device=self.device, dtype=torch.uint8)
        count = 0
        for left, right, begin, end in spans(n):
            dest = [j for j, i in enumerate(order) if left <= i < right]
            if not dest:
                continue
            # A single short paragraph always carries the two structural
            # turns. Long windows carry turns only at the true document edges.
            pad = (begin - end) % 4
            pixels = torch.nn.functional.pad(image[begin:end], (0, 0, 0, pad))
            status = torch.nn.functional.pad(roles[begin:end], (0, pad), value=PAD)
            coord = torch.tensor([[order[j] + 1 - begin for j in dest]], device=self.device)
            values = self.context(pixels[None], status[None])
            marks = self.canvas(pick(values, coord))[0]
            if not torch.isfinite(marks).all():
                raise ArithmeticError("Nonfinite image")
            result[dest] = (marks * 255).round().byte()
            count += len(dest)
        if count != len(order):
            raise ArithmeticError("Incomplete output")
        raw = pack(result[None])
        if not torch.equal(read_sheet(raw).flatten(1), result.cpu()):
            raise ArithmeticError("Lossy picture transport")
        return Drawing(raw, order, n)
