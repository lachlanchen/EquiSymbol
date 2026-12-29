"""Alignment through the semantic projection the frozen reader actually uses."""

import copy
from hashlib import sha256
import torch
from torch.nn import functional as F
from research.ink_span import optics
from equisymbol import leaf
from . import study as s


def error(p, t, d):
    # Keep reductions in the caller's arithmetic. In deployed training every
    # full projection below uses FP32 even under mixed-precision convolutions.
    diff = p @ d - t
    return diff.square().sum(-1) / d.square().sum(-1).mean()


def pullback(p, t, d):
    """Independent probability- and logit-coordinate derivatives of the mean."""
    raw = ((2 / d.square().sum(-1).mean()) * (p @ d - t)) @ d.T
    raw = raw / (p.numel() // p.shape[-1])
    return raw, p * (raw - (p * raw).sum(-1, keepdim=True))


def load(device):
    original = leaf.restore("cpu", study=True)
    stamp = original.stamp
    model = original.reader.model
    eye = model.optical.eye.eval().requires_grad_(False).to(device)
    d = model.language.directions.detach().float().to(device)
    assert d.shape == (7900, 768) and stamp["coefficients"] == 85836590
    assert torch.isfinite(d).all() and (d.norm(dim=1) > 0).all()
    if device == "cuda":
        eye.trunk.to(memory_format=torch.channels_last)
    learner = copy.deepcopy(eye).requires_grad_(True)
    learner.basis.requires_grad_(False)
    return eye, learner, d, stamp


def probabilities(net, q):
    shape = q.shape[:-1]
    raw = net.score(q.reshape(-1, q.shape[-1])).float()
    return raw.reshape(*shape, raw.shape[-1])


@torch.no_grad()
def teachers(net, bank, batch, amp):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        _, v = net(batch["original"])
    points = v[:, 4::8]
    assert points.shape[:2] == batch["label"].shape
    prob = probabilities(net, points).softmax(-1)
    return prob @ bank


def objective(net, teacher, bank, batch, name, amp=True):
    assert name in s.ARMS
    expected = teachers(teacher, bank, batch, amp)
    if name == "partner":
        expected = expected.roll(-1, 0)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        box, v = net(batch["gray"])
    pos = optics.gather(box, batch["site"]).reshape(-1, 37)
    logits = probabilities(net, optics.gather(v, batch["site"]))
    labels = batch["label"]
    shape_loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
    shift = F.cross_entropy(pos[:, 1:5], batch["shift"].flatten())
    width = F.cross_entropy(pos[:, 5:37], batch["width"].flatten() - 1)
    hit = batch["occupied"]
    occ = (
        F.softplus(torch.where(hit > 0, -box[..., 0], box[..., 0])) * (1 + 3 * hit)
    ).mean()
    extra = error(logits.softmax(-1), expected, bank).mean()
    raw = shape_loss + occ * 4 + 0.45 * shift + 0.35 * width
    loss = raw + (0.0 if name == "labels" else 0.25) * extra
    with torch.no_grad():
        yes = box[..., 0] >= 0
        right = (logits.argmax(-1) == labels).float()
        counts = torch.stack(
            (
                loss,
                raw,
                extra,
                shape_loss,
                occ,
                shift,
                width,
                2 * (yes & (hit > 0)).sum() / (hit.sum() + yes.sum()).clamp_min(1),
                right.mean(),
                right[: len(right) // 2].mean(),
                right[len(right) // 2 :].mean(),
                (pos[:, 1:5].argmax(-1) == batch["shift"].flatten()).float().mean(),
                (batch["erased"] > 0).float().mean(),
                batch["clean"].float().mean(),
                (batch["last"] <= optics.WIDTH).float().mean(),
                ((batch["site"][:, 1:] - batch["site"][:, :-1]) > 0).float().mean(),
            )
        )
    return loss, counts.detach()


def counts(student):
    states = list(student.parameters())
    total = sum(p.numel() for p in states)
    learn = sum(p.numel() for p in states if p.requires_grad)
    assert total == 1287405 and total - learn == 7900 * 96
    return dict(camera=total, trainable=learn, complete=85836590)


def fingerprint(net):
    h = sha256()
    for k, x in sorted(net.state_dict().items()):
        h.update(k.encode())
        h.update(x.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def setup(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.74, 0)


def samples(learner, batch):
    learner.eval()
    with torch.no_grad():
        pos, q = learner(batch["gray"][:4])
        return torch.cat([pos, q.float()], -1).detach().cpu()
