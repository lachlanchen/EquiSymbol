"""One terminal update schedule per receipt component. Omit unknown role labels."""

from __future__ import annotations

from contextlib import contextmanager
import sys

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load

from research.amount_reader import fit, teach as t, strips
from research.detector_transfer import teachers, train as outside
from research.follow_ink import machine
from research import stream_runtime
from . import study as s, contract as l, partial
from .contract import api
from .study import c

PLANS = {
    "detector": fit.Plan(4800, 16, 0.00050),
    "pen": fit.Plan(5200, 192, 0.00050),
    **{k: fit.Plan(4000, 16, 0.00045) for k in api.SYSTEMS},
}


@contextmanager
def device():
    teachers.configure()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with stream_runtime.job(0.93) as job:
        assert job.gpus == (0,)
        yield job
        assert torch.cuda.max_memory_allocated() < 23 << 30


def final(job, first):
    torch.cuda.synchronize()
    last = machine.sample(0)
    return dict(
        energy=[first, last], board_j=machine.consumed(first, last), gpu=job.usage()
    )


def corpus(prepare, device):
    d = l.read("prepare", prepare)
    assert d["admit"]
    images, rows, binds = t.data(s.OLD, device)
    cut = len(rows)
    extra = list(c.consume(l.TARGET, d["labels"]))
    assert cut == 800 and len(extra) == d["rows"] == 466
    x = np.memmap(
        c.check(l.DARK, d["images"]),
        np.uint8,
        "c",
        shape=(len(extra), 1, *s.cord.SHAPE),
    )
    merged = torch.cat((images, torch.from_numpy(x).to(device)), 0)
    return merged, rows + extra, cut, binds


def cloud(eye, images):
    with torch.no_grad():
        return fit.proposals(images, eye.eval())


def cast(net, job):
    return net.to(job.device, memory_format=torch.channels_last)


def model(key, job):
    torch.manual_seed(s.SEED)
    return cast(api.initialize(key).train(), job)


def detector(images, g, labels, cut):
    known = labels.clone()
    # Cross-entropy uses ignore_index=-100 for unobserved detector roles.
    known[cut:] = -100
    step, size, props = fit.point_batches(images, g, known)
    return step, size, dict(props, cord=cut, ignored=len(images) - cut)


def encode(values):
    z = np.zeros((len(values), strips.MAX_LENGTH), np.int64)
    lengths = []
    for i, v in enumerate(values):
        if not 1 <= len(v) <= z.shape[1]:
            raise ValueError("Unexpected length")
        z[i, : len(v)] = [1 + api.ALPHABET.index(k) for k in v]
        lengths.append(len(v))
    return z, np.array(lengths, dtype=np.int64)


def pen(images, rows, g, p):
    real, labels, n = outside.training_strips(images, rows, g, p)
    fake, other = strips.examples(fit.N_PRINT)
    all_labels = labels + other
    X = torch.cat([real, torch.from_numpy(fake).to(images.device)])
    Y, L = [torch.as_tensor(z, device=images.device) for z in encode(all_labels)]

    def step(net, ids):
        x = strips.distort(fit.norm(X.index_select(0, ids)[:, None]))
        target = Y.index_select(0, ids)
        length = L.index_select(0, ids)
        pred = net(x)
        z = F.log_softmax(pred, dim=-1).transpose(0, 1).contiguous()
        loss = F.ctc_loss(
            z, target, torch.full_like(length, pred.shape[1]), length, reduction="none"
        )
        word = loss / length
        mid = len(ids) // 2
        return word.mean(), torch.stack((word[:mid].mean(), word[mid:].mean()))

    return (
        step,
        len(real),
        dict(
            detail_fields=["real_nats_per_symbol", "print_nats_per_symbol"],
            actual=len(real),
            detected=n,
            synthetic=len(fake),
            labels=c.digest(c.orjson.dumps(all_labels)),
            new_marks={k: sum(v.count(k) for v in labels) for k in api.EXTRA},
            generated=c.digest(fake.tobytes()),
        ),
    )


def allocation(key, images, rows, g, labels, cut, p, attr):
    masks, local, cord = partial.support(g, labels, p, rows, cut)
    target = masks[key]
    assert target[:cut].sum(-1).eq(1).all()
    assert masks["set"][:cut].equal(masks["first"][:cut]) and masks["set"][:cut].equal(
        masks["empty"][:cut]
    )

    def step(net, ids):
        crop, coord, hint = fit.neighbours(
            images.index_select(0, ids),
            p.index_select(0, ids),
            attr.index_select(0, ids),
        )
        z, u = net(crop, coord, hint)
        return partial.objective(
            z,
            target.index_select(0, ids),
            u,
            local.index_select(0, ids),
            cord.index_select(0, ids),
        )

    h = masks["set"][cut:, partial.TOTAL].sum(1)
    return (
        step,
        len(images),
        dict(
            detail_fields=["nats_per_role", "local_nats", "hit"],
            mask=c.digest(target.cpu().numpy().tobytes()),
            matches=int((h != 0).sum()),
            multiple=int((h > 1).sum()),
            shared=c.digest(p.cpu().numpy().tobytes() + attr.cpu().numpy().tobytes()),
        ),
    )


def begin(name, prepare, *paths):
    return s.begin(
        name,
        s.R / "train.py",
        s.path("prepare"),
        c.check(s.path("prepare"), prepare),
        *paths,
        *l.bindings(),
        gpu=True,
    )


def main(preflight, key, *prior):
    assert key in l.ORDER and len(prior) == l.ORDER.index(key)
    probe = l.read("preflight", preflight)
    assert probe["verified"] and not l.path(key).exists()
    prepare = probe["prepare"]
    t0, b = begin(key, prepare, s.path("preflight"))
    refs = {}
    for stage, h in zip(l.ORDER, prior, strict=False):
        prev = l.read(stage, h)
        assert prev["preflight"] == preflight
        refs[stage] = prev
        b |= c.pins([s.path(stage), c.check(l.path(stage), prev["weights"])])
    with device() as job:
        first = machine.sample(0)
        images, rows, cut, more = corpus(prepare, job.device)
        g, labels = t.index(rows, images.device)
        net = model(key, job)
        if key == "detector":
            runner = detector(images, g, labels, cut)
        else:
            eye = model("detector", job)
            eye.load_state_dict(
                api.checked(l.path("detector"), refs["detector"]["weights"])
            )
            p, attr = cloud(eye, images)
            if key == "pen":
                runner = pen(images, rows, g, p)
            else:
                runner = allocation(key, images, rows, g, labels, cut, p, attr)
        kind = "independent" if key in api.SYSTEMS else key
        payload, metrics = fit.learn(kind, net, job, *runner, PLANS[key])
        assert metrics["init"] == probe["starts"][key]
        if key in api.SYSTEMS[1:]:
            a = refs["first"]
            for k in ("plan", "init", "draws", "steps", "images", "parameters"):
                assert metrics[k] == a[k]
            for k in ("shared", "matches", "multiple"):
                assert metrics["inputs"][k] == a["inputs"][k]
        state = load(payload)
        net.load_state_dict(state, strict=True)
        if key == "pen":
            assert torch.equal(net.code.cpu(), api.m.simplex(len(api.ALPHABET) + 1))
        cost = final(job, first)
    h = c.install(l.path(key), lambda f: f.write(payload))
    assert h == c.digest(payload)
    s.finish(
        key,
        t0,
        b | more,
        split=l.SPLIT,
        preflight=preflight,
        prepare=prepare,
        weights=h,
        parents=list(prior),
        size=len(payload),
        seed=s.cord.SEED,
        torch=str(torch.__version__),
        **cost,
        **metrics,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
