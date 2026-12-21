"""Four free predictions and an unchanged optical baseline, without loading a menu."""

from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from zipfile import ZipFile
import sys
import numpy as np
import torch
from PIL import Image
from radial.stream_folio import Glyph, Folio
from research.idiom_paths import material as held
from research.follow_ink import machine
from research.stream_runtime import job
from equisymbol.visual_dialogue import gap_decision as g
from . import study as s, train
from .study import c
from .train import p, load_file

BATCH = 256
ROOT = s.W / "free"
ARMS = (*p.METHODS, "original")


def name(split, f):
    return split + "-" + s.FACES[f] + ".npz"


def study(pin):
    fit, b = s.load("fit", pin)
    meta, b2 = s.material(fit["material"])
    h, b3 = s.old.read("material", meta["held"])
    if fit["discarded"] or fit["plan"]["epochs"] != train.EPOCHS:
        raise ValueError("Need the terminal weights")
    c.check(train.WEIGHTS, fit["weights"])
    bundle = train.inventory(meta)
    assert len(bundle["names"]) == meta["phrases"]
    return fit, b | b2 | b3 | s.bind(s.D / "free.py"), meta, h, bundle


def field(bank, split):
    if split not in s.SPLITS:
        raise ValueError(split)
    key = split + ".npz"
    with np.load(
        c.check(held.FIELDS / key, bank["files"][key]), allow_pickle=False
    ) as z:
        x = z["x"].astype(np.int32)
    assert x.shape == (2, held.EXPECTED[split][1], 64) and not x[:, :, 30:34].any()
    if x.min() < 0 or x.max() > s.V:
        raise ValueError("Out of range observation")
    return x


def precision():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def models(fit, bundle, device):
    net = p.Writer(len(bundle["names"]))
    net.load_state_dict(load_file(train.WEIGHTS))
    assert (
        train.fingerprint(net) == fit["learned"]
        and net.inventory() == fit["parameters"]
    )
    prior = p.GapReader()
    prior.load_state_dict(load_file(s.old.WEIGHTS / "meaning.safetensors"))
    assert fit["learned"] != fit["initial"]
    assert train.fingerprint(prior) != train.fingerprint(net.reader)
    return (
        net.eval().to(device),
        prior.eval().to(device),
        train.make_books(bundle, device),
    )


def prior_baseline(output):
    scores = output.double()
    picks = scores.argmax(-1)
    best = scores.topk(2, dim=-1).values
    return picks, (best[..., 0] - best[..., 1]).amin(-1)


def unpack(net, prior, book, eyes, prior_eye, field):
    z = net(field, book, eyes)
    d = p.posterior(z, book)
    proposed = p.top(d, book)
    lead = p.margins(d, book, proposed)
    proposed["original"], lead["original"] = prior_baseline(
        p.prior(prior, field, prior_eye, book.classes)
    )
    picks = torch.stack([proposed[k] for k in ARMS], dim=1)
    margins = torch.stack([lead[k] for k in ARMS], dim=1)
    return z, d, (picks, margins, d.weight.contiguous())


def summarize(parts):
    marks, gaps, weight = parts
    n = len(marks)
    if (
        marks.shape != (n, len(ARMS), 4)
        or gaps.shape != marks.shape[:2]
        or weight.shape != (n,)
    ):
        raise ValueError("Answer shape")
    assert gaps.min() >= 0 and np.isfinite(gaps).all() and np.isfinite(weight).all()
    return dict(
        ties={k: int(v) for k, v in zip(ARMS, (gaps == 0).sum(0), strict=True)},
        open_prior=float(np.mean(np.exp(-np.logaddexp(0.0, weight)))),
        n=n,
    )


@torch.inference_mode()
def predict(net, prior, book, x, block=BATCH):
    eye = net.eye(book)
    before = prior.look(book.pixels)
    data = torch.as_tensor(x, device=book.device, dtype=torch.long)
    accum = []
    shape = sha256()
    for i in range(0, len(data), block):
        _, _, group = unpack(net, prior, book, eye, before, data[i : i + block])
        accum.append(group)
    answer = [torch.cat(z).cpu().numpy() for z in zip(*accum, strict=True)]
    summary = summarize(answer)
    marks, gaps, weight = answer
    assert marks.min() >= 0 and marks.max() < len(book.pixels)
    for item in answer:
        shape.update(item.tobytes())
    return dict(marks=marks.astype("<u2"), gaps=gaps, weight=weight), summary | dict(
        before_serialization=shape.hexdigest()
    )


# The unresolved outcome has a dedicated empty cell. This is not the ink of any lexical character.
NONE = Glyph.from_image(Image.new("L", (1, 1), 255)).anonymous()


def render(codes, marks, z):
    if codes.ndim != 3 or codes.shape[-1] != 4 or codes.max() >= len(marks):
        raise ValueError("Bad strip")
    known = {}
    index = []
    for row in codes.reshape(-1, 4).tolist():
        t = tuple(row)
        if t not in known:
            ink = Folio(tuple(marks[j] for j in t))
            raw = ink.framed(4)
            h = c.digest(raw)
            if h + ".png" not in z.NameToInfo:
                z.writestr(h + ".png", raw)
            known[t] = h
        index.append(known[t])
    return np.array(index, dtype="S64").reshape(codes.shape[:2])


def paint(codes, alphabet, f, z):
    letters = [NONE] + [g.stamp(ch, f) for ch in alphabet[1:]]
    pixels = render(codes, letters, z)
    return dict(
        pixels=pixels,
        spelling=np.asarray(
            ["".join(line) for line in alphabet[codes].reshape(-1, 4).tolist()],
            dtype="U4",
        ).reshape(pixels.shape),
    )


def main(pin):
    start = s.begin("free", True)
    fit, b, _, bank, bundle = study(pin)
    if ROOT.exists():
        raise FileExistsError(ROOT)
    costs = {}
    with TemporaryDirectory(dir=s.W) as w, job(0.94) as owner:
        assert owner.gpus == (0,)
        target = Path(w) / "release"
        target.mkdir()
        precision()
        models_start = machine.now()
        net, prior, books = models(fit, bundle, owner.device)
        restore = machine.now() - models_start
        with ZipFile(target / "ink.zip", "x") as z:
            for split in s.SPLITS:
                fields = field(bank, split)
                for f, book in enumerate(books):
                    label = name(split, f)
                    started = machine.now()
                    record, checks = predict(net, prior, book, fields[f])
                    read = machine.now() - started
                    written = paint(record["marks"], bundle["alphabet" + str(f)], f, z)
                    np.savez(target / label, **record, **written)
                    costs[label] = checks | dict(
                        read_s=read, total_s=machine.now() - started
                    )
                    print(label, costs[label], flush=True)
            count = len(z.namelist())
        done = owner.usage()
        files = {d.name: c.sha(d) for d in target.iterdir()}
        target.rename(ROOT)
    s.finish(
        "free",
        start,
        b,
        fit=pin,
        arms=ARMS,
        gpu=done,
        measured=costs,
        restore_s=restore,
        files=files,
        members=count,
        stored=sum(d.stat().st_size for d in ROOT.iterdir()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
