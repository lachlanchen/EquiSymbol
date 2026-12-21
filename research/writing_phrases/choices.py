"""Give the same reader ten printed choices, only after a verified free release."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
import torch
from . import frozen, free as e, study as s
from .free import c, g, p, machine, job, held

ROOT = s.W / "offered"


def image_ids(terms, alphabet, f):
    lookup = {g.stamp(ch, f).digest: i for i, ch in enumerate(alphabet.tolist()) if i}
    if len(lookup) != len(alphabet) - 1:
        raise ValueError("Ambiguous physical mapping")
    cache = {}

    def code(ch):
        if ch not in cache:
            img = g.stamp(ch, f)
            v = lookup.setdefault(img.digest, len(lookup) + 1)
            if v < len(alphabet) and img != g.stamp(alphabet[v], f):
                raise ValueError("Bad alias")
            cache[ch] = v
        return cache[ch]

    values = [tuple(code(a) for a in phrase) for phrase in terms.ravel().tolist()]
    return np.asarray(values, dtype=np.int32).reshape(*terms.shape, 4)


def archive_options(data, alphabet, f, book):
    items = image_ids(data["phrases"], alphabet, f)
    if not (np.where(items < s.V, items, 0) == data["y"][f]).all():
        raise ValueError("Different alphabet")
    slots = np.asarray(
        [book.index.get(tuple(x), -1) for x in items.reshape(-1, 4).tolist()], np.int32
    )
    return items, slots.reshape(items.shape[:2])


def choice(scores):
    """First column wins every tie, including the all-zero case."""
    if (
        scores.ndim != 3
        or scores.shape[-1] != 10
        or np.isnan(scores).any()
        or np.isposinf(scores).any()
        or scores.max() > 1e-10
    ):
        raise ValueError("Invalid log probabilities")
    return scores.argmax(-1).astype(np.uint8)


def stats(scores):
    high = scores.max(-1, keepdims=True)
    return {
        arm: dict(
            all_zero=int(np.isneginf(high[:, j, :]).sum()),
            tied=int(((scores[:, j, :] == high[:, j, :]).sum(-1) > 1).sum()),
        )
        for j, arm in enumerate(p.METHODS)
    }


@torch.inference_mode()
def score(net, book, fields, items, slots, step=e.BATCH):
    eye = net.eye(book)

    def upload(a):
        return torch.as_tensor(a, dtype=torch.long, device=book.device)

    x = upload(fields)
    y = upload(items)
    groups = upload(slots)
    values = []
    marks = []
    weights = []
    for i in range(0, len(fields), step):
        take = slice(i, i + step)
        d = p.posterior(net(x[take], book, eye), book)
        r = p.options(d, y[take], groups[take], book.classes)
        values.append(torch.stack([r[k] for k in p.METHODS], 1))
        proposed = p.top(d, book)
        marks.append(torch.stack([proposed[k] for k in p.METHODS], dim=1))
        weights.append(d.weight)
    return tuple(torch.cat(v, 0).cpu().numpy() for v in (values, marks, weights))


def ordered_rows(data):
    return np.repeat(np.arange(len(data["sizes"])), data["sizes"])


def packet(folder, net, book, data, alphabet, split, f):
    label = e.name(split, f)
    baseline = frozen.read(label)
    start = machine.now()
    ids, slots = archive_options(data, alphabet, f, book)
    expand = ordered_rows(data)
    before = machine.now()
    scores, predicted, weight = score(
        net, book, data["x"][f], ids[expand], slots[expand]
    )
    after = machine.now()
    assert np.array_equal(
        predicted, baseline["marks"][:, : len(p.METHODS)]
    ) and np.array_equal(weight, baseline["weight"])
    index = choice(scores)
    pictures = data["address_" + s.FACES[f]][expand[:, None], index]
    path = folder / label
    np.savez(path, scores=scores, index=index, pictures=pictures, ids=ids, slots=slots)
    return (
        label,
        c.sha(path),
        dict(
            read_s=after - before,
            total_s=machine.now() - start,
            n=len(index),
            freely_repeated=int(np.prod(predicted.shape[:2])),
            coverage=int((slots >= 0).sum()),
            options=int(slots.size),
            scores=stats(scores),
        ),
    )


def main(pin):
    t = s.begin("choices", True)
    _, b, _, fit, _, bank, bundle = frozen.admit(pin)
    if ROOT.exists():
        raise FileExistsError(ROOT)
    b |= s.bind(s.D / "choices.py")
    files = {}
    checks = {}
    with TemporaryDirectory(dir=s.W) as where, job(0.94) as owner:
        assert owner.gpus == (0,)
        e.precision()
        net, _, books = e.models(fit, bundle, owner.device)
        folder = Path(where) / "publication"
        folder.mkdir()
        for split in s.SPLITS:
            data = held.dataset(bank, split)
            for f, book in enumerate(books):
                name, key, stamp = packet(
                    folder, net, book, data, bundle["alphabet" + str(f)], split, f
                )
                files[name] = key
                checks[name] = stamp
                print(name, stamp, flush=True)
        gpu = owner.usage()
        folder.rename(ROOT)
    s.finish(
        "choices",
        t,
        b,
        frozen=pin,
        files=files,
        metrics=checks,
        gpu=gpu,
        methods=p.METHODS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
