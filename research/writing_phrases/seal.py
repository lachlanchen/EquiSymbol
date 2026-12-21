"""Reconstruct each option's physical support, probability, decision and return pixels."""

from zipfile import ZipFile
import sys
import numpy as np
from research.idiom_paths import assess as old
from . import choices as opt, study as s, frozen, free as e
from .free import held, g, c, p


def complete(pin, prior):
    release, b = s.load("choices", pin)
    if release["methods"] != list(p.METHODS):
        raise ValueError("Changed policy")
    frozen.contents(opt.ROOT, release["files"], frozen.paths())
    _, other, _, fit, meta, bank, bundle = frozen.admit(release["frozen"])
    if not other.items() <= b.items():
        raise ValueError("Broken order")
    # Earlier choice study must have closed its independent assessment too.
    service, h = s.old.read("service", prior)
    audit, v = s.old.read("recount", service["recount"])
    first, z = s.old.read("assess", audit["assessment"])
    check, sign = old.admit(first["seal"])
    if check != bank or sign[str(s.old.path("material"))] != meta["held"]:
        raise ValueError("Inconsistent former trial")
    return (
        b | h | v | z | sign | s.bind(s.D / "seal.py"),
        release,
        (bank, bundle, fit, first),
    )


def read(file):
    with np.load(opt.ROOT / file, allow_pickle=False) as z:
        return dict(z)


def validate(log, answers, support, slot, weights):
    """Independent log-add-exp calculation. Repeat the first-column convention."""
    n = len(answers)
    assert log.dtype == np.float64 and log.shape == (n, 4, 10) and weights.shape == (n,)
    assert (
        np.isfinite(weights).all() and not np.isnan(log).any() and (log <= 1e-10).all()
    )
    assert answers.shape == (n, 4) and 0 <= answers.min() and answers.max() < 10
    finite = np.stack((support, slot, slot, support | slot), axis=1)
    if not np.array_equal(finite, np.isfinite(log)):
        raise ValueError("Off-support candidate was scored")
    expected = np.logaddexp(
        log[:, 0] - np.logaddexp(0.0, weights[:, None]),
        log[:, 2] - np.logaddexp(0.0, -weights[:, None]),
    )
    active = np.isfinite(expected)
    delta = float(abs(expected[active] - log[:, 3][active]).max(initial=0.0))
    if delta > 1e-10:
        raise ValueError("Probability factorization")
    idx = np.arange(n)[:, None]
    arm = np.arange(4)[None, :]
    best = log[idx, arm, answers]
    if (log > best[:, :, None]).any() or (
        (log == best[:, :, None]) & (np.arange(10) < answers[:, :, None])
    ).any():
        raise ValueError("Nonmaximal choice or broken tie")
    return delta


def address(obj, bundle, sheet, f):
    labels = bundle["alphabet" + str(f)]
    digits = {g.stamp(ch, f).digest: j for j, ch in enumerate(labels) if j}
    assert len(digits) == len(labels) - 1
    book = {}
    for word in bundle["phrases" + str(f)].tolist():
        book.setdefault(tuple(word), len(book))
    tables = obj["ids"]
    assert tables.shape == sheet["y"][f].shape
    slots = []
    rest = {}
    for chars, phrase in zip(
        tables.reshape(-1, 4).tolist(), sheet["phrases"].ravel().tolist(), strict=True
    ):
        for j, ch in zip(chars, phrase, strict=True):
            mark = g.stamp(ch, f).digest
            if j < len(labels):
                assert digits.get(mark) == j
            else:
                assert mark not in digits and rest.setdefault(mark, j) == j
        slots.append(book.get(tuple(chars), -1))
    assert len(set(rest.values())) == len(rest)
    assert np.array_equal(np.array(slots).reshape(tables.shape[:2]), obj["slots"])
    return len(rest)


def panel(release, bank, bundle, split, f):
    file = e.name(split, f)
    sheet = held.dataset(bank, split)
    obj = read(file)
    ledger = frozen.read(file)
    n = len(sheet["ids"])
    assert len(ledger["marks"]) == n == len(obj["index"])
    unknown = address(obj, bundle, sheet, f)
    present = ((sheet["y"][f] > 0) & (sheet["y"][f] < s.V)).all(-1)
    multiple = sheet["sizes"]
    exp = np.repeat(present, multiple, axis=0)
    retained = np.repeat(obj["slots"] >= 0, multiple, axis=0)
    delta = validate(obj["scores"], obj["index"], exp, retained, ledger["weight"])
    mark = sheet["address_" + s.FACES[f]]
    visible = np.take_along_axis(
        np.repeat(mark, multiple, axis=0), obj["index"].astype(np.int64), axis=1
    )
    assert np.array_equal(obj["pictures"], visible)
    with ZipFile(held.FIELDS / (s.FACES[f] + ".zip")) as z:
        for k in set(visible.ravel().tolist()):
            raw = z.read(k.decode() + ".png")
            assert c.digest(raw) == k.decode()
    summaries = opt.stats(obj["scores"])
    assert release["metrics"][file]["scores"] == summaries
    return dict(
        returned=int(visible.size),
        decisions=int(visible.size),
        probabilities=int(obj["scores"].size),
        mixture_drift=delta,
        novel_shapes=unknown,
        choices=c.digest(visible.tobytes()),
    )


def admit(pin):
    seal, b = s.load("seal", pin)
    base, _, data = complete(seal["choices"], seal["prior"])
    if (
        not base.items() <= b.items()
        or set(seal["panels"]) != frozen.paths()
        or seal["decisions"] != 405720
    ):
        raise ValueError("Incomplete output verification")
    return seal, b, data


def main(pin, prior):
    start = s.begin("seal")
    bound, release, (bank, bundle, _, _) = complete(pin, prior)
    panels = {
        e.name(split, f): panel(release, bank, bundle, split, f)
        for split in s.SPLITS
        for f in range(2)
    }
    decisions = sum(a["decisions"] for a in panels.values())
    assert decisions == 50715 * 8
    complete(pin, prior)
    s.finish(
        "seal",
        start,
        bound,
        choices=pin,
        prior=prior,
        panels=panels,
        decisions=decisions,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
