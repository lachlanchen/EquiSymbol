"""Verify all offered actions and traces before permitting a reference read."""

import sys
import numpy as np
from zipfile import ZipFile
from research.writing_phrases import frozen as archive, seal as before
from . import free as e, frozen, study as s, choices
from .free import prior, c


def source(pin):
    rec, b = s.read("choices", pin)
    if rec["arms"] != list(e.ARMS):
        raise ValueError("Different answers")
    archive.contents(choices.ROOT, rec["files"], archive.paths())
    expected, *data = frozen.admit(rec["frozen"])
    if not expected.items() <= b.items():
        raise ValueError("Missing previous receipt")
    return b | s.bind(s.R / "seal.py", s.previous.D / "seal.py"), data


def read(label):
    with np.load(choices.ROOT / label, allow_pickle=False) as sheet:
        return dict(sheet)


def confirm(scores, index, present, retained, weight):
    n = len(scores)
    assert scores.shape == (n, len(e.ARMS), 10) and index.shape == (n, len(e.ARMS))
    drift = before.validate(scores[:, :4], index[:, :4], present, retained, weight)
    assert not np.isnan(scores).any() and (scores <= 1e-10).all()
    assert np.equal(np.isfinite(scores[:, 4:]), retained[:, None, :]).all()
    if not np.array_equal(scores.argmax(2), index):
        raise ValueError("Altered maximizer")
    return drift


def geometry(details, log):
    """Check both laws on all in-bank options, without knowing the gold option."""
    out = {}
    for view, (model, i) in enumerate((("updated", (4, 5, 2)), ("old", (7, 8, 6)))):
        a, b, r = (log[:, j] for j in i)
        active = np.isfinite(r)
        observed = r[active] - (a[active] + b[active]) * 0.5
        error = np.abs(
            observed - np.broadcast_to(details[:, view, 0, None], active.shape)[active]
        )
        if (
            error
            > np.broadcast_to(details[:, view, 2, None], active.shape)[active] + 1e-10
        ).any():
            raise ValueError("Incorrect pooled law")
        out[model] = dict(
            members=int(active.sum()), max_error=float(error.max(initial=0))
        )
    return out


def check(bank, bundle, split, f):
    name = prior.name(split, f)
    sheet = prior.held.dataset(bank, split)
    row = read(name)
    issued = frozen.read(name)
    novel = before.address(row, bundle, sheet, f)
    group = choices.old.ordered_rows(sheet)
    visible = ((sheet["y"][f] > 0) & (sheet["y"][f] < s.previous.V)).all(-1)[group]
    supported = row["slots"][group] >= 0
    values = row["scores"]
    idx = row["index"]
    drift = confirm(values, idx, visible, supported, issued["weight"])
    info = geometry(issued["diagnostic"], values)
    old = before.read(name)
    if not np.array_equal(values[:, 7], old["scores"][:, 2]) or not np.array_equal(
        old["index"][:, 2], idx[:, 7]
    ):
        raise ValueError("Different baseline scores")
    pixels = sheet["address_" + s.FACES[f]][group[:, None], idx]
    assert np.array_equal(row["pictures"], pixels)
    with ZipFile(prior.held.FIELDS / (s.FACES[f] + ".zip")) as z:
        for key in np.unique(pixels):
            digest = key.decode()
            if c.digest(z.read(digest + ".png")) != digest:
                raise ValueError("Original issue changed")
    return dict(
        n=len(idx),
        decisions=idx.size,
        novel_shapes=novel,
        mixture_error=drift,
        book=info,
        returned=c.digest(pixels.tobytes()),
        scores=values.size,
    )


def control(pin, old):
    if old != s.FORMER_SEAL:
        raise ValueError("Wrong earlier decision")
    b, (fits, bank, bundle) = source(pin)
    prior_seal, other, (earlier, _, fit, auth) = before.admit(old)
    if (
        prior_seal["choices"] != s.FORMER_CHOICES
        or fit["weights"] != fits[1]["weights"]
        or earlier != bank
    ):
        raise ValueError("Different earlier study")
    return b | other, (fits, bank, bundle, auth)


def admit(pin):
    seal, b = s.read("seal", pin)
    prior_bindings, all_data = control(seal["choices"], seal["archive"])
    if (
        not prior_bindings.items() <= b.items()
        or set(seal["panels"]) != archive.paths()
        or seal["n"] != 50715 * 2 * len(e.ARMS)
    ):
        raise ValueError("Incomplete comparison")
    return b, all_data


def main(pin, old):
    t = s.begin("seal")
    b, (_, bank, bundle, _) = control(pin, old)
    results = {}
    for f in range(2):
        for split in s.SPLITS:
            name = prior.name(split, f)
            results[name] = check(bank, bundle, split, f)
            print(name, results[name], flush=True)
    total = sum(r["decisions"] for r in results.values())
    assert total == 50715 * 2 * len(e.ARMS)
    control(pin, old)
    s.save("seal", t, b, choices=pin, archive=old, panels=results, n=total)


if __name__ == "__main__":
    main(*sys.argv[1:])
