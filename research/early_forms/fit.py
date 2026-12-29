"""One soft target per book page, no target spellings or readings supplied."""

from time import perf_counter
import sys
import numpy as np
from scipy.optimize import minimize

from equisymbol.document_eye import earlier as ink
from research.book_history import directory
from research.reading_library import editions as ed
from . import study as t
from .study import c, h
from .roster import plates, scan

ALPH = c.HOME / "heritage/alphabet.json"
NAME_PIN = "7c8231d65ac82b995d7dffc9987b12d96df7da377e6ce8e899996bac32c676f0"
STATE_PIN = "a67f384e4254379f43c98bac8f204f97c93fe6e10a5c398786db667c85894ec1"
RIDGE = 0.0005


def labels():
    names = c.read(ALPH, NAME_PIN)
    with np.load(
        c.check(ink.bank.PATH / "bank.npz", STATE_PIN), allow_pickle=False
    ) as data:
        values = [names[i] for i in data["classes"]]
    assert len(set(values)) == len(values) == 12480
    return values


def extract(reader, entries):
    camera = scan.camera()
    index, catalog = directory.get(t.INDEX)
    n, d = len(entries), len(reader.names)
    x = np.empty((n, 2, d, ink.LEARNED), np.float64)
    y = np.empty((n, d), np.float64)
    later = 0
    for name in h.BOOKS:
        with scan.opened(c.check(ed.book(name), index["pdf"][name])) as doc:
            for j, r in enumerate(entries):
                if r["book"] != name:
                    continue
                page = r["page"]
                image = scan.picture(doc, page)
                assert (
                    plates.split(page) == "fit"
                    and plates.signature(image) == r["raster"]
                )
                col, rec = ink.separate(camera, image)
                assert scan.safe(rec) == catalog.by_id[name, page]["record"]
                assert r["stream"] == col.fingerprint and len(col) == r["drawings"] >= 4
                _, _, optical = reader.observe(ink.Folio(col.cells[:2]))
                for width in (1, 2):
                    x[j, width - 1] = ink.features(optical[:, :width])
                target = reader.column.measure(ink.Folio(col.cells[2:]))
                y[j] = reader.later(target)
                later += len(target)
                if j % 64 == 63:
                    print(j + 1, n, "photographs", flush=True)
    assert later == sum(r["drawings"] - 2 for r in entries)
    assert (
        np.isfinite(x).all()
        and y.min() >= 0
        and np.allclose(y.sum(1), 1, atol=2e-13, rtol=0)
    )
    return x, y


def objective(x, y):
    n, k, d, f = x.shape
    target = np.einsum("nkdf,nd->f", x, y) / (n * k)
    flat = x.reshape((-1, f))

    def value(w):
        z = (flat @ w).reshape((n * k, d))
        m = z.max(1, keepdims=True)
        z -= m
        np.exp(z, out=z)
        norm = z.sum(1, keepdims=True)
        logz = (m + np.log(norm)).mean()
        div = logz - w @ target + RIDGE * (w @ w)
        z /= norm * (n * k)
        g = flat.T @ z.ravel() - target + 2 * RIDGE * w
        return div, g

    return value


def learn(x, y):
    start = perf_counter()
    w = np.zeros(x.shape[-1])
    fun = objective(x, y)
    zero, _ = fun(w)
    fit = minimize(
        fun,
        w,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=80, ftol=1e-11, gtol=1e-8),
    )
    loss, grad = fun(fit.x)
    assert (
        (fit.success or fit.nit == 80)
        and 0 < loss <= zero + 1e-11
        and np.isfinite(grad).all()
    )
    return dict(
        steps=int(fit.nit),
        evaluations=int(fit.nfev),
        message=str(fit.message),
        initial=float(zero),
        objective=float(loss),
        norm=float(np.linalg.norm(grad)),
        weights=fit.x.tolist(),
        wall_s=perf_counter() - start,
    )


def main(roster):
    tick, bind = t.begin(
        "fit",
        t.path("roster"),
        t.R / "fit.py",
        t.R / "roster.py",
        h.R / "directory.py",
        ink.bank.CLOSE,
        "research/release_stream_signs.py",
    )
    basis = t.read("roster", roster)
    rows = c.read(t.file(basis, t.TRAIN))
    assert len(rows) == basis["training"] >= 180 and len(
        {r["raster"] for r in rows}
    ) == len(rows)
    teacher = ink.Reader.optical(labels())
    shift = t.rotation([r["book"] for r in rows])
    start = perf_counter()
    x, y = extract(teacher, rows)
    extraction = perf_counter() - start
    fits = {}
    for key, targets in (("student", y), ("shuffle", y[shift])):
        fits[key] = learn(x, targets)
        print(key, fits[key]["steps"], round(fits[key]["objective"], 6), flush=True)
    c.save(
        t.W / t.MODEL,
        dict(
            format=ink.TYPE,
            labels=teacher.labels,
            weights=fits["student"]["weights"],
            sign=ink.SIGN,
            column=teacher.column.basis,
        ),
    )
    c.install(
        t.W / t.STUDY,
        lambda fd: np.savez_compressed(fd, targets=y, shift=np.array(shift)),
    )
    t.publish(
        "fit",
        tick,
        bind,
        (t.MODEL, t.STUDY),
        roster=roster,
        n=len(rows),
        views=2 * len(rows),
        training_shapes=x.shape,
        readings=len(teacher.names),
        later=sum(r["drawings"] - 2 for r in rows),
        basis=teacher.column.basis,
        sign=ink.SIGN,
        ensemble=NAME_PIN,
        directions=STATE_PIN,
        variables=ink.LEARNED,
        extraction_s=extraction,
        loss_units="nats",
        fits=fits,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
