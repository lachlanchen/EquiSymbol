"""Check the numerical search against a dense product on the first twelve inputs."""

from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np
from . import choose as d
from .choose import c
from equisymbol.visual_dialogue import anchors as a

CERTIFICATE = d.E / "bound.json"


def full(index, image):
    n, xy, cells = a.proposals(image)
    if cells is None:
        return dict(positions=n, declines=True)
    q = a.unit(cells)
    retained = index.retained(q)
    assert retained is not None
    answer = index.search(image)
    # One rectangular product at a time. Compare the same pairs at full resolution.
    start = perf_counter()
    dots = q @ index.full.T
    seconds = perf_counter() - start
    oracle = np.argwhere(dots >= a.FLOOR)
    retained_set = {tuple(row) for row in retained.tolist()}
    assert all(tuple(row) in retained_set for row in oracle.tolist())
    full_p, full_i = map(int, np.unravel_index(np.argmax(dots), dots.shape))
    maximum = float(dots[full_p, full_i])
    name = index.names[full_i]
    other = float(np.max(np.max(dots, axis=0)[np.array(index.names) != name]))
    assert answer.title == (
        name if maximum >= a.MINIMUM and maximum - other >= a.GAP else None
    )
    residual = 0.0
    if maximum >= a.FLOOR:
        assert abs(maximum - answer.score) < 1e-12
        assert answer.other_upper + 1e-12 >= other
    for j, k in oracle:
        residual = max(residual, abs(float(q[j] @ index.full[k] - dots[j, k])))
        assert residual < 1e-12
    return dict(
        positions=n,
        comparisons=int(dots.size),
        retained=len(retained),
        above=len(oracle),
        error=residual,
        multiply_s=seconds,
        accepted=answer.title is not None,
        declines=False,
    )


def run(pin):
    clock = c.start()
    source = d.verify(pin)
    bindings = {
        str(d.SOURCES): pin,
        **source["files"],
        **c.pins([d.R / "bound.py", c.M / "anchors.py"]),
    }
    started = perf_counter()
    index = a.Index.print(d.forms.Atlas())
    ready = perf_counter() - started
    assert len(index.names) == source["drawings"]
    controls = []
    with ZipFile(d.W / "questions.zip") as z:
        for row in source["cases"][:12]:
            b = z.read(row["png"] + ".png")
            assert c.digest(b) == row["png"]
            stats = full(index, d.ink.photo(b))
            controls.append(dict(png=row["png"], **stats))
    result = dict(
        bindings=bindings,
        source=pin,
        controls=controls,
        arrays=index.array_bytes,
        headings=len(set(index.names)),
        forms=len(index.names),
        load_s=ready,
        cost=c.cost(clock),
    )
    print(
        "verified",
        c.save(CERTIFICATE, result),
        {
            k: sum(x.get(k, 0) for x in controls)
            for k in ("comparisons", "retained", "above", "declines")
        },
        result["cost"],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
