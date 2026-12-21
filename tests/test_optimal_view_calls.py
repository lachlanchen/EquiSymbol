from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace as Rec
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest
import torch

from equisymbol.visual_dialogue import foveal as v
from research.optimal_view import bench as b, emit, preview


def test_physical_location_and_binding(monkeypatch):
    page = Image.fromarray(np.arange(57 * 91 * 3, dtype=np.uint8).reshape(57, 91, 3))
    x = torch.arange(48, dtype=torch.float32).reshape(2, 12, 2)
    p = np.zeros((3, 4))
    p[-1, -1] = 1
    monkeypatch.setattr(v.f, "plane", lambda proc, image, n: (image, n))
    monkeypatch.setattr(v.f, "shape", lambda plane: (3, 4))
    monkeypatch.setattr(v.f, "field", lambda a, hw, coefficient: p)
    monkeypatch.setattr(v.f, "ask", lambda proc, q, *planes: (q, planes))
    monkeypatch.setattr(v.f, "prefill", lambda net, req, watch: Rec(rows=x, observed=x))
    with pytest.raises(ValueError):
        v.prepare(None, None, page, "Which?", "variable")
    (q, planes), g = v.prepare(None, None, page, "Which?", "variable", 1)
    assert q == "Which?" and planes[0] == (page, 384) and planes[1][1] == 512
    assert g.view["cell_box"] == (2, 1, 4, 3) and g.view["box"] == (45, 19, 91, 57)
    assert g.crop.tobytes() == page.crop((45, 19, 91, 57)).tobytes()
    assert g.glyph.unidentified
    with ZipFile(BytesIO(), "w") as z:
        known = set()
        x1 = b.sample(g, page, z, known)
        assert (
            x1 == b.sample(g, page, z, known) and len(known) == len(z.namelist()) == 1
        )
        assert z.read(x1["packet"] + ".eqg") == g.glyph.payload
    prior = {
        "arms": {
            "field": {
                "region": dict(
                    probability=p.tolist(), box=list(x1["fixed_box"]), mass=1
                )
            }
        },
        "rows": {"digest": x1["observed"]},
    }
    b.check_fixed(prior, x1)
    for name, value in [
        ("observed", "bad"),
        ("fixed_box", ()),
        ("fixed_mass", 0.5),
        ("probability", []),
    ]:
        with pytest.raises(ValueError):
            b.check_fixed(prior, x1 | {name: value})
    for mode, n in v.UNIFORM.items():
        (_, planes), g = v.prepare(None, None, page, "Which?", mode)
        assert planes == ((page, n),) and g is None


def test_prefix_and_accounting(monkeypatch):
    monkeypatch.setattr(
        v.f.prompt,
        "script",
        lambda tokenizer, turns, lens: list(range(len(turns[-1]) + sum(lens))),
    )
    lim = preview.screen(
        Rec(tokenizer=None), [{"question": "a"}, {"question": "Use the legend"}]
    )
    assert lim["full2560"] == 2560 + len(v.f.ROLE + "Use the legend")
    methods = list(v.CONDITIONS)
    assert len({b.order(i, methods) for i in range(6)}) == 3
    r = dict(
        output=dict(record=dict(feedback=[42, 43], valid=True)),
        prepare_s=1.0,
        forward_s=2.0,
        write_s=3.0,
        save_s=1.0,
        busy_s=6.0,
        allocated_peak=1,
        reserved_peak=2,
        prefix=109,
    )
    arms = {k: r | dict(grid=[(2, 3)], region=None) for k in methods}
    arms["variable"].update(
        grid=[(2, 3), (4, 5)],
        region=dict(unidentified=True, box=(1, 2, 3, 4), fixed_box=(1, 2, 3, 5)),
    )
    rows = [
        dict(index=i, order=b.order(i, methods), arms=deepcopy(arms)) for i in range(3)
    ]
    r = emit.account(rows, methods)
    assert r["variable"]["sites"] == 96 and r["variable"]["different_pixels"] == 3
    assert r["full2560"]["sites"] == 18 and r["full2560"]["decisions"] == 6
    assert all(v["busy_s"] == 18.0 for v in r.values())
    rows[-1]["order"] = methods
    with pytest.raises(AssertionError):
        emit.account(rows, methods)
