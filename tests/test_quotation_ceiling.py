from copy import deepcopy
from types import SimpleNamespace
from contextlib import closing
import sqlite3
import torch
from radial import stream_visible_reply as pen, stream_visible_steps as sampling
from research.glyph_law.quotation import ceiling as check, ceiling_recount as sql


def rows():
    items = []
    for j, (source, i, first, after) in enumerate(
        (("a", 1, 1, 2), ("a", 2, 1, 2), ("b", 2, 0, 2), ("c", 3, 1, 0))
    ):
        records = {
            k: dict(
                comparable=True,
                success=int(j == 0),
                replay=True,
                valid=True,
                placed=int(j == 0 or j == 3),
            )
            for k in check.ARMS
        }
        items.append(
            dict(
                id=str(j),
                page=0,
                visible=source,
                pos=i,
                first=first,
                after=after,
                records=records,
                missing=False,
                singleton=True,
                fits=True,
            )
        )
    return items


def recount(x):
    result = check.summarize(x)
    with closing(sqlite3.connect(":memory:")) as db:
        assert result == sql.totals(db, x)
    return result


def test_gate_and_identical_inputs():
    batch = rows()
    q = recount(batch)
    assert q["verified"] and q["ceiling"] == 1 and q["counts"]["feasible"] == 2
    assert q["counts"]["stop_failure"] == q["counts"]["first_failure"] == 1
    batch[1]["visible"] = "d"
    assert recount(batch)["ceiling"] == 2
    batch[1].update(visible="a", pos=1)
    assert recount(batch)["ceiling"] == 2
    batch[1]["after"] = 0
    assert recount(batch)["ceiling"] is None


def test_reject_flaws():
    for key in ("fits", "singleton"):
        entries = rows()
        entries[0][key] = False
        assert recount(entries)["ceiling"] is None
    e = rows()
    e[0]["records"]["switch"]["replay"] = False
    assert not recount(e)["verified"]
    entries = rows()
    entries[1] = dict(missing=True, id="1", page=0, pos=3)
    assert recount(entries)["ceiling"] is None


def test_exact_interpretation():
    call = dict(page="s", stop="eos", answer="x", trace=[dict(verb=1, begin=2, end=2), dict(verb=2)])
    ok = check.measure(call, 1, "s", "x", 2, 1, 2)
    assert all(ok.values())
    assert not check.measure(call, 1, "s", "x", 2, 1, 0)["replay"]
    assert not check.measure(call, 1, "s", "y", 2, 1, 2)["valid"]
    wrong = deepcopy(call)
    wrong["trace"].insert(0, dict(verb=3))
    assert not check.measure(wrong, 0, "s", "x", 2, 3, 2)["valid"]


def test_gates_match_incremental_decoder():
    torch.manual_seed(1836)
    net = pen.Writer(
        pen.Configuration(
            pen.Page(depth=1, channels=16, heads=2, hidden=64, restore=32),
            depth=2,
            width=48,
            hidden=128,
            heads=3,
            pointer=32,
            groups=12,
            distance=3,
        )
    ).eval()
    ids = torch.arange(4)
    p = torch.rand(4, 8, pen.EYE)
    roles = torch.zeros(4, 8, dtype=torch.long)
    roles[:, -1] = pen.SOURCE_PAD
    cache = SimpleNamespace(observe=lambda pages, device: (p, roles))
    w = SimpleNamespace(model=net, device="cpu")
    with torch.inference_mode():
        # Make LIFT the common verb without changing how a position wins.
        hook = net.choose.register_forward_hook(lambda m, x, r: r + torch.tensor([0, 30, 0, 0, 0]))
        try:
            orig = sampling.predict(net, p, roles, maximum=2, cache=True)
            chosen = [z.events[0].begin for z in orig]
            assert all(z.events[0].verb == pen.LIFT for z in orig)
            replay = check.steps(w, cache, ids, chosen)
            assert replay == [[z.events[0].verb, z.events[1].verb] for z in orig]
        finally:
            hook.remove()
        replay = check.steps(w, cache, ids, [1, 2, 3, -1])
        stamps = (p[..., 128:] * 255).round().byte()
        first = torch.tensor([[1], [2], [3], [0]])
        prefix = pen.display(
            stamps,
            torch.zeros(4, 1, pen.AREA, dtype=torch.uint8),
            torch.full_like(first, pen.LIFT),
            first,
            first,
        )
        expected = sampling.predict(net, p, roles, maximum=1, prefix=prefix)
        assert [a[1] for a in replay] == [z.events[0].verb for z in expected]
