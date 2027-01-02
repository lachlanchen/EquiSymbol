"""Unit checks for reading an unfamiliar illustration from complete print."""

from hashlib import sha256
import math
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
import torch

from equisymbol.marked_paragraphs import measure as m, page, sight
from equisymbol.paired_stream import PairedStrip
from equisymbol.phrase_ink.model import Reader, Shape
from research.marked_paragraphs.optimize import Fit, stack
from radial.stream_folio import Glyph, Folio


def page_field():
    image = Image.fromarray(
        np.random.default_rng(2).integers(0, 256, (32, 80, 3), dtype=np.uint8)
    ).convert("RGBA")
    boxes = [(k, 0, k + 8, 16) for k in range(0, 80, 8)]
    stream = Folio(tuple(Glyph.from_image(image.crop(b)) for b in boxes))
    return image, PairedStrip(stream, stream), boxes


def test_drawings_are_distinct_visual_quotations():
    photo, field, boxes = page_field()
    slots = [
        SimpleNamespace(box=(8, 2, 25, 12), line=(0, 16)),
        SimpleNamespace(box=(62, 18, 73, 26), line=(16, 31)),
    ]
    source, cuts, marks = page.union(photo, field, boxes, slots)
    assert marks == (1, 9)
    assert len(source) == 10
    assert cuts[:3] == (boxes[0], slots[0].box, boxes[3])
    for i, p in enumerate(marks):
        reply = PairedStrip.loads(m.return_glyph(source, marks, i))
        assert len(reply) == 1
        assert reply.original.cells[0].rgba == photo.crop(slots[i].box).tobytes()
    with pytest.raises(ValueError):
        page.union(photo, field, boxes, slots[::-1])


def test_unaccounted_insert_and_no_overwrite():
    photo, field, boxes = page_field()
    assert page.boundary(boxes, SimpleNamespace(box=(7, 0, 10, 5), line=(0, 15))) == (
        1,
        1,
    )
    slot = SimpleNamespace(box=(11, 3, 32, 11), line=(0, 16))
    with pytest.raises(ValueError):
        page.union(photo, field, boxes, [slot, slot])
    photo.putpixel((2, 3), (9, 0, 0, 255))
    with pytest.raises(ValueError):
        page.union(photo, field, boxes, [slot])


def test_request_confirms_earlier_physical_sites():
    with pytest.raises(sight.Outside):
        sight.Request((1, 2, 3), 1, (), ())
    with pytest.raises(ValueError):
        sight.Request((1, 2, 3, 4), 2, (2,), (3,))
    with pytest.raises(ValueError):
        sight.Request((1, 2, 3, 4), 2, (1,), (3,))
    with pytest.raises(ValueError):
        sight.Request((1, 2, 3, 4), 2, (1, 1), (2, 2))


@torch.no_grad()
def test_real_activations_match_stored_keys_after_rotation():
    torch.manual_seed(2027)
    net = Reader(
        Shape(
            rows=72,
            width=32,
            hidden=64,
            layers=3,
            heads=4,
            kv=2,
            head=8,
            max_steps=512,
            choices=65,
        )
    )
    net.reset_delta()
    for delta in net.deltas():
        delta.q2.weight.normal_(0, 0.1)
    net.eval()
    src = (8, 59, 41, 63, 3, 9)
    batch = [
        sight.Request(src + x, 5, (1, 3), (59, 63)) for x in [(31, 12, 1), (21, 1)]
    ]
    batch.append(sight.Request((31, 62, 32, 4, 45, 23), 3, (1,), (62,)))
    raw = []
    hooks = [
        layer.qkv.register_forward_hook(lambda _m, _args, output: raw.append(output))
        for layer in net.layers
    ]
    ids = torch.tensor([r.ids + (0,) * (9 - len(r.ids)) for r in batch])
    h, cache = net.hidden(ids, save=True)
    for x in hooks:
        x.remove()
    samples = sight.observe(net, batch, verify=True)
    for i, (r, s) in enumerate(zip(batch, samples, strict=True)):
        assert s.heads.shape == (2, len(r.sites), 12)
        torch.testing.assert_close(
            torch.tensor(s.scores), net.head(h[i, len(r.ids) - 1])[list(r.actions)]
        )
        for j, layer in enumerate(net.layers):
            for a, q in enumerate((r.before, len(r.ids) - 1)):
                qvec = raw[j][i, q, :32].reshape(4, 8)
                qvec = (
                    qvec
                    / (qvec.square().mean(1, keepdim=True) + 1e-6).sqrt()
                    * layer.query
                )
                x, y = qvec.chunk(2, 1)
                c = net.cosine[0, 0, q]
                t = net.sine[0, 0, q]
                qrot = torch.cat([x * c - y * t, y * c + x * t], 1)
                for k, p in enumerate(r.sites):
                    product = (qrot * cache[j][0][i, :, p].repeat_interleave(2, 0)).sum(
                        1
                    ) / math.sqrt(8)
                    torch.testing.assert_close(
                        torch.tensor(s.heads[a, k, j * 4 : j * 4 + 4]), product
                    )
        assert not net.layers[0].qkv._forward_hooks
    assert np.array_equal(samples[0].heads[0], samples[1].heads[0])
    assert not np.array_equal(samples[0].heads[1], samples[1].heads[1])


def illustration(n, rng):
    return sight.Observation(rng.normal(size=n), rng.normal(size=(2, n, 5)))


@pytest.mark.parametrize("method", m.FITTED)
def test_exact_conditional_gradients_and_replay(method, tmp_path):
    rng = np.random.default_rng(3402)
    pairs = [
        [(illustration(n, rng), k) for k in (n - 1, 0)] for n in [2, 4, 3, 5, 4, 2]
    ]
    parts, gold = stack(pairs, method)
    problem = Fit(parts, gold, method == "pair")
    scale = np.mean(np.concatenate(parts) ** 2, 0) ** 0.5
    np.testing.assert_allclose(scale, problem.scale)
    # Compare with a direct PyTorch computation on the separate conditional laws.
    w = torch.tensor(rng.normal(size=5), requires_grad=True)
    loss = 0.005 * w.square().sum()
    for i, items in enumerate(pairs):
        logits = (
            torch.tensor(np.stack(parts[2 * i : 2 * i + 2]) / scale) @ w
        ).log_softmax(1)
        true = logits[0, items[0][1]] + logits[1, items[1][1]]
        other = logits[1, items[0][1]] + logits[0, items[1][1]]
        loss = loss - true / (2 * len(pairs))
        if method == "pair":
            loss = loss + (torch.logaddexp(true, other) - true) / len(pairs)
    loss.backward()
    value, gradient = problem.objective(w.detach().numpy())
    assert value == pytest.approx(loss.item(), abs=1e-12)
    np.testing.assert_allclose(gradient, w.grad.numpy(), rtol=1e-12, atol=1e-12)
    model, details = problem.learn(method)
    assert details["gap_bound"] < 1e-8 and details["converged"]
    path = tmp_path / "read.npz"
    with path.open("wb") as f:
        model.save(f)
    loaded = m.Measure.load(method, path, sha256(path.read_bytes()).hexdigest())
    np.testing.assert_array_equal(
        loaded.scores(pairs[1][0][0]), model.scores(pairs[1][0][0])
    )
    with pytest.raises(ValueError):
        m.Measure.load(method, path, "0" * 64)


def test_only_normalized_finite_choices():
    assert m.choice(np.array([3.0, 3.0, -999.0])) == dict(
        index=0, values=[3.0, 3.0, -999.0], margin=0.0, probability=0.5
    )
    assert m.choice(np.array([1.0]))["margin"] is None
    for v in [[], [np.inf, 1], [np.nan]]:
        with pytest.raises(ValueError):
            m.choice(np.array(v))


def test_bad_design_rejected():
    rng = np.random.default_rng(712)
    with pytest.raises(ValueError):
        stack([[(illustration(2, rng), 0), (illustration(2, rng), 0)]], "change")
    with pytest.raises(ValueError):
        stack([[(illustration(2, rng), 0), (illustration(4, rng), 1)]], "before")


def test_batch_keeps_questions_together():
    from dataclasses import asdict
    from research.marked_paragraphs import observe

    batch = []
    for i in range(17):
        q = tuple((5, 12, 13, 9) + (22,) * (150 + i * 25))
        batch.append(
            dict(
                queries=[
                    asdict(sight.Request(q + (j,), 3, (1, 2), (12, 13))) for j in [3, 4]
                ]
            )
        )
    batch.append({"queries": [None, None]})
    batch.append({"queries": [None, batch[1]["queries"][1]]})
    seen = {}
    for i, group in enumerate(observe.batches(batch)):
        assert len(group) <= 12
        assert (
            len(group) * max(len(batch[a]["queries"][k]["ids"]) for a, k in group)
            <= 3072
        )
        for a, k in group:
            seen[a, k] = i
    assert len(seen) == 35 and all(seen[a, 0] == seen[a, 1] for a in range(17))


def test_locations_are_scored_as_ordered_pixel_pairs():
    from research.marked_paragraphs import grade, capture

    first = [dict(rect=[2, 3, 8, 9], key="a"), dict(rect=[20, 3, 26, 9], key="b")]
    second = [dict(rect=[2, 3, 8, 9], key="b"), dict(rect=[20, 3, 26, 9], key="a")]
    assert capture.teach_locations(first, first, [1, 0]) == [1, 0]
    assert capture.teach_locations(first, second, [1, 0]) is None

    def emit(v):
        return [dict(stop="one", box=part) for part in v]

    obs = grade.roles(emit(first), emit(first), dict(first=first, second=second))
    assert obs == [0, 1, -1, -1] and not grade.assess(obs)["all"]
    correct = grade.roles(emit(first), emit(second), dict(first=first, second=second))
    assert grade.assess(correct)["all"]


def test_grouped_draws_match_independent_frequencies():
    from research.marked_paragraphs import grade, check

    rng = np.random.default_rng(7356)
    rows = []
    replay = []
    for i in [1, 1, 1, 2, 3, 3, 4, 4, 5, 6, 7, 7, 8]:
        choice = {}
        for k, arm in enumerate(grade.MODELS):
            choice[arm] = (
                [0, 1, 0, 1]
                if rng.integers(8) < k
                else [1, 0, 1, 0]
                if rng.random() < 0.3
                else [0, None, 2, -1]
            )
        replay.append((i, choice))
        rows.append(
            dict(
                models={k: grade.assess(v) for k, v in choice.items()},
                cluster=i,
                plain=False,
                available=True,
            )
        )
    doc = grade.inference(rows)
    assert doc["articles"] == 8 and doc["n"] == 13
    result = check.check(replay, doc)
    assert result["maximum"] < 1e-14 and result["intervals"] == 24


def test_reopen_all_outputs_from_ink(tmp_path):
    from zipfile import ZipFile
    from collections import Counter
    from research.marked_paragraphs import freeze, capture, reopen

    photo, tape, cuts = page_field()
    generators = np.random.default_rng(493)
    positions = [1, 4, 7]
    row = dict(
        png="photo",
        fields=len(tape),
        source=capture.save(None, tape.eqr),
        positions=positions,
        cuts=list(map(list, cuts)),
        boxes=[capture.block(cuts[k], tape.original.cells[k]) for k in positions],
        role="first",
        n=1,
        status="usable",
        asked=["a", "b"],
    )
    devices = {
        k: m.Measure(k, generators.normal(size=5), generators.uniform(0.1, 2, size=5))
        for k in m.FITTED
    }
    observations = [illustration(3, generators), illustration(3, generators)]
    handle = tmp_path / "test.zip"
    counts = {k: Counter() for k in m.ALL}
    with ZipFile(handle, "w") as z:
        capture.save(z, tape.eqr)
        result = freeze.emit(row, observations, z, devices, z, counts, Counter())
    with ZipFile(handle) as z:
        for k, items in result["arms"].items():
            for obs, choice in zip(observations, items, strict=True):
                assert reopen.check_logits(k, choice, obs, devices) <= 1e-12
                assert reopen.recover(photo, row, choice, tape, z) == 128
                with pytest.raises(AssertionError):
                    bad = dict(choice, index=(choice["index"] + 1) % len(positions))
                    reopen.check_logits(k, bad, obs, devices)
