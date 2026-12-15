"""Synthetic examples for the handwriting transfer audit. No handwriting keys."""

from io import BytesIO
from hashlib import sha256
import numpy as np
from PIL import Image
import pytest
import torch

from research import prepare_ilm_hands as prep, measure_ilm_hands as motor
from research import emit_ilm_hands as writer, grade_ilm_hands as assess
from research import compare_ilm_hands as compare


def test_picture_identity():
    a = np.full((96, 96), 255, dtype=np.uint8)
    a[8:80, 9:11] = 0
    with BytesIO() as buf:
        im = Image.fromarray(a)
        im.save(buf, format="PNG")
        packet = buf.getvalue()
    response = dict(i=41, gray=sha256(a.tobytes()).hexdigest(), raw=sha256(packet).hexdigest())
    assert len(prep.read_png(packet, 41, response)) == 1024
    with pytest.raises(ValueError):
        prep.read_png(packet, 42, response)
    with pytest.raises(ValueError):
        prep.read_png(b"x", 41, response)


def test_repeated_and_ambiguous():
    b = {1: b"a", 2: b"b", 3: b"c"}
    extra = [{1: b"k", 2: b"g", 3: b"a"}, {1: b"g", 2: b"b", 3: b"q"}, {1: b"k", 2: b"h"}]
    assert list(prep.groups(b, extra, list(b))) == [[b"a", b"k"], [b"b", b"h"], [b"c", b"q"]]


@pytest.mark.parametrize("shift", [True, False])
def test_multiple_keys(shift):
    torch.manual_seed(777)
    vectors = torch.randn(19, 64)
    widths = np.array([5, 1, 3, 6, 4], np.uint8)
    single, many, mu = motor.make_gallery(vectors, widths, center=shift)
    expected = vectors[[0, 5, 6, 9, 15]]
    if shift:
        torch.testing.assert_close(expected.mean(0), mu[0])
    else:
        assert mu is None
    torch.testing.assert_close(single, motor.panel(expected, mu))
    roots = torch.stack([motor.panel(x, mu).mean(0) for x in vectors.split(widths.tolist())])
    torch.testing.assert_close(many, torch.nn.functional.normalize(roots))
    motor.verify(many, 5)
    with pytest.raises(ValueError):
        motor.make_gallery(vectors, widths[:-1], center=shift)


def test_tie_rule_and_blanks():
    k = torch.eye(6, 6).repeat(2, 1)
    q = k[[2, 5]]
    labels, scores = motor.top_five(q, k)
    assert labels.tolist() == [[2, 8, 0, 1, 3], [5, 11, 0, 1, 2]]
    assert scores[:, 0].tolist() == [1.0, 1.0]
    answers = assess.lookup(np.array([2, 1, 11]), np.array([0, 2]), labels.numpy())
    assert answers.tolist() == [[True, True], [False, False], [False, True]]
    n = assess.report(np.array([True] * 3), np.array([2, 2, 11]), {"stub": answers})
    assert n["arms"]["stub"]["equal_character"] == 0.25


def test_batched_input_and_collision():
    x = torch.randint(255, (300, 32, 32), dtype=torch.uint8)
    actual = writer.encode(motor.raw, x)
    motor.verify(actual, len(x))
    assert torch.equal(actual, motor.raw(x))
    labels, scores = writer.rank(actual, actual[:64])
    assert labels.shape == scores.shape == (300, 5)
    assert torch.equal(labels[:64, 0], torch.arange(64, dtype=torch.int32))


def test_projected_teacher():
    def merged(g):
        assert g.shape == (4, 64, 64) and int(g[0, 0, 0]) == 255 and int(g[2, 0, 0]) == 0
        return torch.ones(4, 4, 64), -torch.ones(4, 4, 64)

    masks = torch.zeros((4, 32, 32), dtype=torch.uint8)
    masks[2:] = 255
    fake = type("Vision", (), {"merged": staticmethod(merged)})()
    key = motor.qwen_layer(fake, masks)
    assert torch.equal(key[:, :64], -key[:, 64:])
    motor.verify(motor.panel(key), 4)


def test_cluster_samples_and_gate():
    counts = np.array([50, 5, 2])
    sums = np.array([[50, -50], [0, 0], [-1, 1]])
    result = assess.bootstrap(counts, sums)
    g = np.random.default_rng(604227)
    cols = g.integers(3, size=(10000, 3))
    ratios = 100 * sums[cols].sum(1) / counts[cols].sum(1)[:, None]
    assert np.allclose(result, np.percentile(ratios, [2.5, 97.5], axis=0))
    a = dict(n=64, median=0.01, times=[0.01] * 5)
    b = dict(n=64, median=1.0, times=[1.0] * 5)
    d = dict(
        encoder=dict(parameters=10, weight_bytes=40),
        key_bytes=320,
        one_seconds=1,
        many_seconds=5,
        query_seconds=4,
        benchmark=dict(single=a, batch=a),
    )
    q = dict(d, encoder=dict(parameters=1000, weight_bytes=2000), benchmark=dict(single=b, batch=b))
    costs = compare.compare(dict(detached=d, qwen=q))
    pairs = {"detached_one-vs-qwen_one": dict(gain_supported=True)}
    assert assess.decision(costs, pairs)["speed_claim"]
    costs["batch"]["factor"] = 99.9
    assert not assess.decision(costs, pairs)["speed_claim"]


def test_independent_dot_and_interval_checks():
    from research import replay_ilm_hands as audit, recount_ilm_hands as count

    g = np.random.default_rng(5)
    q = motor.panel(torch.from_numpy(g.normal(size=(831, 128)).astype("f")))
    k = motor.panel(torch.from_numpy(g.normal(size=(69, 128)).astype("f")))
    idx, scores = writer.rank(q, k)
    report, details = audit.product(q.numpy(), k.numpy(), idx.numpy(), scores.numpy())
    assert (report == idx.numpy()[:, 0]).all()
    assert details["winner_changes"] == 0 and details["comparisons"] == 831 * 69
    tags = np.repeat(np.arange(11), np.arange(1, 12))
    matrix = g.integers(-1, 2, size=(len(tags), 5))
    sites = np.bincount(tags)
    empirical, _ = count.empirical(matrix, tags)
    sums = np.stack([np.bincount(tags, weights=col) for col in matrix.T], 1).astype(int)
    assert np.allclose(empirical, assess.bootstrap(sites, sums), atol=1e-10, rtol=0)


def test_padding_archived_features_only():
    lengths = []

    def observed(batch):
        lengths.append(len(batch))
        return batch.reshape(len(batch), -1).float()

    q = torch.arange(519 * 4).reshape(519, 2, 2)
    assert torch.equal(writer.encode(observed, q, uniform_tail=True), q.reshape(len(q), 4).float())
    assert lengths == [256, 256, 256]
    lengths.clear()
    assert torch.equal(writer.encode(observed, q), q.reshape(len(q), 4).float())
    assert lengths == [256, 256, 7]
