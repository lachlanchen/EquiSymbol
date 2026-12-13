"""No reference labels or fit weights required."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from radial.stream_visual_match import Compatibility, InkStem, features, prompt, OLD, SENSOR, RULES
from research.prepare_stream_pair_training import WIDTH, problem


def test_draws():
    rng = np.random.default_rng(55)
    for n in (2, 8, 17, 235):
        records = [[i * 4 + j for j in range(1 + i % 4)] for i in range(n)]
        d, c = problem(rng, records, 1500)
        assert c["related"] + c["null"] + c["identical"] == 1500
        for row in d:
            q, keys, out = row[0], row[1 : 1 + c["keys"]], row[-1]
            assert len(set(keys // 4)) == len(keys)
            assert set(keys // 4).issubset(range(n))
            assert (row[1 + c["keys"] : -1] == -1).all()
            assert set(np.flatnonzero(keys // 4 == q // 4)) == ({out} if out != WIDTH else set())
    with pytest.raises(ValueError):
        problem(rng, [[0], [1]], 2)


def batch():
    torch.manual_seed(13)
    records = [
        SimpleNamespace(
            prompt=[1, 16384, 16385, 12, 16386, 16384, 16387, 2],
            positions=[1, 2, 4, 5, 6],
            objects=[0, 1, 2, 3],
        ),
        SimpleNamespace(prompt=[1, 16384, 3, 16385, 2], positions=[1, 3], objects=[2, 0]),
    ]
    return records, torch.randn(4, OLD), torch.randn(4, SENSOR)


def test_symmetric_masked_views_and_probability_gradients():
    _, a, b = batch()
    x = torch.cat((a, b), 1)[None]
    same = torch.eye(4, dtype=torch.bool)[None]
    scores = features(x, x, same, True)
    torch.testing.assert_close(scores.transpose(1, 2), scores)
    only = features(a[None], a[None], same, False)
    assert only[..., 6:].eq(0).all() and torch.equal(scores[..., :6], only[..., :6])
    net = Compatibility(True)
    assert sum(z.numel() for z in net.parameters()) == 961
    net(x, x, same).square().sum().backward()
    assert all(w.grad is not None and w.grad.isfinite().all() for w in net.parameters())


def test_content_and_strict_causality():
    records, a, b = batch()
    old = prompt(records, "cpu", a, "original").occurrences
    for policy in RULES:
        extra = None if policy in ("original", "calibrated") else a if policy == "practice" else b
        net = Compatibility(policy == "joint") if policy in ("joint", "calibrated") else None
        occ = prompt(records, "cpu", a, policy, comparison=extra, net=net).occurrences
        torch.testing.assert_close(occ.features, old.features)
        rays = occ.cues().reshape(2, 5, 5, 5)
        assert rays[:, 0].eq(0).all() and rays[1, 2:].eq(0).all()
        assert all(rays[:, i, :, i:].eq(0).all() for i in range(5))
        if net:
            state = occ.retrieval()
            assert state[:, 0, -1].eq(1).all() and state[1, 2:, -1].eq(1).all()
            torch.testing.assert_close(state.sum(2), torch.ones(2, 5))
            other = a.clone()
            other[3] += 10
            updated = prompt(records, "cpu", other, policy, comparison=extra, net=net).occurrences
            torch.testing.assert_close(updated.cues()[0, :20], occ.cues()[0, :20])


def test_unindexed_stem():
    stem = InkStem().eval()
    assert not any(k in stem.state_dict() for k in ("atoms", "names"))
    r = stem(torch.zeros(2, 48, 48, dtype=torch.uint8))
    assert r.shape == (2, SENSOR) and r.eq(0).all()


def test_cached_training_gradient_matches_memory():
    from research.train_stream_visual_match import covariates, logits

    torch.manual_seed(91)
    bank = torch.randn(32, OLD + SENSOR)
    draws = torch.randint(0, 32, (2, 9, WIDTH + 2))
    draws[:, 0, -3:-1] = -1
    table = covariates(bank, draws)
    for k, extra in enumerate([True, False]):
        q, keys = draws[k, :, :1], draws[k, :, 1:-1]
        valid = keys >= 0
        net = Compatibility(extra)
        inputs = table[k].clone()
        if not extra:
            inputs[:, :, 6:] = 0
        logits_cached = logits(net.layers, inputs, valid)
        raw = net(bank[q], bank[keys.clamp_min(0)], (q == keys)[:, None]).squeeze(1)
        torch.testing.assert_close(logits_cached[:, :-1], raw.masked_fill(~valid, -torch.inf))
        assert logits_cached[:, -1].eq(0).all()
        loss = -logits_cached.log_softmax(1)[:, -1].sum()
        loss.backward()
        assert torch.equal(net.layers[0].weight.grad[:, 6:], torch.zeros(32, 6)) != extra


def test_no_class_key_on_intervention_inputs():
    from research.prepare_stream_visual_match import Recording, specifications

    rows = [
        Recording(3 * j + i, "stust", str(j), str(i), (10, 10), str(i + 3 * j), "abc")
        for j in range(32)
        for i in range(3)
    ]
    members, reports, tables, queries, grades = specifications(
        {"stust": rows}, np.random.default_rng(27)
    )
    assert len(tables) == 4 and reports["stust"]["sampled_keys"] == 32
    for t in tables:
        assert len(set(sum((list(pair) for pair in t["rows"]), []))) == 24
        for k, q, v in t["rows"]:
            assert members[k].label == members[q].label and members[k].hand != members[q].hand
    for r, g in zip(queries, grades, strict=True):
        assert set(r) == {"id", "pairs", "query", "language", "variant"}
        assert (r["query"] == g["key"]) == (g["view"] == "exact")
        assert members[r["query"]].label == members[g["key"]].label
        assert dict(r["pairs"])[g["key"]] == g["expected"]
        assert g["expected"] not in dict(r["pairs"])


def test_no_answers_in_visual_prompt():
    from research.emit_stream_visual_match import compose
    from research.stream_mixed_cases import lookup

    for k in range(12):
        obj = dict(id=0, pairs=[(i, i + 16) for i in range(8)], query=99, language=k % 2, variant=k // 2)
        picture = compose(obj)
        assert picture.answer is None
        ref = lookup(obj["pairs"], 99, 7, k % 2, k // 2)
        assert (picture.user, picture.page) == (ref.user, ref.page)
        bound = picture.bind(lambda s: list(s.encode("utf-8")))
        assert not bound.target and len(bound.objects) == len(bound.positions) == 17
        with pytest.raises(ValueError):
            compose(dict(obj, answer=17))


def test_independent_recovery_and_cluster_draws():
    from research.emit_stream_visual_match import compose
    from research.grade_stream_visual_match import paired
    from research.check_stream_visual_match import physical, cluster_ci
    from radial.stream_folio import Glyph
    from research.stream_mixed_material import language

    rng = np.random.default_rng(77)
    _, joint = language()
    pictures = [Glyph(33, 17, rng.bytes(4 * 33 * 17)) for _ in range(17)]
    d = {k: k for k in range(17)}
    for query in (2, 16):
        q = dict(
            id=0, pairs=list(zip(range(0, 16, 2), range(1, 16, 2))), query=query, language=1, variant=3
        )
        b = compose(q).bind(joint.alphabet.encode)
        physical(dict(objects=list(b.objects), visual=list(b.prompt)), 1, q, pictures, d, joint)
    groups = ["a", "a", "b", "b", "b", "c", "d", "e"]
    y = rng.integers(2, size=(len(groups), len(RULES)))
    orig = paired(groups, y)
    np.testing.assert_allclose(cluster_ci(groups, y), [orig[k]["interval"] for k in RULES[:-1]])
