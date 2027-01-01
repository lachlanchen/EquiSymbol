from dataclasses import replace
import numpy as np
import pytest
import torch

from equisymbol.following_ink import model, write, runs
from research.following_ink import batches, preflight


def sample():
    torch.manual_seed(146)
    net = model.Writer(model.Shape(128, 24, 32, 2, 4, 2, 8, 12, 100, 64)).double()
    enc = torch.tensor([[17, 21, 22, 18, 2, 3, 4], [44, 18, 31, 32, 33, 0, 0]])
    keys = torch.tensor([[2, 4096 + 3, 8192 + 4], [0, 0, 0]])
    choose = torch.tensor([[3, 4, 5, 6], [1, 2, 3, 4]])
    return net, enc, keys, choose


def test_all_routes_sum_and_absent():
    net, x, keys, read = sample()
    out = net(x, keys, read)
    plain, full = out.masses()
    targets = torch.tensor([[2, 4, 37, 1], [6, 7, 40, 8]])
    gold = -full.gather(2, targets[:, :, None] - 1).log().mean()
    loss, _ = out.nll(targets)
    torch.testing.assert_close(full[1], plain[1])
    torch.testing.assert_close(gold, loss)
    torch.testing.assert_close(full.sum(-1), torch.ones_like(full[:, :, 0]))
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()
    )
    assert preflight.derivative() < 1e-6


def test_repeated_ink_can_beat_best_address_and_stop_is_distinct():
    # Individual copy positions have weights 0.3, 0.4 and 0.3.
    # The repeated mark wins. The generator alone favors a stop.
    src = model.Source(torch.tensor([[2, 3, 2]]), None, None, torch.tensor([True]))
    law = model.Decisions(
        torch.tensor([[[1.0, 0.0, 0.0]]]),
        torch.tensor([[5.0]]),
        torch.tensor([[[0.3, 0.4, 0.3]]]).log(),
        src,
    )
    plain, full = law.masses()
    assert int(plain.argmax()) == 0 and int(full.argmax()) == 1
    assert float(full[0, 0, 0]) < 0.01
    assert int(law.positions.argmax()) == 1


def test_padding_cache_and_autoregression():
    net, x, keys, select = sample()
    n = select[:, 0] + 1
    ids = x[:, :4].clone()
    ids[1, 2:] = 0
    page, step = write.start(net, ids, keys, n)
    dense = net(x, keys, select)
    for j in range(4):
        torch.testing.assert_close(
            step.logits[:, 0], dense.logits[:, j], rtol=1e-11, atol=1e-11
        )
        if j < 3:
            page, step = write.append(net, page, x.gather(1, n[:, None] + j))
    x[0, 4:] = 9
    changed = net(x, keys, select)
    torch.testing.assert_close(changed.logits[:, 0], dense.logits[:, 0])
    assert not torch.allclose(changed.logits[:, 1:], dense.logits[:, 1:])
    assert not torch.allclose(
        dense.masses()[1][0],
        replace(dense, mix=torch.zeros_like(dense.mix)).masses()[1][0],
    )


def test_no_gold_leakage_or_adjacent_row():
    table = np.array([11, 12, 13, 14, 3, 4, 1, 2, 4099, 9, 10, 6, 1, 6], dtype=np.int32)
    rows = np.array([(1, 0, 4, 3, 2, 0), (2, 9, 2, 2, 1, 0)], dtype=np.int32)
    sent, marks, steps, answers = batches.feed(table, rows, 8, 3, 2, "cpu")
    assert sent.tolist() == [[11, 12, 13, 14, 3, 4, 0, 0], [9, 10, 6, 0, 0, 0, 0, 0]]
    assert steps.tolist() == [[3, 4, 5], [1, 2, 0]]
    assert marks.tolist() == [[2, 4099], [6, 0]]
    assert answers.tolist() == [[3, 4, 1], [6, 1, 0]]


def test_coverage():
    length = 2147
    r = np.random.default_rng(123).integers(1, 64, (length, 6), dtype=np.int32)
    r[:, 0] = np.arange(length)
    o, g = batches.schedule(r, 2048)
    assert len(o) == length - 3 and np.all(o % 1024 != 0)
    assert g[:, 0].sum() == len(o) and max(g[:, 0] * g[:, 1]) <= 2048
    assert len(list(batches.values(r, o, g))) == len(g)
    p, _ = batches.schedule(r, 2048, False)
    assert sorted(p.tolist()) == [0, 1024, 2048]


def test_long_reader():
    class Identity:
        def encode(self, s):
            return s, None

        def unpack(self, s):
            return s

    letters = b"Read this. " + b"a" * 317 + b" Page!" * 800
    windows = list(runs.fields(letters, Identity()))
    assert max(r - left for left, r in windows) <= 96 and len(windows) > 24
    assert b"".join(letters[left:r] for left, r in windows).replace(
        b" ", b""
    ) == letters.replace(b" ", b"")
    with pytest.raises(ValueError):
        list(runs.fields(b"\n", Identity()))


def test_radius_and_endpoint():
    from research.following_ink import certificate as cert

    generator = torch.tensor([[0.1, 0.7, 0.2], [0.25, 0.25, 0.5]], dtype=torch.double)
    mixed = torch.tensor([[0.2, 0.2, 0.6], [0.375, 0.25, 0.375]], dtype=torch.double)
    ids = 1 + mixed.argmax(1, keepdim=True)
    endpoints = cert.summary(mixed, generator, ids, ids * 0, ids * 0).tolist()
    assert endpoints[0][6] == pytest.approx(4 / 9)
    assert endpoints[1][6] == 0
    for row in endpoints:

        def issue(k):
            return dict(
                actions=[] if k == 1 else [k], stop="eos" if k == 1 else "limit"
            )

        result = cert.check([row], issue(int(row[0])), issue(int(row[8])))
        assert result["changed"] and result["first_change"] == 0


def test_no_later_term_can_mask_early_crossing():
    from research.following_ink import certificate as cert

    generator = torch.tensor(
        [[0.0, 1.0, 0.0], [0.1, 0.7, 0.2], [0.0, 0.4, 0.6]], dtype=torch.double
    )
    mixed = torch.tensor(
        [[0.1, 0.7, 0.2], [0.3, 0.3, 0.4], [0.1, 0.5, 0.4]], dtype=torch.double
    )
    ids = 1 + mixed.argmax(1, keepdim=True)
    steps = cert.summary(mixed, generator, ids, ids * 0, ids * 0).tolist()
    r = cert.check(
        steps, dict(actions=[2, 3, 2], stop="limit"), dict(actions=[2, 2], stop="eos")
    )
    assert r["witness"] == r["first_change"] == 1
    assert r["radius"] == pytest.approx(1 / 6)


def test_reuse_an_actual_strip_and_unnamed_ink():
    from research.following_ink import certificate as cert, study, bank, camera
    from equisymbol.ink_translation.reading import Input
    from pathlib import Path

    if (
        not study.initial.path("book").exists()
        or not Path(study.CHECKPOINT / "tokenizer.json").exists()
    ):
        pytest.skip("Needs the local camera")
    data = study.inventory()
    pipe = Input(data)
    table, report = bank.prepare(
        data["grid"], study.c.read(study.pretrain("tokenizer.json"))
    )
    assert (
        report["images"] == 8286 and report["shared"] == 95 and report["controls"] == 5
    )
    en = runs.English(table)
    packet, props = camera.typed("A字B 123", b"A\x7fB 123", pipe)
    assert props["status"] == "ready"
    encoded = en.encode(pipe.inspect(packet).marks)
    assert encoded.addresses[1] & 127 == 0
    net = model.Writer(model.Shape(en.size, 32, 48, 2, 4, 2, 8, 16))
    torch.manual_seed(23)
    lines = [encoded, en.encode(b"Tuesday")]
    full = cert.Record()
    replies = write.write(net, pipe.ink, lines, trace=full, limit=7)
    plain = write.write(net, pipe.ink, lines, mode="generate", limit=7)
    for chain, x, y in zip(full.read(replies), replies, plain, strict=True):
        cert.check(chain, x.record(), y.record())
        if x.packet:
            assert pipe.ink.reopen(x.packet) == list(x.actions)


def test_aggregate_every_section_keep_same_digits_in_order():
    from research.following_ink import grade, audit

    rows = [
        dict(stop="eos", text="第２", count=2),
        dict(stop="limit", text="天2次", count=3),
    ]
    t = grade.details(None, rows, "第2天2次", "2d 2x")
    assert t["complete"] == 1 and t["sequence"] and t["common"] == t["hit"] == 2
    assert t["order"] == t["pooled"] == 1 and t["empty"] == 0
    for reply in [
        "",
        " ",
        "星期五到达，然后星期五再走。",
        " 1０1",
        "五月蓝天",
        "天2天",
        "五月蓝天下",
    ]:
        for ref in ["第2天2次", "五月蓝天", "星期五到达，然后星期一再走。"]:
            result = grade.old.measures(reply, ref)
            assert audit.overlap(reply, ref) == pytest.approx(
                (result["order"], result["pooled"])
            )
    assert audit.numeric("2 2４ 24") == ["2", "24", "24"]


def test_recompute_cluster_interval_with_repeated_sections():
    from research.following_ink import grade, audit

    def item(group, a, b):
        def record(v):
            return dict(picture=dict(order=v, exchanged=0.1, sequence=bool(v)))

        return dict(
            group=group,
            eligible=True,
            methods=dict(full=record(a), write=record(b), generate=record(0.0)),
        )

    rows = [
        item("doc2", 0.3, 0.1),
        item("doc1", 0.5, 0.6),
        item("doc1", 0.5, 0.6),
        item("doc3", 0, 0.2),
    ]
    stats = grade.compare(rows)["earlier"]
    replay = audit.bootstrap([0.2, -0.1, -0.1, -0.2], [x["group"] for x in rows])
    assert replay == pytest.approx([stats["mean"], *stats["ci"]])


def test_reading_uses_visible_text_and_first_speech_block():
    from research.following_ink import verify, ballot

    inputs = [
        dict(section=0, domain="speech", order=i, id=i, group=i, prompt="Notice")
        for i in range(87)
    ]
    inputs.append(
        dict(section=1, domain="speech", order=0, id=42, prompt="Not selected")
    )
    loc = {("document", i, "picture"): i % 2 or None for i in range(32)}
    proposals = [
        {},
        dict(answers={a: dict(text="通知", stop="eos") for a in ("full", "write")}),
    ]
    cards, links, _ = verify.conceal(inputs, loc, proposals, b"A" * 32)
    assert len(cards) == 32 and len(links) == 64 and all(z["case"] != 42 for z in links)
    submitted = {z["id"]: "W" if z["reply"] else "M" for z in cards}
    assert len(ballot.validate(cards, submitted)) == 32
    with pytest.raises(AssertionError):
        ballot.validate(cards, dict.fromkeys(submitted, "W"))
