from types import SimpleNamespace
from pathlib import Path

import pytest
import torch

from equisymbol.visual_dialogue import (
    page_alphabet as p,
    volume,
    library,
    prompt,
    inline,
    network,
)
from research.page_alphabet import grade, recount, learn
from test_visual_library import sign
from test_visual_trace import tiny


def test_whole_both_languages_and_counterfactual():
    page = {"image": "first", "rows": ["one"]}
    want = [dict(picture=True, mark="one"), dict(picture=False, text="two")]
    parts = [{"mark": "one"}, {"text": "two"}]
    good, bad, cap, absent = [
        recount.exact(page, want, claim)
        for claim in [
            {
                "input": {"rgb": "first", "slots": ["one"]},
                "answer": {"record": {"parts": x, "stop": stop}},
            }
            for x, stop in [(parts, "close"), (parts[::-1], "close"), (parts, "cap")]
        ]
        + [None]
    ]
    assert good["whole"] and bad["failure"] == "wrong_channels"
    assert cap["failure"] == "capped" and absent["failure"] == "no_page"
    rows = []
    for pool in ("sign", "word"):
        for i in range(64):
            turns = []
            for j in range(6):
                index = bad if j < 2 and i % 3 == 0 else good
                page = absent if j in (2, 3) and i % 19 == 0 else good
                shift = cap if j == 1 else good
                turns.append(
                    dict(
                        variant=(j // 2 if j < 4 else j - 2),
                        zh=j % 2,
                        methods=dict(
                            index=dict(actual=index, supplied=index),
                            page=dict(actual=page, supplied=good),
                            shift=dict(supplied=shift),
                        ),
                    )
                )
            rows.append(dict(pool=pool, rank=i, turns=turns))
    report = grade.result(rows)
    assert report["improvement"] and report["eligible"]["page"]["eligible"]
    assert recount.check(rows, report)["sign/actual/page"] == 120
    report["by_domain"]["sign"]["actual"]["index"]["paired"] += 1
    with pytest.raises(AssertionError):
        recount.check(rows, report)


@pytest.mark.skipif(
    not Path(".local/multimodal/base/tokenizer.json").is_file(),
    reason="needs tokenizer",
)
def test_dynamic_hook_and_history():
    from transformers import Qwen3VLModel
    from research.printed_questions.prepare import processor

    cfg = tiny().config
    cfg.text_config.num_hidden_layers = 11
    trunk = Qwen3VLModel(cfg).eval().requires_grad_(False)
    net = SimpleNamespace(
        model=trunk,
        lm_head=torch.nn.Linear(64, 151936, bias=False).requires_grad_(False),
    )
    table = volume.Table("A", (sign(1, "X"), sign(2, "Y"), sign(3, "Z")))
    proc = processor()
    page = library.photograph(proc, table)
    q = prompt.Plane.prepare(proc, volume.strip("next?"), prompt.ASK)
    ask = inline.query(proc, q, page)
    ids = inline.ports()
    y = [ids.pictures[1], ids.digits[0], ids.pictures[2], prompt.END]
    args, starts, _ = prompt.batch(trunk, [ask], device=trunk.device, completion=[y])
    for mode in p.MODES:
        writer, op = learn.fresh(net, mode)
        g = [p.Geometry.measure(ask, table)]
        with writer.active(trunk):
            x = network.encode(trunk, args)
            code, fallback = writer.frame.build(x, g, "page")
            assert not any(fallback)
            session = p.Session(writer, g)
            with session.route(trunk, args["input_ids"]):
                direct = network.full(trunk, args).last_hidden_state
            modified = p.enter(x, args["input_ids"], session.codes, ids)
            decomposed = network.complete(trunk, modified, args["position_ids"])
            assert torch.equal(direct, decomposed)
            assert torch.equal(modified[:, : starts[0]], x[:, : starts[0]])
            assert not torch.equal(modified[:, starts[0]], x[:, starts[0]])
            assert torch.equal(modified[:, starts[0] + 1], x[:, starts[0] + 1])
        batch = (
            x,
            args["position_ids"],
            code,
            starts,
            [dict(ids=list(ask.ids), y=y, count=3)],
        )
        row = learn.step(net, writer, op, [batch] * 16, 1)
        assert row["labels"] == 64 and row["pictures"] == 32 and row["gradient"]
        assert writer.send.weight.abs().sum() > 0
        writer.eval()
        (out,), fallback = p.generate(net, proc, writer, [(q, page, table)], limit=2)
        assert out.feedback and not any(fallback) and not writer.update.in_use
        assert not trunk.language_model.layers[1]._forward_pre_hooks
