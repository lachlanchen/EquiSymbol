from types import SimpleNamespace as Box
import torch
from torch import nn
import pytest
from research.first_mark import learning as train
from equisymbol import first_mark as m, strip_author as pen


class SampleLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(16, 6)

    def forward(self, input_ids, **kw):
        # The sum simulates a strictly causal reader.
        ids = input_ids.masked_fill(input_ids == m.PAD, 0)
        basis = self.embed_tokens(ids).cumsum(1)
        return Box(last_hidden_state=basis)


def sample():
    return [dict(prompt=[2, 3], answer=[7, 8, 9]), dict(prompt=[2, 4], answer=[10, 9])]


def test_logits_exclude_the_target_and_padding():
    tok = Box(index={i: i - 7 for i in range(7, 11)})
    batch, n = train.packet(sample(), tok, "cpu")
    seq, indices, labels = batch
    assert n == [3, 2] and seq.tolist() == [[2, 3, 7, 8], [2, 4, 10, m.PAD]]
    assert indices.tolist() == [1, 2, 3, 5, 6] and labels.tolist() == [0, 1, 2, 3, 2]
    model = Box(language_model=SampleLM())
    active = torch.arange(7, 11)
    probs, p = train.prediction(model, active, batch)
    assert len(probs) == 5
    b = sample()
    b[0]["answer"][1] = 10
    after = train.prediction(model, active, train.packet(b, tok, "cpu")[0])[1]
    assert torch.equal(p[:2], after[:2]) and torch.equal(p[3:], after[3:])
    assert not torch.equal(p[2], after[2])
    single = train.prediction(model, active, train.packet(b[1:], tok, "cpu")[0])[1]
    torch.testing.assert_close(single, after[3:])


def test_course_and_inference_right_edges():
    inputs = [r["prompt"] for r in sample()] + [[i for i in range(7)]]
    a, b = pen.pad_prompts(inputs, "cpu")
    assert a[0].tolist() == [m.PAD] * 5 + inputs[0]
    assert b[1].tolist() == [0] * 5 + [1, 1]
    rows = sample() * 521
    plan = train.plan(rows)
    assert len(plan) == len(train.plan(rows))
    assert plan == train.plan(rows)
    assert sorted(i for batch in plan for i in batch) == sorted(
        list(range(len(rows))) * train.EPOCHS
    )
    assert train.rate(len(plan) - 1, len(plan)) == pytest.approx(train.LR / 10)


def test_support_for_byte_split_preserves_the_original_glyph():
    s = m.Strips.__new__(m.Strips)
    s.partner = Box(encode=lambda text: (8, 9), lookup={"字".encode(): 3})
    s.actions = {3: (4,)}
    assert s.target("字") == (3, m.END)
    with pytest.raises(ValueError):
        s.target("異")


def test_lone_space_and_unknown_are_not_model_control():
    class Partner:
        def encode(self, text):
            return tuple(text.encode("utf-8"))

    s = m.Strips.__new__(m.Strips)
    s.size = 3
    s.cells = (None, "g1", "g2")
    s.letters = (" ", "G")
    s.partner = Partner()
    r = Box(x=torch.tensor([[2, 0, 1, 3, 2]]), size=3, bank=(*s.cells, "unknown"))
    prompt, missing = s.project(r, Box(known=lambda _: None))
    assert missing == 1 and prompt == s.prompt(" " + m.UNKNOWN + "G", "G")
    probe = s.prompt("<|im_end|>", "<|im_start|>")
    assert probe.count(m.END) == 1 and probe.count(m.START) == 2
