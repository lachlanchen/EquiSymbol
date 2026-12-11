"""Verify the two full reading epochs and the supervised answer positions."""
import numpy as np
import torch

from radial.native_glyph import Config, NativeGlyphLM
from research.train_native_grounded import answer_loss, indexed_answers, reading_schedule


def test_both_epochs_retain_partial_batches():
    plan = reading_schedule(65)
    english = [ids.tolist() for language, ids in plan if language == "en"]
    assert len(english) == 6
    for epoch in (english[:3], english[3:]):
        assert sorted(i for batch in epoch for i in batch) == list(range(65))
    assert sum(name == "zh" for name, _ in plan) == 3


def test_packing_masks_prompts_and_includes_stop():
    data = np.asarray([1,100,2,1,90,94,2,1,88,2,1,55,2],dtype=np.uint16)
    x,y,_ = indexed_answers(data, [(0,4,3,"en"),(7,4,2,"zh")])
    assert x.tolist() == [[1,100,2,1,90,94],[1,88,2,1,55,0]]
    assert y.tolist() == [[-100,-100,-100,90,94,2],[-100,-100,-100,55,2,-100]]


def test_per_question_loss_equals_average_of_single_answer_costs():
    torch.manual_seed(7091)
    model = NativeGlyphLM(Config(width=32,layers=1,heads=4,rank=8))
    x = torch.tensor([[1,200,24,2],[1,204,15,40]])
    y = torch.tensor([[-100,18,2,-100],[-100,-100,-100,2]])
    hidden = model.hidden(x)
    combined = answer_loss(model, hidden, y, True)
    separate = torch.stack([answer_loss(model, h[None], t[None], True) for h,t in zip(hidden,y)])
    torch.testing.assert_close(combined,separate.mean())
    combined.backward()
    assert model.layers[0].qkv.weight.grad.abs().sum() > 0
