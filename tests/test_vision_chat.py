import base64
from io import BytesIO

from PIL import Image
import torch
from torch import nn

from radial.vision_chat import LowRankUpdate, SymbolReadout
from radial.vision_service import materialize, Turn
from research.train_vision_chat import accepted, correctness


def test_group_factorization_and_initialization():
    base=nn.Linear(12,128)
    m=SymbolReadout(base)
    x=torch.randn(2,3,12)
    assert torch.equal(base(x),m(x))
    nn.init.normal_(m.group.weight)
    nn.init.normal_(m.slot.weight)
    z=base(x).unflatten(-1,(2,64))
    h=m.down(x)
    cond=z+m.slot(h).unsqueeze(-2)
    g=cond.logsumexp(-1)+m.group(h)
    full=(g.softmax(-1).unsqueeze(-1)*cond.softmax(-1)).flatten(-2)
    torch.testing.assert_close(full,m(x).softmax(-1))
    # At neutral evidence the physical token rows all have the same mass.
    with torch.no_grad():
        base.bias.zero_()
    torch.testing.assert_close(m(torch.zeros_like(x)).softmax(-1),torch.full_like(full,1/128))


def test_zero_initial_attention_update_has_gradient():
    base=nn.Linear(7,9)
    base.requires_grad_(False)
    layer=LowRankUpdate(base)
    x=torch.randn(8,7)
    assert torch.equal(base(x),layer(x))
    layer(x).square().sum().backward()
    assert layer.up.weight.grad.abs().sum()>0


def test_image_survives_two_turns_and_plain_text_remains_plain():
    original=Image.new("RGB",(37,19),(21,64,127))
    data=BytesIO()
    original.save(data,"PNG")
    turns=[Turn(role="user",text="Describe.",image=base64.b64encode(data.getvalue()).decode()),
           Turn(role="assistant",text="Blue."),Turn(role="user",text="Translate that into Chinese.")]
    msgs,images=materialize(turns)
    assert images[0].tobytes()==original.tobytes() and len(images)==1
    assert msgs[0]["content"][0]["type"]=="image" and msgs[-1]["content"]==[{"type":"text","text":turns[-1].text}]


def test_retention_and_grading():
    base={name:{"bits":2.,"free_score_sum":20} for name in ["chart","science","translation"]}
    change={k:dict(v,bits=1.9) for k,v in base.items()}
    assert accepted(base,change)["accepted"]
    change["translation"]["bits"]=2.3
    assert not accepted(base,change)["accepted"]
    assert correctness("chart","19","20")
    assert not correctness("science","Either B or C","B")
