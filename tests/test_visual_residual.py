from types import SimpleNamespace as NS
import torch
from torch import nn
from radial.long_vision import LongVisionChat
from radial.visual_residual import VisualResidualChat


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.original = nn.Identity()

    def forward(self, x):
        return self.original(x) + 1


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = Residual()
        self.embedding = Residual()
        self.lm_head = Residual()
        self.lm_head.capture = False
        layer = NS(self_attn=NS(q_proj=self.proj, v_proj=nn.Identity(), o_proj=nn.Identity()), mlp=NS(down_proj=nn.Identity()))
        self.model = NS(language_model=NS(layers=[layer]))

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, x, pixel_values=None):
        return self.lm_head(self.proj(self.embedding(x)))

    def generate(self, x, pixel_values=None, fail=False):
        if fail:
            raise ValueError("fixture")
        return [self(x, pixel_values=pixel_values).item(), self(x).item()]


def test_image_scope_includes_cached_steps_and_resets(monkeypatch):
    import pytest
    monkeypatch.setattr(LongVisionChat, "__init__", lambda self,*args:setattr(self,"model",Tiny()))
    model=VisualResidualChat("cpu",None,None).model
    x=torch.zeros(1)
    assert model.generate(x)==[0,0]
    assert model.generate(x,pixel_values=x)==[3,3]
    with pytest.raises(ValueError):
        model.generate(x,pixel_values=x,fail=True)
    assert model(x).item()==0
    assert model(x,pixel_values=x).item()==3
