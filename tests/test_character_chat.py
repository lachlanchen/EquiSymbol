import pytest
import torch

from radial.character_chat import CHARACTER, CharacterDocumentChat, Switch
from radial.formation_intent import FormationChoice, terms
from PIL import Image


def test_specialist_scope_resets_after_an_exception():
    core = Switch(torch.nn.Identity(), torch.nn.ReLU())
    x = torch.tensor(-1.)
    with pytest.raises(ValueError), CharacterDocumentChat.character_scope(True):
        assert core(x).item()==0.
        with CharacterDocumentChat.character_scope(False):
            assert core(x).item()==-1.
        raise ValueError("failed request")
    assert not CHARACTER.get() and core(x).item()==-1.


def test_question_representation_and_no_image_preserve_ordinary_chat():
    assert "sound change" in terms("Sound change") and "ound" not in terms("sound change")
    assert "形旁" in terms("问形旁")
    selector=FormationChoice(dict(terms={"script":[1.,2.]},bias=-1.,threshold=0.,
                                  layout=dict(weights=[0.]*625,bias=1.)))
    prompt=lambda s:[dict(role="user",content=[dict(type="text",text=s)])]
    page=Image.new("RGB",(10,10),"white")
    assert selector.choose(prompt("Script"),[page])
    assert not selector.choose(prompt("Script"),[])
    assert not selector.choose(prompt("Calculate"),[page])
