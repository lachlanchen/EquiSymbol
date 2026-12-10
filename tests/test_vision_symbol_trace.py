import pytest
import torch
from radial.vision_symbol_trace import align,record_decisions


def test_next_token_mass_matches_flat_softmax_and_native_generation():
    head=torch.nn.Identity()
    logits=torch.tensor([[[0.,-.73,1.1,2.8,-1.2,0.1]]])
    with record_decisions(head,True,2) as rows:
        assert head(logits) is logits
    assert len(rows)==1
    r=rows[0]
    assert (r["group"],r["slot"],r["token_id"])==(1,1,3)
    assert r["token_probability"]==pytest.approx(float(logits.softmax(-1)[0,0,3]),abs=1e-7)
    assert r["group_probability"]*r["slot_given_group"]==pytest.approx(r["token_probability"],abs=1e-7)
    assert align(rows,[3])["status"]=="verified"
    assert align(rows,[4])["status"]=="unavailable"
    head(logits)
    assert len(rows)==1
