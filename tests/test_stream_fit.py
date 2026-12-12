from dataclasses import asdict
from contextlib import nullcontext
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from radial.ink_model import restore_language
from radial.stream_language import LanguageConfig, StreamLM
from radial.stream_pointer import AddressHead
from radial.stream_codec import V, START, USER, END, ASSISTANT
from radial.stream_dialogue import ADDRESS as A, SUPERVISE as S
from research.stream_objective import AssistantFit
from research.stream_packs import pack, Material, StreamPacks, WEIGHT
from research import train_stream_assistant as train
from research.preflight_stream_assistant import difference, gradient


def test_learning_rate_and_selection():
    for shared,k,peak,last in ((True,25131,1.5e-4,4.5e-5),(False,8546,6.5e-5,8e-6)):
        schedule=[train.learning_rate(i,k,shared) for i in range(1,k+1)]
        assert np.argmax(schedule)+1==round(.02*k)
        assert max(schedule)==pytest.approx(peak)
        assert schedule[-1]==pytest.approx(last)
        assert np.all(np.diff(schedule[round(k*.02)-1:])<0)
    best={'nats':1.}
    assert train.select_shared(best,{'nats':1.02})!=best
    assert train.select_shared(best,{'nats':1.0201})==best


def toy(address):
    torch.manual_seed(632)
    cfg=LanguageConfig(depth=2,width=32,heads=4,kv=2,hidden=48,context=64,tail=13000,tail_rank=16)
    return AssistantFit(StreamLM(cfg,torch.randperm(V)),AddressHead(32,8) if address else None)


def mini():
    cases=[[START,USER,17|A,17|A,23|A,END,ASSISTANT,*([17|S]*i),END|S] for i in (1,4,10,25)]
    sizes=np.array(list(map(len,cases)))
    labs=sizes-7
    group=Material(np.array(sum(cases,[]),np.uint16),np.r_[0,sizes.cumsum()[:-1]],sizes-1,labs)
    table=StreamPacks.__new__(StreamPacks)
    table.memory=group
    table.steps=1
    table.schedule={'denominator':np.array([(WEIGHT[labs]*labs).sum()])}
    table.get=lambda i,place:pack(np.array([i]),group,place,64,64)
    return table


@pytest.mark.parametrize('address',[True,False])
def test_global_training_and_round_trip(address,tmp_path,monkeypatch):
    monkeypatch.setattr(train,'SAVE',tmp_path)
    module=toy(address)
    tables=mini()
    owner=SimpleNamespace(rank=0,world=1,device='cpu')
    with torch.autocast('cpu',enabled=False):
        train.backwards(module,tables,0,0,1,'cpu')
    original=gradient(module)
    # Emulate all-reduce only after the last microbatch on each virtual rank.
    module.no_sync=nullcontext
    reduced={}
    for rank in (0,1):
        module.zero_grad(set_to_none=True)
        train.backwards(module,tables,0,rank,2,'cpu')
        for n,v in gradient(module).items():
            reduced[n]=reduced.get(n,0)+v*.5
    assert difference(original,reduced)['relative']<2e-6
    opt=train.optimizer(module)
    train.update(owner,module,module,opt,tables,1,.0002)
    path=tmp_path/'restart.pt'
    state=dict(step=1,pins={'a':1},origin={},validation=[dict(step=1)])
    train.atomic_state(path,dict(model=module.state_dict(),optimizer=opt.state_dict(),**state))
    fresh=toy(address)
    new=train.optimizer(fresh)
    with pytest.raises(ValueError):
        train.resume(path,fresh,new,{},state['origin'])
    assert train.resume(path,fresh,new,state['pins'],{})==state
    train.update(owner,module,module,opt,tables,1,.00008)
    train.update(owner,fresh,fresh,new,tables,1,.00008)
    assert all(torch.equal(x,y) for x,y in zip(module.parameters(),fresh.parameters()))
    arm='address' if address else 'ordinary'
    export=train.export(fresh,arm,2)
    base,aux=restore_language(train.exported(arm,2),asdict(module.language.cfg),export['weights'])
    assert (aux is not None)==address
    actual=AssistantFit(base,aux)
    assert all(torch.equal(x,y) for x,y in zip(module.parameters(),actual.parameters()))
    if address:
        assert new.param_groups[-1]['scale']==3


def test_method_pins_and_rejection(monkeypatch,tmp_path):
    monkeypatch.setattr(train,'CORPUS',tmp_path)
    train.write(tmp_path/'result.json',{'dummy':True})
    pins=train.method_pins()
    monkeypatch.setattr(train,'PREFLIGHT',tmp_path/'devices.json')
    train.write(train.PREFLIGHT,{'inputs':pins,'passed':True})
    assert train.verify_preflight(pins)[str(train.PREFLIGHT)]==train.sha(train.PREFLIGHT)
    with pytest.raises(ValueError):
        train.verify_preflight({**pins,'other':'wrong'})
