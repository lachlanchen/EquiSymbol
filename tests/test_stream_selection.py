import pytest
from research.select_stream_assistant import decide,ARM,SOURCES,SETS


def fixture(nats=1.,text=2.):
    return dict(groups={name:dict(n=500,nats=nats,disabled=1.) for name in SETS},
                retained_language=dict(per_source={name:text for name in SOURCES},loss=text),
                nats=nats,disabled=1.,step=234,weights='abc')


def test_preference():
    assert decide({k:fixture() for k in ARM})['selected']=='shared'
    assert decide(dict(shared=fixture(),ordinary=fixture(.98),address=fixture(.978)))['selected']=='ordinary'
    assert decide(dict(shared=fixture(),ordinary=fixture(.98),address=fixture(.96)))['selected']=='address'


def test_limits():
    x=dict(shared=fixture(),ordinary=fixture(.85,2.11),address=fixture(.9))
    x['address']['groups']['shelf']['nats']+=.25
    x['address']['nats']+=.25/len(SETS)
    assert decide(x)['selected']=='shared'
    x['ordinary']['groups']['spans']['n']+=1
    with pytest.raises(ValueError): decide(x)
    with pytest.raises(ValueError): decide(dict(ordinary=fixture()))
    with pytest.raises(ValueError): decide(dict(shared=fixture(),ordinary=fixture(),address=fixture(float('nan'))))
