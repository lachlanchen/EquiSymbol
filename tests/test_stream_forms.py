import numpy as np
import pytest

from research.stream_forms import tokens, located, measure, place, summary, grade
from collections import Counter


def test_normalization_and_multiplicity():
    assert tokens("Ａ·b_9 A é—23") == ['a','b','9','a','é','23']
    g=measure(Counter(('a','b','a')),Counter(('a','b','b','b')))
    assert g['hits']==2 and g['precision']==.5 and g['f1']==4/7


def test_word_assignment_is_bipartite():
    # First reference can take either prediction. Second must have the left one.
    pairs=[('z',[0,1,11,3],0),('z',[0,1,3,2],0),('x',[0,8,3,11],1),('q',[7,8,10,11],1)]
    words=[('z',[1,1,4,3]),('z',[4,1,9,3]),('q',[0,6,12,14]),('x',[0,6,12,14])]
    assert located(pairs,words)==(4,0,1)
    assert located(pairs,words[1:])==(3,0,1)


def test_rotation_and_aggregates():
    frame=dict(orientation=dict(turns=1,vertical=False),deskew=0,shape=[50,100])
    src={'box':[4,12,14,22],'text':'ABC'}
    expected=[28,4,38,14]
    assert np.allclose(place(frame,frame['shape'])(src['box']),expected)
    label=dict(form=[dict(words=[src])])
    frame.update(rows=[dict(box=expected,text='abc')],text='abc',name='doc',png='p',ink=.1,elapsed=1)
    row=grade(label,frame,dict(text='xyz',png='q'))
    assert row['spatial']==row['hits']==1 and row['wrong']==0
    metrics=summary([row])
    assert metrics['f1_over_wrong']['interval']==[1,1] and metrics['micro']['spatial_recall']==1
