import numpy as np
import pytest

from radial.stream_codec import END,START,USER,ASSISTANT,READ,FORM,PICTURE,SOURCE
from radial.stream_dialogue import SUPERVISE as S, ADDRESS as A
from research.stream_episodes import flags,final_dedup,PAIR,key


def test_duplicate_groups():
    parts=[('a','b'),('a','c'),('z','b'),('a','b'),('z','b'),('y','z'),('r','a')]
    pairs=np.asarray([(key(c),key(r)) for c,r in parts],PAIR)
    reason,groups=final_dedup(pairs)
    assert reason.tolist()==[2,2,0,2,1,0,0]
    assert groups==1


def scan(*rows):
    return flags(np.array(sum(rows,[]),'<u2'),np.array([len(r) for r in rows],'<u2'),
                 np.array([sum(bool(x&S) for x in r) for r in rows],'<u2'))


def test_episode_structure():
    a=[START,USER,1|A,END,ASSISTANT,5|S,END|S]
    b=[START,PICTURE,7|A,END,USER,4|A,END,ASSISTANT,6,END,
       USER,4|A,END,ASSISTANT,READ|S,7|S,FORM|S,8|S,END|S,
       SOURCE,11|A,END,ASSISTANT,8|S,END|S]
    counts,ends=scan(a,b)
    assert counts.tolist()==[1,3]
    assert ends.tolist()==[5,15,21,30]
    for i,sub in ((2,7),(8,6|A),(20,11|S),(17,8|A),(24,END),(16,7|S),(18,END)):
        bad=b.copy()
        bad[i]=sub
        with pytest.raises(AssertionError):
            scan(a,bad)
