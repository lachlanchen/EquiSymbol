from itertools import product
import numpy as np
from research.unavailable_forms.within import compute, exact, METHODS, STAGES


def test_all_caption_gates():
    rng=np.random.default_rng(14863)
    cells=rng.integers(0,128,size=(61,3,2,5))
    cells[:,:,:,0]=128
    cells[0,:,:,0]=0
    cells[23,:,1,0]=0
    cells[:,:,1,1]=0
    cells[:,:,0,2]=0
    cells[1:,0,0,0]=2048
    x, upper, decisions, ok=compute(cells)
    assert np.flatnonzero(~ok).tolist()==[0,23]
    for k,v in enumerate(cells[ok]):
        laws=[]
        for actions in product([1,2],repeat=3):
            laws.append(sum(sum(v[i,j,a] for i,a in enumerate(actions))/v[:,j,0].sum()
                            for j in range(2))/2)
        assert abs(upper[k]-max(laws))<1e-12
        assert abs(x[k,0]-laws[0])<1e-12
        assert abs(x[k,1]-laws[-1])<1e-12


def test_no_drawings_in_cell():
    row=np.array([[[[0,0,0,0,0],[14,0,9,10,12]]]])
    a=exact(row,[STAGES[0]])
    assert 'balanced' not in a
    assert a['correct'][METHODS[-1]]==[0,12]
