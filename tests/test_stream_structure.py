import hashlib
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from radial.stream_codec import StreamCodec
from radial.stream_focus import N_FEATURES,describe
from radial.stream_structure import Structure,geometry,AUGMENTED
from research.train_stream_structure import components


def test_component_closure():
    rows=[dict(group=i//2,page=i,qhash=(2 if i==1 else i),id=f'{i:064x}') for i in range(8)]
    rows[5]['page']=3
    a,b=components(rows)
    assert len(set(a[:6]))==len(set(b[:6]))==1
    assert a[6]==a[7]!=a[5]
    assert components(rows[::-1])==(a[::-1],b[::-1])


@pytest.mark.parametrize('raw',['\n'*300,'🐦'*999,'hello','牛年\n\n'+'where? animal. '*108,' '+('球。。\r\n'*300)])
def test_feature_equivalence_and_export(tmp_path,raw):
    torch.set_num_threads(1)
    codec=StreamCodec.load('models/glyph-stream/bytes.json')
    x=codec.project(raw)
    q='牛在哪？ animal?'
    view=describe(x,q)
    m=geometry(x,view,q)
    assert m.shape==(len(view.features),AUGMENTED)
    np.testing.assert_array_equal(m[:,:N_FEATURES],view.features)
    assert np.isfinite(m).all()
    net=Structure().eval()
    assert sum(t.numel() for t in net.parameters())<20000
    path=tmp_path/'structure.safetensors'
    save_file(net.state_dict(),str(path))
    saved=Structure.load(path,hashlib.sha256(path.read_bytes()).hexdigest())
    window=net.locate(codec,x,q)
    assert window==saved.locate(codec,x,q)
    assert raw[window.start:window.stop]==window.text
    assert window.tokens<=640
    if len(x.ids)<=640:
        assert window.text==raw and window.method=='full'
    else:
        assert 0<window.share<=1
        with pytest.raises(ValueError):
            net.locate(codec,x,'')
