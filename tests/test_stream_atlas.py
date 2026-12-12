import numpy as np
from PIL import Image
import pytest
import torch
from torch.nn import functional as F

from radial.stream_folio import Folio,Glyph
from radial.stream_atlas import Keys,Reader,StrokeEncoder,place,normalize
from radial.stream_raster import Tiles


def ink(x):
    z=np.full((41,53),255,dtype=np.uint8)
    z[10:23,12:14]=0
    z[8:10,13:42]=0
    z[22:24,14:28]=0
    z[11+x:13+x,26:42]=0
    return Glyph.from_image(Image.fromarray(z),text='X',suggested='z')


def test_metric():
    torch.manual_seed(128)
    for n in (1,2,9,20,45,105):
        w=F.normalize(torch.randn(n,99),dim=-1)
        x=F.normalize(torch.randn(5,99),dim=-1)
        layer=Keys(w)
        z,y=layer.predict(x)
        torch.testing.assert_close(y,x.double()@w.double().T,atol=1e-12,rtol=1e-12)
        expected=y.clone()
        expected[:,n-1]+=4
        t,s=layer.predict(x,lambda a:a+4*layer.code(n-1))
        torch.testing.assert_close(s,expected,atol=1e-12,rtol=1e-12)
        assert z.shape==(5,layer.padded) and t.dtype==torch.float64
        assert s.argmax(1).tolist()==[n-1]*5
        with pytest.raises(ValueError):
            layer.predict(x,lambda a:a[:1])
        with pytest.raises(ValueError):
            layer.predict(x,lambda a:a*torch.nan)


def test_actual_ink():
    bank=Folio((ink(3),ink(8),ink(12)))
    query=Folio((ink(12),ink(3),ink(3)))
    table=Tiles.load()
    torch.manual_seed(42)
    model=StrokeEncoder('small').eval()
    x=Reader(model,views=4,tiles=table,threshold=.01)
    reader=x.bind(bank)
    answer=reader(query)
    assert answer.used==(2,0,0)
    assert answer.surface==query.strip_labels()
    assert answer.surface.project()=='\ufffc'*3
    assert Folio.join(answer.surface.pages())==answer.surface
    assert answer.receipt()['reference']==bank.fingerprint
    spoken=x.bind(bank,'Aß龍')(query)
    assert spoken.surface.project()=='龍AA'
    # Changing the values does not touch the field or the local addresses.
    assert torch.equal(answer.raw_field,spoken.raw_field)
    assert answer.words==spoken.words
    reverted=x.bind(bank,'龍BⅠ')(query)
    assert reverted.surface.project()=='Ⅰ龍龍'
    txt=Folio.typed('Aß龍',table)
    with pytest.raises(ValueError):
        x.bind(bank,txt.take([0,1]))
    new=reader(query,edit=lambda z:z+reader.keys.code(1)*5)
    assert new.used==(1,1,1)
    assert new.surface.cells[1].rgba==ink(8).rgba


def test_ties_blanks_and_rejections():
    cell=Glyph.from_image(Image.new('L',(85,41),255))
    blank=Folio((cell,))
    x=Reader(StrokeEncoder('small').eval(),threshold=1.001)
    with pytest.raises(ValueError):
        x.bind(blank)
    bank=Folio((ink(2),ink(5),ink(2)))
    reader=x.bind(bank)
    query=bank.take([2])
    assert reader(query,reject=False).used==(0,)
    assert reader(query).used==(-1,)
    assert reader(query).words==b''
    assert reader(blank,reject=False).surface==blank.strip_labels()
    with pytest.raises(ValueError):
        x.bind(bank,'aBC')
    with pytest.raises(ValueError):
        place(blank,bank,[0,1])
    sel=reader(query,reject=False,edit=lambda z:z+reader.keys.code(2))
    assert sel.used==(2,)


def test_ink_polarity_and_geometry():
    a=np.array(ink(3).original().convert('L'))
    mask=normalize(a)
    assert mask.max()==255
    assert np.array_equal(mask,normalize(255-a))
    assert np.array_equal(mask,normalize(np.pad(a,60,constant_values=255)))
    assert not normalize(np.full((29,55),0,dtype=np.uint8)).any()
    with pytest.raises(ValueError):
        normalize(np.ones((2,3),dtype='f'))


@pytest.mark.parametrize('name',['small','standard'])
def test_trainable(name):
    x=StrokeEncoder(name)
    assert sum(t.numel() for t in x.parameters())<1_600_000
    out=x(torch.rand(5,1,48,48))
    torch.testing.assert_close(out.norm(dim=1),torch.ones(5))
    out[:,0].sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in x.parameters())
