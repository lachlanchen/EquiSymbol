import numpy as np
from PIL import Image
from radial.stream_locator import Spot,surface
from radial.stream_folio import Folio
from research.check_stream_locator import visual, control_count
from research.stream_localization import record,Measure


def test_wire():
    pic=Image.new('RGB',(250,280),'white')
    spots=[Spot((10,15,142,246),.99),Spot((95,3,113,224),.16)]
    f=surface(pic,spots)
    out=visual(f,pic)
    assert out['cells']==2 and out['reordered']==5 and out['sha256']==f.fingerprint
    assert visual(Folio(()),pic)['reordered']==0


def test_recount():
    rng=np.random.default_rng(932)
    def boxes(n=31):
        pt=rng.integers(0,72,size=(n,2))
        sizes=rng.integers(1,64,size=(n,2))
        for box in np.concatenate((pt,pt+sizes),axis=1):
            yield tuple(map(int,box))
    for j in range(60):
        src=dict(boxes=[dict(box=z) for z in boxes()],views={'x':(20,32,105,98)})
        props=[Spot(b,float(rng.random())) for b in boxes(50)]
        a=record('a',Image.new('L',(141,148)),[])
        b=record('b',Image.new('L',(140,140)),props)
        for cut in (.05,.2,1.):
            computed=Measure(('a',src),a,b)(cut)
            recount=control_count(a,b,src,cut)
            assert all(computed[k]==n for k,n in recount.items())
