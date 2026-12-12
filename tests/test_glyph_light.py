import unittest

import numpy as np

from radial.glyph_light import plane,level
from research.check_stream_light import close


class Light(unittest.TestCase):
    def test_flat(self):
        for shape in [(60,53),(12,64),(150,2000),(1000,1920)]:
            ink=np.zeros(shape,'f')
            ink[:,7:12]=1
            self.assertIs(level(ink),ink)
            self.assertIsNone(plane(ink))

    def test_light_plane(self):
        y,x=np.mgrid[-1:1:80j,-1:1:92j]
        paper=.17+.10*x-.06*y
        mask=(abs(x)<.06)|((abs(y)<.075)&(abs(x)<.65))
        original=(paper+mask*.59).astype('f')
        copy=original.copy()
        out=level(original)
        self.assertEqual(out.dtype,np.float32)
        self.assertTrue(np.array_equal(copy,original))
        self.assertLess(out[~mask].max(),.03)
        self.assertGreater(out[mask].min(),.95)
        self.assertTrue(np.all((out>=0)&(out<=1)))

    def test_thresholds(self):
        result={g:{'clean':dict(n=1000,exact=985,previous=990),
                   'augmented':dict(n=1000,exact=910,previous=860)} for g in ('modern','history')}
        result.update({g:{'raw':dict(previous=40,exact=40,sign=0)} for g in ('line','original','typeset')})
        self.assertTrue(close(result))
        result['original']['raw']['sign']=1
        self.assertFalse(close(result))
        result['original']['raw']['sign']=0
        result['modern']['augmented']['exact']-=1
        self.assertFalse(close(result))
