import unittest
from unittest.mock import patch

import numpy as np
from torch import nn
import torch

from radial.glyph_isolation import crop,statistics,Isolation,CheckedSign
from radial.glyph_sheet import detailed,sheet_patches
from research.calibrate_stream_isolation import cutoff,select


class Identity(nn.Module):
    def __init__(self,word):
        super().__init__()
        self.word=word

    def forward(self,ink):
        return self.word


class Route(unittest.TestCase):
    def test_padding_invariance(self):
        x=np.zeros((64,50),np.float32)
        x[25:52,28:31]=1.
        x[30:35,10:40]=.7
        y=np.pad(x,((14,91),(3,8)))
        self.assertTrue(np.array_equal(statistics(x),statistics(y)))
        for a in (x,np.rot90(x),x.T,x*0,x[10:20],np.ones((1,1),np.float32)):
            q=statistics(a)
            self.assertEqual(len(q),262)
            self.assertTrue(np.isfinite(q).all())
            self.assertTrue(np.logical_and(crop(a)[0]>=0,crop(a)[0]<=1).all())

    def test_cutoff_tie(self):
        rows=[dict(tag='multi',score=-i,accept=True) for i in range(200)]
        rows[2]['score']=rows[1]['score']
        rows.extend([dict(tag='original',accept=True,score=-10.)])
        rows+=[dict(tag='evobc',score=1,accept=True,correct=True)]*9
        rows.append(dict(tag='hanziyuan',score=-1,accept=True,correct=True))
        t=cutoff(rows)
        self.assertGreater(t,-1)
        self.assertLess(t,0)
        q=select(rows,t)
        self.assertEqual(q['printed']['post'],1)
        self.assertEqual(q['ordinary']['post'],0)
        self.assertTrue(q['pass_dev'])
        rows.append(dict(tag='hanziyuan',score=-4,accept=True,correct=True))
        self.assertFalse(select(rows,t)['pass_dev'])

    def test_veto_only(self):
        gate=Isolation(262).eval()
        x=np.zeros((18,40),np.float32)
        candidate=object()
        reader=CheckedSign(Identity(candidate),gate,.1).eval()
        with patch.object(gate,'measure',return_value=.1):
            self.assertIs(reader(x),candidate)
        with patch.object(gate,'measure',return_value=.09):
            self.assertIsNone(reader(x))
        reader=CheckedSign(Identity(None),gate,-.3).eval()
        with patch.object(gate,'measure',side_effect=AssertionError()):
            self.assertIsNone(reader(x))

    def test_large_scale(self):
        x=np.zeros((1500,900),np.float32)
        self.assertTrue(detailed(x))
        self.assertFalse(detailed(x[:100]))
        self.assertFalse(sheet_patches(x))
        x[100:1200:5,100:700]=1.
        for z in (x,x.T,np.rot90(x)):
            c=sheet_patches(z)
            self.assertTrue(4<=len(c)<=20)
            self.assertTrue(all(s.shape==(128,128) and np.isfinite(s).all() for s in c))

    def test_gradient(self):
        gate=Isolation(262)
        q=gate(torch.randn(64,262))
        q.mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in gate.parameters()))
        self.assertLess(sum(p.numel() for p in gate.parameters()),100000)
