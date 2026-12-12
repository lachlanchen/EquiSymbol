import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from radial.glyph_sign import Sign,SignReader,center,outline,PRINT
from research.train_stream_sign import permutations,mesh,jitter
from research.evaluate_stream_sign import precision_choice,dice_scores


class SignTest(unittest.TestCase):
    def test_position_and_aspect(self):
        x=np.eye(23,dtype=np.float32)
        a,bb=center(x)
        b,bb2=center(np.pad(x,((10,3),(2,13))))
        self.assertEqual(bb,(0,0,23,23))
        self.assertEqual(bb2,(2,10,25,33))
        self.assertTrue(np.array_equal(a,b))
        self.assertEqual(len(outline(a)),128)
        self.assertIsNone(center(np.zeros_like(x)))

    def test_all_historic_and_repeat(self):
        targets=np.repeat(np.arange(3),[1,3,14])
        a=permutations(targets,44,6,16)
        self.assertTrue(np.array_equal(a,permutations(targets,44,6,16)))
        self.assertEqual(sorted(a[:,:10].ravel()[:18]),list(range(18)))
        self.assertLess(a[:,:12].max(),18)
        self.assertLess(a[:,12:].max(),44)

    def test_reject_print_or_overwide(self):
        model=Sign(6)
        reader=SignReader(model,'abcdef',.20).eval()
        image=np.eye(28,dtype=np.float32)
        scores=[torch.tensor([.61]),torch.arange(5)[None],torch.ones(1,5),torch.eye(9)[0:1]]
        with patch.object(model,'scores',return_value=scores):
            self.assertEqual(reader(image).prediction,'a')
            self.assertIsNone(reader(np.ones((100,10))))
            scores[-1]=torch.eye(9)[PRINT:PRINT+1]
            self.assertIsNone(reader(image))
            scores[0][0]=.199
            scores[-1]=torch.eye(9)[1:2]
            self.assertIsNone(reader(image))

    def test_cutoff(self):
        def entry(correct,score):
            return dict(eligible=True,confidence=score,correct=correct,basematch=False)
        hist=[entry(True,.32),entry(True,.32),entry(False,.18)]
        self.assertEqual(precision_choice(hist,[entry(False,.10)]),.181)
        self.assertIsNone(precision_choice(hist,[entry(False,.40)]))
        self.assertIsNone(precision_choice(hist,[entry(False,.32)]))
        hist=[{**r,'basematch':True} for r in hist]
        self.assertIsNone(precision_choice(hist,[entry(True,.0)]))

    def test_dice_tie(self):
        q=torch.tensor([[0.,1.,1.]])
        t=torch.tensor([[0.,1.,0.],[1.,1.,1.],[1.,1.,1.]])
        d=dice_scores(q,t,t.sum(1))
        self.assertEqual(d.argmax(1)[0].item(),1)
        self.assertAlmostEqual(float(d[0,1]),.8)
        self.assertAlmostEqual(float(d[0,0]),2/3)

    def test_finite_update(self):
        x=jitter(torch.rand(6,1,48,48),mesh('cpu'))
        net=Sign(35)
        scores,heads=net(x)
        loss=cross_entropy(scores,torch.arange(6))+cross_entropy(heads,torch.arange(6))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
        self.assertTrue(0<=x.min()<=x.max()<=1)
