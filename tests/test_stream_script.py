import io
import unittest

import numpy as np
from PIL import Image
import torch

from radial.glyph_isolation import CheckedSign,Isolation
from radial.glyph_sign import Sign,SignReader,center
from radial.glyph_script import D,Script,ScriptReader,features,decisions
from research.check_stream_script import threshold,degrade


class TestPrint(unittest.TestCase):
    @torch.inference_mode()
    def test_same_sign_probabilities(self):
        encoder=Sign(32).eval()
        x=np.random.default_rng(22).integers(256,size=(5,48,48),dtype='u1')
        y,m=features(encoder,x)
        self.assertEqual(m.shape,(5,D))
        for new,old in zip(decisions(encoder,y),encoder.scores(x),strict=True):
            self.assertTrue(torch.equal(new,old))

    @torch.inference_mode()
    def test_veto_only(self):
        net=Sign(8).eval()
        net.category.weight.zero_()
        net.category.bias.fill_(-8.)
        net.category.bias[1]=8.
        body=CheckedSign(SignReader(net,'abcdefgh',0),Isolation(262),-1.e3).eval()
        head=ScriptReader(body,Script(),-1.e3).eval()
        ink=np.eye(53,dtype=np.float32)
        expected=body(ink)
        self.assertTrue(expected)
        self.assertEqual(head(ink),expected)
        head.threshold=1.e3
        self.assertIsNone(head(ink))
        self.assertIsNone(head(ink[:5]))
        self.assertIsNone(head(np.zeros_like(ink)))
        head.train()
        with self.assertRaises(RuntimeError):
            head(ink)

    def test_threshold(self):
        rows=[dict(accepted=True,score=s,correct=False,modern=True) for s in [-.1,0.,1.,2.]]
        rows.extend([dict(accepted=True,score=.25,correct=True,modern=False),dict(accepted=False)])
        choice,curve=threshold(rows)
        self.assertEqual(choice['threshold'],.25)
        self.assertEqual(choice['correct_history'],1)
        self.assertEqual(choice['print_error'],2)
        self.assertEqual(curve[-1]['threshold'],2.25)

    def test_perturbation(self):
        pic=Image.fromarray((1-np.eye(56,dtype=np.uint8))*255)
        a=degrade(pic,'abcdef')
        self.assertEqual(a,degrade(pic,'abcdef'))
        self.assertNotEqual(a,degrade(pic,'12345'))
        p=Image.open(io.BytesIO(a))
        self.assertEqual(p.format,'JPEG')
        self.assertIsNotNone(center(1-np.asarray(p)/255.))
