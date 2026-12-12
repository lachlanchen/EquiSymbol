import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from radial.stream_dialogue import *
from radial.stream_codec import StreamCodec
from research.stream_turns import (ASSETS,Writer,key,split_group,read_tokens,read_index,valid,MAX)


class TestDialog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec=StreamCodec.load(ASSETS/'bytes.json')
        cls.turns=[Turn('user','请读 <READ>🚀.'),Turn('image','小舟'),
                   Turn('lookup','舟','original meaning'),Turn('source','舟\nboat'),
                   Turn('assistant','小舟')]

    def test_grammar(self):
        raw=encode_turn(self.codec,self.turns[0])
        self.assertNotIn(READ,raw)
        lookup=encode_turn(self.codec,self.turns[2])
        self.assertEqual(split_request(self.codec,lookup[1:]),('舟','original meaning'))
        with self.assertRaises(ValueError):
            split_request(self.codec,[READ,*self.codec.encode('舟'),FORM,END])
        with self.assertRaises(ValueError):
            split_request(self.codec,lookup[1:-1])
        self.assertTrue(valid('h\né\t𠮷'))
        self.assertFalse(valid('\0'))

    def test_frame_and_masks(self):
        a,p=input_frame(self.codec,self.turns[:-1])
        b=[START]
        for t in self.turns:
            b.extend(encode_turn(self.codec,t,flags=True))
        self.assertEqual([v&ID_MASK for v in b[:len(a)]],a)
        self.assertEqual(self.codec.decode([i for i,ptr in zip(a,p) if ptr]),'请读 <READ>🚀.小舟舟\nboat')
        self.assertEqual([v&ID_MASK for v in b if v&SUPERVISE],
           [READ,*self.codec.encode('舟'),FORM,*self.codec.encode('original meaning'),END,*self.codec.encode('小舟'),END])
        self.assertFalse(any((v&ADDRESS) and (v&SUPERVISE) for v in b))

    def test_roundtrip_sample(self):
        with TemporaryDirectory() as tmp, ExitStack() as fds:
            owner=SimpleNamespace(folder=Path(tmp),guard=SimpleNamespace(blocked=lambda turns: ''),fds=fds)
            w=Writer('group',self.codec,owner)
            self.assertTrue(w.add('original','source',self.turns))
            self.assertFalse(w.add('dup','source',self.turns))
            self.assertFalse(w.add('bad','source',self.turns[:-1]+[Turn('assistant','different')]))
            self.assertFalse(w.add('long','source',self.turns[:-1]+[Turn('assistant','大'*4000)]))
            fds.close()
            path=w.folder
            split=split_group(key('source'))
            a=read_index(path,split)
            b=read_tokens(path,split)
            self.assertEqual(len(a),1)
            self.assertEqual(int(a[0]['n']),len(b))
            self.assertEqual(int(a[0]['loss']),np.count_nonzero(b&SUPERVISE))
            self.assertEqual(a[0]['source'].tobytes(),key('original'))
            self.assertEqual(w.summarize()['removed']['of which conflicting replies'],1)
