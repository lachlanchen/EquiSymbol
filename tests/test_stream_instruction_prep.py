import unittest

from research.stream_instructions import Turn
from research.stream_instructions import belle,reject,pack
from research.stream_parallel import prompt,reject as deny
from research.stream_legend import ASSETS
from radial.stream_codec import StreamCodec


class InstructionPrep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec=StreamCodec.load(ASSETS/'bytes.json')

    def test_multiturn(self):
        m={'instruction':'Human: 例子  \nAssistant: answer\nHuman: another\nAssistant:',
           'input':'','output':' 好的'}
        turns=belle(m)
        self.assertEqual(turns,[Turn('user','例子'),Turn('assistant','answer'),
                              Turn('user','another'),Turn('assistant','好的')])
        self.assertEqual(pack(turns,self.codec),turns)
        self.assertEqual(pack(turns[:-1]+[Turn('assistant','行'*2000)],self.codec),turns[:2])
        self.assertFalse(belle(dict(m,instruction='Human: 例子\nHuman:')))
        self.assertFalse(pack(turns[:3],self.codec))

    def test_filter(self):
        self.assertTrue(reject([Turn('assistant','I am ChatGPT.')]))
        self.assertTrue(reject([Turn('assistant','abc@invalid.example')]))
        self.assertTrue(reject([Turn('assistant','there'*15)]))
        self.assertFalse(reject([Turn('assistant','大象有四条腿。')]))

    def test_twoway(self):
        self.assertFalse(deny('The storm is over.','暴风雨过去了。'))
        self.assertTrue(deny('Missing','missing'))
        self.assertTrue(deny('https://example.com','这是一个网站。'))
        for n in range(256):
            self.assertIn('test',prompt('zh','test',n))
            self.assertIn('你好',prompt('en','你好',n))
