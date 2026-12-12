import unittest

from research.stream_reading import original,separate,choose
from research.native_copy_data import reading_request


class Reading(unittest.TestCase):
    def test_both_presentations(self):
        for lang in ('en','zh'):
            x=original('passage','question','answer',lang,2)
            self.assertEqual(x[0].text,reading_request('passage','question',lang))
            for h in range(256):
                for constructor in (original,separate):
                    t=constructor('passage','question','answer',lang,h)
                    self.assertEqual(t[-1].text,'answer')
                    self.assertEqual(t[-1].role,'assistant')
                    self.assertIn('passage',' '.join(t.text for t in t[:-1]))
                    self.assertIn('question',' '.join(t.text for t in t[:-1]))

    def test_paragraph_choice(self):
        answer='清晨'
        src='今天清晨，山里下起了大雨，两个小朋友在屋檐下等待。'
        q=dict(question='雨是什么时候下的？',question_type='ENTITY',question_id=0,
            documents=[dict(is_selected=True,paragraphs=[src])],answers=[answer])
        self.assertEqual(choose(q)[1:],(src,q['question'],answer,True))
        q['documents'][0]['is_selected']=False
        self.assertIsNone(choose(q))
        q['documents'][0]['is_selected']=True
        q['answers']=['傍晚']
        self.assertIsNone(choose(q))
