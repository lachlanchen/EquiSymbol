import random
from research.stream_scholar import menu, translate


def test_question_letters_follow_shuffled_choices():
    seen = set()
    for i in range(32):
        options,cue,label = menu(['red','green','blue'],'green',random.Random(i),0,0)
        assert options.splitlines()[ord(label)-65].endswith('green')
        seen.add(label)
        _,_,full = menu(['red','green','blue'],'green',random.Random(i),0,5)
        assert full=='green'
    assert seen==set('ABC')
    assert menu(['x','x'],'x',random.Random(5),0,0) is None


def test_working_uses_text_not_annotations():
    result = list(translate('arithmetic',dict(question='How many legs on 2 cows?',
                                              answer='They have <<2*4=8>>8 legs.\n#### 8'),random.Random(73)))
    (f,worked),(g,number) = result
    assert f==g and number[-1].text=='8'
    assert worked[-1].text=='They have 8 legs.\nAnswer: 8'


def test_real_answer_in_original_script():
    sample = dict(context=['小羊吃草。','山上有一只羊。'], question='谁吃草？', choice=['小羊','老虎'],answer='小羊')
    examples = list(translate('chinese',sample,random.Random(2)))
    assert len(examples)==3 and len({family for family,_ in examples})==1
    assert all(v[-1].text=='小羊' for _,v in examples[1:])
    assert all(any('小羊吃草' in t.text for t in chain) for _,chain in examples)
