from radial.stream_shelf import Page
from research.stream_entry_pairs import ask,donors,pair,patterns


class Counter:
    def encode(self,text):
        return list(text)


def example(source,values,cut=()):
    return dict(source=source,facts=values,abridged=cut,id='fact')


def test_first_field_exclusions_and_same_family():
    chosen=Page('abc',(example('english-formation',
        {'parts':'a+b','base':'a','prefix':'q','suffix':'cdef','root form':'q'},('prefix',)),),(),'x')
    a,b=pair(chosen,'parts',Counter())
    assert a['reference']=='a+b' and b['reference']=='cdef'
    assert not pair(chosen,'books',Counter())
    assert not pair(chosen,'origin',Counter())
    assert patterns('𤈦')[0]=='hanziyuan' and 'roots' in patterns('*le-')
    assert 'affixes' in patterns('-less') and 'books' in patterns('Sunday')


def test_questions_and_exchange():
    rows=[('a',0,'w','u',('a','c')),('a',1,'x','v',('x','c')),
          ('a',2,'y','w',('a','c')),('b',3,'z','x',('d','e'))]
    assert list(donors(rows))==[2,2,0,0]
    for lang in (0,1):
        text=ask('-less','english-affix','meaning',lang)
        assert '-less' in text and 'meaning' in text and 'Wiktionary affix' in text
