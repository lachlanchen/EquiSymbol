from radial.stream_shelf import Page
from radial.stream_dialogue import encode_turn,split_request
from research.stream_dictionary_chat import episodes
from research.stream_shelf import ASSETS,StreamCodec


def data(head):
    one=dict(head=head,id='v1',location='alpha',source='book',title='Source A',
             facts={'Mandarin':'shān','strokes':'3','definition':'mountain'},abridged=[])
    two=dict(head=head,id='v2',location='beta',source='book',title='Source B',
             facts={'analysis':'A line of peaks.','說文':'象形。'},abridged=[])
    return Page(head,(one,two),(), 'family')


def test_lookup_is_the_same_for_every_question_and_both_languages():
    codec=StreamCodec.load(ASSETS/'bytes.json')
    p=data('山')
    rows=list(episodes(p.head,p,True))
    assert rows==list(episodes(p.head,p,True))
    assert sum(g=='han-history' for g,_ in rows)==2
    sources=set()
    for k,turns in rows:
        assert turns[-1].role=='assistant'
        for i,x in enumerate(turns):
            if x.role=='lookup':
                assert split_request(codec,encode_turn(codec,x)[1:])==(p.head,'entry')
                assert turns[i+1].role=='source'
                sources.add(turns[i+1].text)
            if k=='han-history' and x.role=='assistant':
                assert 'A line of peaks. [2]' in x.text
    assert sources=={p.text(),'∅'}
    assert any(g=='reading-follow' and len([x for x in turns if x.role=='assistant'])==2
               for g,turns in rows)


def test_no_origin_made_up_when_unsupported():
    p=data('耳')
    p=Page(p.head,p.sections[:1],(),p.group)
    assert not any(g=='han-history' for g,_ in episodes(p.head,p))
