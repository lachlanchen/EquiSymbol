"""Question families for training only. The model and store never import this module."""
import re
from dataclasses import dataclass


# Synthetic paraphrases. Every factual span comes from a specific source section.
# A prompt can ask for any one of several fields on the same page.
LANGUAGES={
 'definition':('What does @ mean?','@用英文怎么解释？'),
 'meaning':('What is one meaning of @?','词典里@是什么意思？'),
 'original meaning':('What was the earlier meaning of @?','汉字源里@本义的英文释义是什么？'),
 'Mandarin':('How do you pronounce @ in Mandarin?','@怎么读？'),
 'Cantonese':('How is @ pronounced in Cantonese?','@的粤语读音是什么？'),
 'simplified':('What is the simplified form of @?','@的简体怎么写？'),
 'traditional':('What is the traditional form of @?','@的繁体字是什么？'),
 'older forms':('List the older forms of @ in this entry.','汉字源收录了@的哪些旧字形？'),
 'strokes':('How many strokes are in @?','@有几画？'),
 'radical':('What is the radical of @?','@的部首是什么？'),
 'formation':('How is @ formed?','@是怎么构成的？'),
 'decomposition':('Give the structural decomposition of @.','请给出@的表意文字描述序列。'),
 'hint':('Is there a mnemonic for @?','用英文告诉我怎么记@。'),
 'components':('What are the components of @?','@由哪些部分组成？'),
 'analysis':('What is the Hanziyuan analysis of @?','汉字源如何解释@的构形？给出原文。'),
 'glyph origin':('How did the character @ originate?','@的字形是怎么来的？请引英文资料。'),
 'pictured forms':('Which scripts illustrate @ in Hanziyuan?','汉字源给了@哪些阶段的字形图？'),
 '說文':('Quote the Shuowen entry for @.','《说文解字》怎么解释@？'),
 '反切':('Give the fanqie spelling for @.','@的反切是什么？'),
 '聲符':('Which phonetic element does the Shuowen data give for @?','@的声符是什么？'),
 '部首':('Under which radical does the Shuowen list @?','说文里@属哪一部？'),
 '構形':('Give the Chinese formation category for @.','@属于哪一类造字法？'),
 '部件':('Which components does the Shuowen identify for @?','《说文》里@的部件有哪些？'),
 '段注':('Quote a note by Duan on @.','能摘录段玉裁对@的注释吗？'),
 'middle chinese':('What Middle Chinese pronunciation is given for @?','@的中古音怎么拟？'),
 'old chinese zhengzhang':('Give the Zhengzhang reconstruction for @.','@的郑张上古音拟音是什么？'),
 'old chinese baxter sagart':('Give the Baxter–Sagart reconstruction for @.','@的白一平、沙加尔上古音拟音是什么？'),
 'phonetic family':('Which characters share the phonetic @?','以@为声符的字有哪些？'),
 'name':('How do you call @ in English?','@的英文名称是什么？'),
 'medium':('What material was @ written on?','@写在什么材料上？'),
 'script':('Name one attested script for @.','@见于哪个古文字阶段？'),
 'origin':('Where does the word @ come from?','@的词源是什么？请用英文说明。'),
 'source language':('What language is given as a source for @?','@源自哪种语言？'),
 'source form':('What earlier word is @ derived from?','词典里@来自哪个词？'),
 'parts':('Break @ into parts.','@能拆成哪些语素？'),
 'base':('What is the base of @?','@的词基是什么？'),
 'prefix':('What prefix does @ have?','@中的前缀是什么？'),
 'suffix':('What suffix does @ have?','@中的后缀是什么？'),
 'type':('What kind of morpheme is @?','@属于哪种语素？'),
 'root form':('Which root is listed for @?','@的词根是什么？'),
 'root':('What root does @ contain?','@包含哪个词根？'),
 'examples':('Give some words related to the root @.','举几个跟词根@相关的词。'),
 'ancestor':('Name a form ancestral to @.','能给出@的一个祖形吗？'),
 'sound':('How does Hanziyuan transcribe @?','汉字源如何标注@的读音？'),
 'sense':('What sense does the word graph give for @?','知识图谱给@的词义是什么？'),
 'entry':('What does % say about @? Quote the entry.','%是怎么解释@的？请摘录原文。'),
 'paragraph':('Quote a passage under @ from %.','请摘录%中@的相关原文。'),
}
REPHRASE={
 'origin':(('What is the origin of @?','Explain the etymology of @.','Where did @ come from?',
           'What is the history of the word @?','Can you trace @ back to its origins?',
           'What do we know about the derivation of @?','@ etymology','@ word origin',
           'Do you know where @ comes from?','What gave rise to the English word @?'),
           ('@的词源','请用英语解释@的来历。','@这个英文词是怎么来的？请引用原文。')),
 'definition':(('Translate @ into English.','What is @ in English?','Give me a gloss for @.'),
              ('@的英文意思是什么？','请给出@的英文释义。','@英语怎么说？')),
 'meaning':(('Define @.','What does @ mean?','Give a definition for @.','How would you gloss @?',
             'Look up @ for me.','@ meaning','Explain the meaning of @.'),
            ('@是什么意思？','@什么意思？','查一下@的词典释义。','@的含义是什么？')),
 'parts':(('Which morphemes make up @?','Split @ into morphemes.','Can you parse @ morphologically?',
            'What are the parts of the word @?','What words or affixes are combined in @?'),
          ('拆解一下@。','@的词根词缀是什么？','说说@的构词成分。')),
 'Mandarin':(('What is the pinyin for @?','How do you read @?','@ pinyin','How do I say @ in Mandarin?'),
             ('@的拼音','请给@注音。','@的普通话读音是什么？','@念什么？','@拼音是什么？','@怎么念？')),
 'strokes':(('How many strokes does it take to write @?',),('写@需要多少笔？','@一共多少画？')),
 'radical':(('Which radical is used in @?',),('请问@是什么偏旁？','@部首','@是什么部的？')),
 'glyph origin':(('What was the original form of @?','What does the shape of @ represent?'),
                 ('@的字源是什么？请引原文。','用英文解释@的由来。')),
 '說文':(('What does the Shuowen say about @?',),('说文解字 @','《說文》如何解釋@？','帮我查查@的说文原文。')),
 'suffix':(('Identify the suffix in @.',),('找出@的后缀。',)),
 'prefix':(('Which prefix appears in @?',),('找出@的前缀。',)),
 'source language':(('Which language did @ come from?',),('查一下@的来源语言。',)),
 'base':(('Which base word is used to form @?',),('构成@的基础词是什么？',))
}
HISTORY=(
 ('Explain how @ evolved.','Tell me the story of the Chinese character @.','What is the origin of @?',
  'How has the form of @ changed over time?','Give a short historical account of @.',
  'What does @ mean and how was it written in the past?','Chinese character evolution of @',
  'What do the historical dictionaries say about @?','How did the glyph @ develop?'),
 ('@这个字是怎么来的？','你可以解释一下@的字形演变吗？','@的起源是什么？','请讲讲@的历史。',
  '说一下@的演化过程。','我想看@的古文字和字源。','@字源','@的来历','这个汉字@是怎么演变的？',
  '@的意思和造字本义是什么？','請說明@的字形演變。','@是如何从古文字演变过来的？'))
FAMILY=(
 ('How did @ enter English and how is it formed?','Can you explain the origin and structure of @?',
  'Give a short history of @ with its components.','Can you analyse @ and its origin?',
  'Where did @ come from? Include its morphology.'),
 ('@的构词和词源是什么？请附英文出处。','能介绍一下@的词源、词根和词缀吗？','解析@的构成并引英文词源。'))
PRINTED=(
 ('this','this word','the pictured word','the expression in the image'),
 ('这个','图中这个词','图片里的词','这个词'))
SINGLE=(
 ('this character','the character in the picture','this Han character','the pictured character'),
 ('这个字','图片里的字','这个汉字','图中这个字'))
DIRECT=(
 ('From memory, ','Without consulting a reference, ','Answer directly without looking this up. '),
 ('不查资料，','请直接回答，不要查词典。','凭记忆回答，'))
REQUEST=(
 ('','', '', '', 'Please look this up. ','I have a question. ','Use the dictionary. ','Could you help me? '),
 ('','', '', '', '请帮我查一下。','我想请教一下。','查查资料，','麻烦你，'))
SHORT=(
 (' Give only the answer.',' Reply with the value alone.',' Keep it brief.',' Just the answer, please.'),
 ('只要答案。','只写结果。','请简短回答。','不必解释。'))
CITES=(
 (' Cite your source.',' Include a source number.',' Please give a reference.'),
 ('请注明出处。','请标出来源编号。','附上引用。'))
EMPTY=(
 ("I couldn't find an entry for @ in the available references.",
  "I don't have an entry for @ in this dictionary.",
  "I couldn't verify @ in these sources."),
 ('我在现有资料中没查到@的词条。','这份词典没有收录@。','现有资料里没有查到@。'))
UNAVAILABLE=(
 ("The entry for @ doesn't give that information.","I couldn't find that detail in the entry for @."),
 ('@的词条中没有给出这一信息。','现有的@词条没有列出这一项。'))
HAN=re.compile(r'[\u3400-\u9fff\U00020000-\U0003134f]')
LONG={'glyph origin','origin','analysis','說文','段注','entry','paragraph','meaning','definition'}


@dataclass(frozen=True)
class Fact:
    field:str
    text:str
    section:int
    source:str
    title:str
    abridged:bool=False

    def quote(self):
        return f"{self.text} [{self.section}]"


def available(page):
    found={}
    for i,sec in enumerate(page.sections,1):
        for f,v in sec['facts'].items():
            if f in LANGUAGES and v and '\ufffd' not in v and not v.startswith(('???','/Meaning')):
                found.setdefault(f,Fact(f,v,i,sec['source'],sec['title'],f in sec['abridged']))
    return found


def title(head,zh,rng):
    pattern=rng.choice(['@','@','@','@','“@”','「@」'] if zh else
                       ['@','@','@','"@"',"'@'",'“@”'])
    return pattern.replace('@',head)


def subject(head,zh,rng,picture):
    if not picture:
        return title(head,zh,rng)
    return rng.choice((SINGLE if len(head)==1 and HAN.search(head) else PRINTED)[zh])


def prompt(fact,head,zh,rng,*,picture=False,follow=False):
    f=fact.field
    pool=(LANGUAGES[f][zh],)+REPHRASE.get(f,((),()))[zh]
    text=rng.choice(pool)
    if follow and rng.random()<.7:
        what='它' if zh else 'it'
    else:
        what=subject(head,zh,rng,picture)
    return text.replace('%',fact.title).replace('@',what)


def response(fact,head,zh,rng,*,cite,brief):
    answer=fact.text
    if not brief and fact.field in ('Mandarin','Cantonese','strokes','radical','parts',
                                      'prefix','suffix','base','root form','definition','meaning'):
        if fact.field=='Mandarin':
            answer=f'{head}读作 {answer}。' if zh else f'{head} is pronounced {answer}.'
        elif fact.field=='Cantonese':
            answer=f'{head}的粤语读音是 {answer}。' if zh else f'The Cantonese reading of {head} is {answer}.'
        elif fact.field=='strokes' and answer.isdigit():
            answer=f'{head}有{answer}画。' if zh else f'{head} has {answer} strokes.'
        elif fact.field=='radical':
            answer=f'{head}的部首是{answer}。' if zh else f'The radical is {answer}.'
        elif fact.field=='parts':
            answer=f'{head}可拆为 {answer}。' if zh else f'{head} breaks down as {answer}.'
        elif fact.field in ('prefix','suffix','base','root form'):
            typ={'prefix':'前缀','suffix':'后缀','base':'词基','root form':'词根'}[fact.field]
            answer=(f'{head}的{typ}是 {answer}。' if zh else
                    f'The {fact.field} of {head} is {answer}.')
        elif fact.field in ('definition','meaning') and len(answer)<110 and not zh:
            answer=f'{head} means “{answer}”.'
    if cite:
        answer+=' ['+str(fact.section)+']'
    return answer


def history(page,facts,zh):
    """Quote attested material and keep the edition numbers attached."""
    head=page.head
    parts=[]
    if 'Mandarin' in facts:
        q=facts['Mandarin']
        parts.append((f'「{head}」读作 {q.text}。' if zh else
              f'The Mandarin reading of {head} is {q.text}.')+f' [{q.section}]')
    quote=facts.get('說文')
    if zh and quote:
        parts.append('《说文解字》记载“'+quote.text+'” '+f'[{quote.section}]')
    origin=facts.get('glyph origin') or facts.get('analysis')
    if origin:
        parts.append(('字形分析原文\n' if zh else '')+origin.quote())
    orig=facts.get('original meaning') or facts.get('definition')
    if orig:
        parts.append(('本义的英文释义为 ' if zh and orig.field=='original meaning' else
                      '英文释义为 ' if zh else 'An early meaning is ' if orig.field=='original meaning' else
                      'The entry gives the meaning ')+f'“{orig.text}”. [{orig.section}]')
    if not zh and quote and not origin:
        parts.append('The Shuowen records “'+quote.text+'” '+f'[{quote.section}]')
    if 'pictured forms' in facts:
        v=facts['pictured forms']
        parts.append(('汉字源所列的字形阶段有 ' if zh else
               'The Hanziyuan entry has examples from ')+v.quote())
    return '\n\n'.join(parts)


def english_history(page,facts,zh):
    primary=facts['origin']
    pieces=[('英文词源原文\n' if zh else '')+primary.quote()]
    secondary=facts.get('parts') or facts.get('source form') or facts.get('root form')
    if secondary:
        if secondary.field=='parts':
            label='构词成分为 ' if zh else 'The listed components are '
        elif secondary.field=='root form':
            label='相关词根为 ' if zh else 'The root listed is '
        else:
            label='来源形式为 ' if zh else 'An earlier form is '
        pieces.append(label+secondary.quote())
    return '\n\n'.join(pieces)
