"""Contrasts derived entirely from the current training article."""

from __future__ import annotations
import itertools
import random
from dataclasses import dataclass

from radial.stream_edition import CAPTIONS, portfolio, entry, bind_page, bind_plain
from radial.stream_local_words import Line, Bound
from radial.stream_codec import END
from research.stream_questions import Fact
from research.stream_complete_sentences import facts
from research.stream_edition_data import references, event, wording
from research.stream_history_pairs import h
from research.stream_questions import subject, HAN


# A field name is a surface word in the training question. No such variable is
# passed to the model, to the attention computation or to either decoder.
ASK = (
    (
        ("What's the meaning?", "How was the character made?"),
        ("What does it mean?", "Where did this written form come from?"),
        ("Quote the definition.", "Quote the passage on the origin of the glyph."),
        ("Take the meaning from Unihan.", "Take the opening lines about the form from Wiktionary."),
        ("I need the English gloss.", "I need the glyph origin in English."),
        (
            "Give the English definition from Unihan.",
            "Give the first part of the Wiktionary origin note.",
        ),
        ("Use the entry's definition.", "Use the account of how it came to be written."),
        (
            "For my notes, include the word's sense.",
            "For my notes, include the background of its shape.",
        ),
        ("Add a quote about what it means.", "Add a quote explaining why it looks that way."),
        ("I also want the Unihan meaning.", "I also want the history as recorded in Wiktionary."),
        ("Tell me the definition.", "Tell me how the shape developed."),
        ("Could you cite the dictionary sense?", "Could you cite the origin of the glyph?"),
    ),
    (
        ("这个字是什么意思？", "这个字的字形有什么来历？"),
        ("顺带告诉我英文词义。", "顺带告诉我英文资料里的字源。"),
        ("想查字义。", "想查字源。"),
        ("引用 Unihan 的定义。", "引用 Wiktionary 说字源的开头一段。"),
        ("请用一条引文说明释义。", "请用一条引文说明造字说明。"),
        ("我想了解它的含义。", "我想了解它为什么是这样写的。"),
        ("再摘抄一下英文释义。", "再摘抄一下维基词典的英文字源。"),
        ("给出词典里的英文意思。", "给出维基词典关于字形起源的第一段。"),
        ("请问它是什么含义？", "请问这个字的原形是怎么回事？"),
        ("给我看一下 Unihan 的英文释义。", "给我看一下字形由来的英文记载。"),
        ("配上解释词义的英文。", "配上解释造字的英文。"),
        ("想知道字义，抄录英文原文。", "想知道字源，抄录英文原文。"),
    ),
)

FOCUS = (
    ("the definition", "the origins of the written form"),
    ("its Unihan definition", "its Wiktionary glyph origin"),
    ("its meaning", "its origin as a character"),
    ("the word sense", "the formation of the character"),
    ("the meaning of the word", "the origin of the glyph"),
    ("the dictionary gloss", "the origin of its shape"),
)
CJK = (
    ("字义", "字源"),
    ("英文定义", "字形的起源"),
    ("意思", "来历"),
    ("Unihan 英文释义", "维基词典字源"),
    ("含义", "字形由来"),
    ("释义", "造字依据"),
    ("字典定义", "文字的起源"),
)
FRAME = (
    (
        "Please show @ with its sound, the sequence of drawings and $ in English.",
        "For @ I'd like the pronunciation and every picture, together with $.",
        "What can you find on @? Include the tone, a chronological chart of it and a quote for $.",
        "Give me $ for @ together with the pictures in time order and its reading.",
        "Help with @, please. Put the pinyin, the historical forms and a passage about $ on the same page.",
        "Please illustrate @ from old to new and cite $. Can I have its pinyin as well?",
        "Could you look up @, with pictures of every stage, pronunciation, and $?",
        "I want to see $ for @. Include the historical drawings and Mandarin reading too.",
    ),
    (
        "@的拼音、历代字形和$请放在一起。",
        "请查@，读音、各时期字形和$都要。",
        "请给我看@的$，也要读音和按年代排列的字形。",
        "想请你展示@各时期怎么写，标出读音，另引$。",
        "帮忙查一下@的$吧，附拼音和每一代的字形图片。",
        "我想看看@的$。各时期的图片和拼音也附上。",
        "给@写下拼音、历代写法，引用关于$的英文。",
        "帮我看看@吧，给出$的引文，要标注拼音，配上各阶段字形。",
    ),
)
DETAIL = (
    (
        " Please quote exactly and give the entry number.",
        " Use the English original with its source number.",
        " Please include the English passage verbatim with its reference.",
        " Quote the source in English.",
        "",
    ),
    ("照录英文并标出处序号。", "引文用英文原话并带编号。", "注明文献编号，要原文。", "标清引文。", ""),
)
FULL = (
    (
        "Pronounce @ and show the entire series of earlier drawings.",
        "Show @ with the sound and one picture per period.",
        "Could you illustrate the changes in @ and add a reading?",
        "Please list all the forms of @ in historical order, plus pinyin.",
        "Look up @ for me, with its sound and the whole sequence of pictures.",
    ),
    (
        "请把@的拼音和从早到晚的各阶段图形列一下。",
        "想看看@的各代写法，请带上读音。",
        "帮我把@标上声调和历代的字形。",
        "请给出@随时间变化的字形和汉语拼音。",
        "@的读音和各时期的写法都给我看看。",
    ),
)
SHORT = (
    (
        "What's the history of @?",
        "How was @ formed?",
        "What was the original picture behind @?",
        "Can you show me how @ developed?",
        "Explain the shape of @.",
        "Trace the development of the character @.",
        "What is the etymology of @?",
        "I'd like to see @ in its older forms.",
        "Where does @ come from?",
        "Why does @ look like this?",
        "Show me the evolution of @.",
        "Tell me about the history of the character @.",
    ),
    (
        "@的起源呢？",
        "@是怎么造出来的？",
        "我想知道@的演变。",
        "@有没有更早的形体？",
        "讲讲汉字@的演变。",
        "@这个字最初是什么形状？",
        "请问@的字源是什么？",
        "@以前怎么写啊？",
        "请给我@的字形演化史。",
        "想听听@的起源。",
        "@的来历是什么？",
        "讲一下@字的发展过程。",
    ),
)
TWO = (
    (
        "For @, give {a} followed by {b} and pinyin. Cite a source.",
        "Please illustrate @ twice, starting with {a}, then {b}. Include its reading.",
        "How do you pronounce @? I'd like to see {a} first and {b} second.",
        "Put {a} before {b} in a two-picture account of @. Include the sound and a reference.",
        "I need a pair of forms for @ in this order, {a} and {b}. Give the reading and a quotation.",
    ),
    (
        "我想看@的两种写法，先看{a}，再看{b}，并标读音。",
        "查查@的历史，图片按{a}、{b}排序，附拼音。",
        "请用两张图展示@，{a}在前，{b}在后。附上读音和出处。",
        "按{a}到{b}的顺序列出@的两个字形，另写一条带出处的引文。",
        "@怎么念？图片先放{a}，后面接着放{b}。",
    ),
)


@dataclass(frozen=True)
class Material:
    kind: str
    question: str
    language: int
    prefix: str
    excerpt: str
    indices: tuple[int, ...]
    images: tuple[dict, ...]
    refs: tuple

    def pictures(self):
        return Line(
            tuple(
                v
                for j in self.indices
                for v in ("\n" + CAPTIONS[self.images[j]["stage"]][self.language] + " ", j)
            )
        )

    def blocks(self, encode):
        head = tuple(encode(self.prefix))
        pictures = tuple(self.pictures().words(encode, range(len(self.images))))
        citation = tuple(encode(self.excerpt)) if self.excerpt else ()
        return head, pictures, citation

    def bind(self, encode, page):
        title = bind_plain(encode, self.question, answer=page.head, title=True)
        supply = bind_page(encode, self.question, entry(page, self.images))
        head, pictures, citation = self.blocks(encode)
        reply = Bound(supply.prompt, head + pictures + citation + (END,), supply.objects)
        if (
            len(title.target) > 96
            or len(reply.target) > 256
            or len(title.prompt) + 95 > 1024
            or len(reply.prompt) + 255 > 1024
        ):
            return None
        return title, reply, (len(head), len(pictures), len(citation))


def pair_text(w, z, k, rng):
    note = rng.choice(DETAIL[z])
    if k % 2:
        topic = rng.choice(ASK[z])
        stem = rng.choice(FULL[z]).replace("@", w)
        sep = "" if z else " "
        first = rng.randrange(2)
        return tuple(sep.join((stem, q) if first else (q, stem)) + note for q in topic)
    t = rng.choice(FRAME[z]).replace("@", w)
    return tuple(t.replace("$", q) + note for q in rng.choice((FOCUS, CJK)[z]))


def original_field(page, f, key):
    record = page.sections[f.section - 1]
    assert record["facts"][key].startswith(f.body) and record["head"] == page.head
    return Fact(key, f.body, f.section, record["source"], record["title"], f.shortened)


def patterns(page):
    bank = portfolio(page)
    if not bank or not HAN.fullmatch(page.head):
        return
    rng = random.Random(int(h("paired-placement-1/" + page.head)[:16], 16))
    tone, meaning, origin = facts(page)
    if not tone:
        return
    sound = original_field(page, tone, "Mandarin")
    original = original_field(page, origin, "glyph origin") if origin else None
    gloss = original_field(page, meaning, "definition") if meaning else None
    older = references(page)[1]
    unmarked = original or older or gloss
    prefix = page.head + " " + tone.cite()
    for z in range(2):

        def arrange():
            images = list(bank)
            if rng.random() < 0.62:
                rng.shuffle(images)
            rev = {image["stage"]: i for i, image in enumerate(images)}
            return tuple(images), tuple(rev[item["stage"]] for item in bank)

        def render(kind, q, imgs, order, ref):
            label = "Meaning" if not z else "字义"
            if ref is not gloss:
                if ref is original:
                    label = ("Origin", "字源")[z]
                elif ref:
                    label = ref.field
            add = "\n" + label + " — " + ref.quote() if ref else ""
            return Material(kind, q, z, prefix, add, order, imgs, (sound, ref) if ref else (sound,))

        if original and gloss and original.text != gloss.text:
            for k in range(6):
                imgs, order = arrange()
                requests = pair_text(subject(page.head, z, rng, False), z, k, rng)
                yield (
                    "fact",
                    tuple(
                        render("series", q, imgs, order, c)
                        for q, c in zip(requests, (gloss, original), strict=True)
                    ),
                )
        if original:
            for q in rng.sample(SHORT[z], 3):
                imgs, order = arrange()
                w = subject(page.head, z, rng, False)
                yield "plain", (render("series", q.replace("@", w), imgs, order, original),)
        if len(bank) > 1:
            pairs = list(itertools.combinations(range(len(bank)), 2))
            rng.shuffle(pairs)
            for k in range(4):
                imgs, order = arrange()
                a, b = pairs[k % len(pairs)]
                words = [event(item["stage"], z, rng) for item in bank]
                w = subject(page.head, z, rng, False)
                frame = rng.choice(TWO[z]).replace("@", w)
                seed = rng.getstate()
                answers = []
                for ab in ((a, b), (b, a)):
                    rng.setstate(seed)
                    q = (
                        frame.format(a=words[ab[0]], b=words[ab[1]])
                        if k < 2
                        else wording(w, z, "pair", tuple(bank[j]["stage"] for j in ab), rng)
                    )
                    answers.append(render("pair", q, imgs, tuple(order[j] for j in ab), unmarked))
                yield "order", tuple(answers)
        imgs, order = arrange()
        only = rng.choice(order)
        q = wording(subject(page.head, z, rng, False), z, "single", (imgs[only]["stage"],), rng)
        yield "single", (Material("single", q, z, page.head, "", (only,), imgs, ()),)
