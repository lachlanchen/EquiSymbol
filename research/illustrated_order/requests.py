"""Previously unused prompts, evaluated in both directions on each photograph."""

from hashlib import sha256

QUESTIONS = {
    "en": (
        (
            "What were all the forms of {h}, from the earliest one onwards?",
            "I'm looking for a timeline of {h}. Can you show the forms in chronological order?",
            "How was {h} written as time went by? Please include every stage.",
            "I'd like to see the full history of {h} in pictures, oldest form first.",
            "Can you show the evolution of {h} across the different periods?",
            "Show every historical way to write {h}, starting at the beginning.",
            "Could I see {h} through the ages, with earlier forms on the left?",
            "Please take me through all the old versions of {h} from start to finish.",
        ),
        (
            "Could you show all the forms of {h}, from newest back to oldest?",
            "Walk me backwards through the history of {h}, please.",
            "How was {h} written through the centuries? Put the earliest version last.",
            "I'd like to see every version of {h} in reverse order of age, newest first.",
            "Show the evolution of {h} going back from the last period to the first.",
            "List all the historical drawings of {h} with later forms on the left.",
            "Please start from the latest examples and go back through the forms of {h}.",
            "I want a reverse timeline of the different ways of writing {h}.",
        ),
    ),
    "zh": (
        (
            "能不能从最早的一种写法开始，列出{h}的历代字形？",
            "我想了解{h}的字形一路是怎样演化的，能给我看全套图吗？",
            "{h}在各个时代写成什么样？按先后顺序来。",
            "请顺着时间往后排，把{h}的古文字形都展示出来。",
            "帮我看看{h}从最初到后来的各种字形。",
            "麻烦把{h}的演变历程用一排图表示出来。",
            "各时期的{h}能不能依时间先后排在一起？",
            "想看{h}字的演化图，从古代开始排。",
        ),
        (
            "请把{h}历代的写法从新到旧排一下。",
            "能否从最后的写法开始，倒着看{h}的整个演变过程？",
            "{h}的历史字形有哪些？请把最古老的放在末尾。",
            "我想看{h}在各个时期怎么写，先给我年代晚的。",
            "麻烦从近到远列举{h}各阶段的字形。",
            "从后往前看，{h}字的写法一路有哪些变化？",
            "我想倒过来看看{h}的全部字形演变图。",
            "给我一套{h}的历代图，左边放后期的写法。",
        ),
    ),
}


def rank(text):
    return sha256(("illustrated-order/1200378/" + text).encode()).hexdigest()


def ask(head, key, lang, backward):
    group = QUESTIONS[lang][int(backward)]
    n = int(rank(f"query/{key}/{lang}/{int(backward)}"), 16)
    return group[n % len(group)].format(h=head)
