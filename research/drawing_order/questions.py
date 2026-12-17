"""Fixed scoring questions. These strings never enter learning or serving."""

ENGLISH = (
    "What did {c} look like? Write it with the tone marked in pinyin, show {a} first and {b} next, and quote the English definition of its origin.",
    "Tell me about the origin of {c}. Include the character and pinyin with tones. For the two drawings use {a} and then {b}. Can you cite the explanation in English?",
    "I want to compare two forms of {c}. Give its reading with tone, one example of {a} before one of {b}, and the English account with its source.",
    "Can I see {c}, pinyin with the tone, {a} followed by {b}, and where the character came from in the words of the English entry?",
)
CHINESE = (
    "{c}是怎么造出来的？请写出字和带声调的拼音，先放一张{a}，再放一张{b}，并引英文原文说明出处。",
    "想了解{c}的演变。请给字头和标调的拼音，按{a}、{b}的顺序各配一幅图，再附英文的字源说明和出处。",
    "可以写一下{c}和它的拼音吗？要带声调。先看看{a}，接着看{b}。请引用书里的英文来解释这个字。",
    "我在对照{c}的两种字形。给我字头、标调拼音、{a}和{b}各一例，顺序照上面写的，最后引英文原文谈它的起源。",
)
PROMPTS = (ENGLISH, CHINESE)
