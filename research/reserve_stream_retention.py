"""New questions about the same enrolled historical character families."""

from __future__ import annotations
from time import perf_counter
from collections import Counter
from research import reserve_stream_insertion as old
from research.emit_stream_insertion import ROSTER
from research.stream_legend import read, write, sha

ROOT = old.ROOT / "retention"
PUB = old.PUB / "retention"
PROTOCOL = "02f0b2a47dcd0a604d8f32a2acc9f1ecd25bf38c30bfac559a6a11999c2bd962"
PROMPTS = ROOT / "queries.json"
SELECTION = PUB / "selection.json"
VERIFIED = "e288ea8e9403cad9bbead5e3c04a863052d03ba172acd8211041ee7fb95de704"
FORMS = (
    "{c}是怎么来的？注上带声调的拼音，配两张图，{a}在前，{b}在后。",
    "麻烦查个字，{c}。给个带声调的拼音，讲讲来历，依次配{a}、{b}的原图。",
    "找一下“{c}”的{a}和{b}，图片按这个次序发给我，再讲字源并标注带调拼音。",
    "能不能用图说说{c}的来历呀？先{a}再{b}，把字打出来，拼音标调。",
    "我想给{c}做本字源小册子，图要先放{a}、再放{b}，字和带声调的拼音也写在旁边好吗？",
    "想看一组{a}、{b}对照图。查的字是「{c}」，解释一下来源，给出拼音和声调。",
    "先说怎么念，拼音加声调。再讲讲{c}字的由来，展示{a}之后再展示{b}，两张都要原图。",
    "字源查询：{c}。今字、拼音（含声调）、{a}原图、{b}原图。",
    "在{a}里怎么写{c}？也想看{b}。能按刚说的次序给图，配上标调拼音和一段字源解释吗？",
    "我看古书碰到个{c}字。贴一张{a}和一张{b}让我认一下，再讲为什么这样写，拼音标好声调。",
    "请把下列资料排在一起：{c}的本字、带调拼音、字源，以及{a}和{b}的图，按上述顺序。",
    "要讲这个字的历史，你能帮我吗？要点是{a}和{b}，按顺序给图。字是{c}，请附上带调拼音。",
    "手头想找{c}的字源资料，包括带声调的拼音、一幅{a}图片，接下来一幅{b}。",
    "先看{a}的图好不好？跟着给我看{b}的图。问的是{c}，还请注明拼音声调并简述来历。",
    "课堂上怎么讲“{c}”的来历比较好？附上本字、标调拼音，先配张{a}的图再来张{b}的。",
    "关于{c}，把拼音（带声调）和字源说一下。图一要{a}，图二要{b}，谢谢。",
    "{c}怎么演变的？上图，先{a}再{b}。",
    "我想看下{c}以前的写法，{a}、{b}各发一张图呗。",
    "查查{c}，给我看看{a}和{b}的原图。",
    "讲讲{c}字的历史吧，先来张{a}的，再来张{b}的。",
    "能贴图吗？{c}，{a}和{b}，就按这个顺序。",
    "给{c}配图。第一张用{a}，第二张用{b}。",
    "“{c}”在{a}中长什么样？看完再看看{b}，都想看图。",
    "查字源，图按{a}、{b}排。这次想查{c}。",
    "有{a}和{b}对照的图吗？找一个{c}给我看看。",
    "讲讲古代的{c}。能放{a}、{b}两张字形图吗？",
    "图1用{a}，图2用{b}，字是{c}。",
    "给我来一组{c}的写法，先看{a}的图，然后是{b}。",
    "帮我找找{a}的{c}和{b}的{c}，依次给图。",
    "先{a}后{b}。能把「{c}」的两个字样都贴出来吗？",
    "古人怎么写{c}，有没有图？想先看{a}再看{b}。",
    "要{c}的两幅字形，{a}排前面，{b}放在后面。",
)


def bindings():
    assert sha(PUB / "plan.md") == PROTOCOL and sha(old.PUB / "verification.json") == VERIFIED
    return dict(plan=PROTOCOL, source=sha(__file__), previous=ROSTER, review=VERIFIED)


def reserve():
    _, prev = old.verified(ROSTER)
    old.inputs(old.FIRST)
    assert sha(old.ANSWERS) == read(old.RESERVE)["answers"]
    prior = (
        set(read(old.EXCLUSIONS)["questions"])
        | set(read(old.previous.HOLD)["queries"])
        | set(map(old.h, prev))
    )
    keys = read(old.ANSWERS)["entries"]
    order = sorted(range(len(keys)), key=lambda i: old.h("retained-forms/841801/" + keys[i]["id"]))
    cases = []
    texts = []
    assert len(FORMS) == len(set(FORMS)) == 32 and not set(FORMS).intersection(old.text.FORMS)
    assert all(f.count("{c}") >= 1 and f.count("{a}") == f.count("{b}") == 1 for f in FORMS)
    for group, i in enumerate(order):
        r = keys[i]
        for form in (group % 16, 16 + ((group % 16 + group // 16) % 16)):
            for reverse in range(2):
                a, b = [old.STAGES[q["stage"]][1] for q in r["items"][:: 1 - 2 * reverse]]
                question = FORMS[form].format(c=r["raw"]["c"], a=a, b=b)
                digest = old.h(question)
                if digest in prior or len(question) > 96:
                    raise ValueError("Repeated or overlong question")
                prior.add(digest)
                cases.append(
                    dict(
                        id=len(cases),
                        family=i,
                        form=form,
                        reverse=reverse,
                        group=r["family"],
                        digest=digest,
                        images=r["targets"][:: 1 - 2 * reverse],
                    )
                )
                texts.append(question)
    assert len(set(texts)) == len(cases) == 1024
    assert set(Counter(r["form"] for r in cases).values()) == {32}
    assert set(Counter(r["family"] for r in cases).values()) == {4}
    return cases, texts, dict(Counter(k["prior"] for k in keys))


def verified(pin):
    if not pin or not __debug__ or pin != sha(SELECTION):
        raise ValueError("Require new roster pin")
    cfg = read(SELECTION)
    assert cfg["bindings"] == bindings() and sha(PROMPTS) == cfg["questions"]
    cases, texts, seen = reserve()
    assert read(PROMPTS) == texts and cfg["cases"] == cases and cfg["previous"] == seen
    return cfg, texts


def main():
    t = perf_counter()
    cg = old.cpu()
    assert not PROMPTS.exists() and not SELECTION.exists()
    cases, texts, seen = reserve()
    write(PROMPTS, texts)
    write(
        SELECTION,
        dict(
            cases=cases,
            questions=sha(PROMPTS),
            previous=seen,
            bindings=bindings(),
            cost=old.receipt(cg, t),
        ),
    )
    verified(sha(SELECTION))
    print(sha(SELECTION), flush=True)


if __name__ == "__main__":
    main()
