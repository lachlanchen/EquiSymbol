"""Stage the web reader, with no input from evaluation text or predictions."""

import sys
from io import BytesIO
from zipfile import ZipFile, ZipInfo

from equisymbol.open_reading import bundle, desk
from . import reserve as r, study as s
from .study import c

# Authored examples for the interface. There is no bundled reply.
PRINTS = {
    "en": (
        "The reading group meets at the Green Street Library every Tuesday. On Friday the same group meets at the City Museum for a short tour.",
        "Where does the group meet on Tuesday?",
    ),
    "zh": (
        "周六上午，读书会的成员在海滨图书馆集合。下午大家一起去市博物馆参观，晚上回到学校。",
        "读书会的成员上午在哪里集合？",
    ),
}
CREDIT = [
    s.E / "ORIGINS.txt",
    s.E / "MiniLM-NOTICE.txt",
    s.L / "tiles/fonts-noto-cjk.LICENSE.txt",
    s.L / "tiles/fonts-hanazono.LICENSE.txt",
]
NOTES = "examples.zip"
APP = "read.html"


def examples():
    return {
        lang: dict(page=r.print_page(p, lang), question=r.print_page(q, lang))
        for lang, (p, q) in PRINTS.items()
    }


def archive(rows):
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        for lang, a in rows.items():
            for k, data in a.items():
                z.writestr(ZipInfo(lang + "-" + k + ".png"), data)
    return stream.getvalue()


def copy(spec, lang):
    en = spec["results"]["en"]["arms"]["print"]
    zh = spec["results"]["zh"]["arms"]["print"]
    a = str(en["exact"]) + "/" + str(en["n"])
    b = str(zh["exact"]) + "/" + str(zh["n"])
    if lang == "zh":
        return (
            "开发集上，问题与段落均为排印图片，规范化后答案完全正确的次数为英文 "
            + a
            + "、中文 "
            + b
            + "。来自 SQuAD 和 CMRC 的双问题段落，未用于本次训练。多语 MiniLM 的预训练资料可能包含原文。图片为重新排印，结果不代表手机拍照效果。"
        )
    return (
        "On paired development questions, normalized exact answers from pictured questions and passages reached "
        + a
        + " in English and "
        + b
        + " in Chinese. SQuAD and CMRC passages here were held out of this fit. Multilingual MiniLM may have encountered them earlier. These results concern fresh typesetting, with no camera photography."
    )


def main(pin):
    t, b = s.begin(
        "site",
        s.R / "site.py",
        s.R / "reserve.py",
        *desk.FILES,
        *CREDIT,
        c.check(s.path("check"), pin),
        *[x[0] for x in r.FACES.values()],
    )
    check = s.read("check", pin)
    grade = s.read("score", check["score"])
    fitted = s.read("export", grade["export"])
    engine = s.file(fitted, bundle.WORKER).read_bytes()
    s.file(fitted, bundle.MODEL)
    spec = fitted["model"]
    identity = {
        **spec,
        "file": "read-" + spec["sha"][:16] + ".eqm",
        **{lang: copy(check, lang) for lang in s.LANG},
    }
    notices = "\n\n".join(f.read_text().rstrip() for f in CREDIT) + "\n"
    demos = examples()
    data = desk.document(identity, engine, demos, notices)
    files = {}
    for k, raw in [(NOTES, archive(demos)), (APP, data)]:
        files[k] = c.install(s.W / k, lambda f: f.write(raw))
    assert c.digest(data) == files[APP]
    s.finish(
        "site",
        t,
        b,
        check=pin,
        score=check["score"],
        export=grade["export"],
        spec=identity,
        files=files,
        engine=fitted["parts"]["engine"],
        size=len(data),
        eligible=grade["quantitative_pass"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
