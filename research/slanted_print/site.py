"""Optional camera in the public reader, with the same weights and actions."""

from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import sys

from equisymbol.open_reading import desk
from research.open_reading import site as parent, reserve as ink
from . import study as s, reserve
from .study import c, old

APP = "read-angle.html"
OTHER = {"en": "Where does the group meet on Friday?", "zh": "大家下午去哪里参观？"}


def words(result):
    def fraction(key):
        a = result["panels"][key]["tilted"]
        return f"{a['arms']['auto']['exact']}/{a['n']}"

    en, zh = map(fraction, s.ORIGINS)
    return {
        "en": f"Both the paragraph and the question were pictures in a test of rotated type. Normalized exact answers reached {en} in English and {zh} in Chinese. SQuAD and CMRC development passages were held out of the reader fit and used in earlier evaluations. MiniLM may have seen some of them. Rotations up to 7.5° were simulated. Complex layouts and photographed pages can fail.",
        "zh": f"在排印的段落和问题图片上，模拟最大 7.5° 的旋转，规范化后完全答对英文 {en} 题、中文 {zh} 题。SQuAD 和 CMRC 开发集的篇章未用于本次训练，以前的评估用过这些篇章。MiniLM 预训练可能接触过原文。复杂版面和实拍图片仍可能识别失败。",
    }


def illustrations():
    demos = {}
    for lang, pics in parent.examples().items():
        angle = 3 if lang == "en" else -5
        demo = {}
        for field, raw in pics.items():
            buf = BytesIO()
            reserve.turned(raw, angle if field == "page" else -angle).save(
                buf, format="PNG"
            )
            demo[field] = buf.getvalue()
        demos[lang] = demo
    return demos


def compose(spec, worker, images, notices):
    """Expose the correction on each image, even if it is zero."""
    html = desk.document(spec, worker, images, notices).decode()
    one = s.code.one
    before = html.split("<script>")[-1].split("</script>")[0]
    after = one(
        before,
        '$("tokens").hidden = !!r.proposed.objects;',
        """
    const dy=r.p.tilt?.d, dq=r.q?.tilt?.d;
    const moved=[];
    if(dy!==undefined) moved.push(T("Page","原文")+" "+dy+" px");
    if(dq!==undefined) moved.push(T("Question","问题")+" "+dq+" px");
    if(moved.length) $("why").textContent+=" "+T("Line correction","横排校正")+" · "+moved.join(" / ");
    $("tokens").hidden = !!r.proposed.objects;""",
    )
    after = one(
        after,
        "compute_ms: Object.fromEntries(",
        """column_shift_px: {page:r.p.tilt?.d??null, question:r.q?.tilt?.d??null},
        compute_ms: Object.fromEntries(""",
    )

    def digest(value):
        return b64encode(sha256(value.encode()).digest()).decode()

    for a, b in (
        (before, after),
        (digest(before), digest(after)),
        ("Read · EquiSymbol", "Tilted print · EquiSymbol"),
        ("Answers in the original ink", "Read tilted print"),
        ("从原文中找答案", "从倾斜的原文中找答案"),
        (
            "Give the reader a passage in English or Chinese. It selects a reply and returns the marks it read.",
            "Use a paragraph or a photo of horizontal print. The reader checks the angle of each picture and quotes from the original.",
        ),
        (
            "给出一段中英文文字或图片。模型从原文中选出回答，并交还相应字形。",
            "输入段落或横排文字图片。模型会自动检查每张图的倾角，再从原图截取回答。",
        ),
    ):
        html = one(html, a, b)
    return html.encode()


def main(pin):
    t, b = s.begin(
        "site",
        s.R / "site.py",
        s.R / "reserve.py",
        old.R / "site.py",
        old.R / "reserve.py",
        *desk.FILES,
        *parent.CREDIT,
        *(x[0] for x in ink.FACES.values()),
        c.check(s.path("audit"), pin),
    )
    audit = s.read("audit", pin)
    score = s.read("score", audit["score"])
    assert audit["decision"] == score["decision"]
    proof = s.read("verification", score["verification"])
    plans = s.read("reservation", proof["reservation"])
    model = old.read("export", s.EXPORTED)["model"]
    spec = dict(**model, file="read-" + model["sha"][:16] + ".eqm", **words(score))
    worker = s.code.js()
    assert c.digest(worker) == plans["camera"]
    notices = "\n\n".join(f.read_text().rstrip() for f in parent.CREDIT) + "\n"
    images = illustrations()
    page = compose(spec, worker, images, notices)
    files = {}
    for name, raw in ((APP, page), (parent.NOTES, parent.archive(images))):
        files[name] = c.install(s.W / name, lambda f: f.write(raw))
    s.finish(
        "site",
        t,
        b,
        files=files,
        spec=spec,
        audit=pin,
        score=audit["score"],
        outputs=proof["outputs"],
        reservation=proof["reservation"],
        engine=c.digest(worker),
        size=len(page),
        eligible=score["decision"]["optional"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
