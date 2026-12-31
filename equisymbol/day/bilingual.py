"""Visual desk link for the Joint reader. A decline carries no answer glyphs."""

from .. import bilingual_reader as language
from .desk import check

from . import workbook_models

RELEASE = getattr(workbook_models, "BILINGUAL", None)


def register():
    if RELEASE is None:
        return {}
    return {"bilingual": metadata(**RELEASE)}


def metadata(*, en=False, zh=False, receipt=None):
    hint = {
        (False, False): (
            "Try a question that could have no answer on the page.",
            "可尝试原文没有答案的问题。",
        ),
        (True, True): (
            "English and Chinese. The reader can decline when evidence is weak.",
            "支持中文和英文，证据较弱时可以弃答。",
        ),
        (True, False): (
            "English prose. Chinese remains experimental.",
            "适合英文段落，中文仍在研究中。",
        ),
        (False, True): (
            "Chinese print. English remains experimental.",
            "适合中文印刷文本，英文仍在研究中。",
        ),
    }[en, zh]
    return dict(
        title="Chinese & English · Find evidence",
        title_zh="中文和英文 · 查找证据",
        pin=language.PIN,
        previous=False,
        can_decline=True,
        research=not (en or zh),
        purpose=hint[0] + " Ask an independent question. Inspect the passage.",
        purpose_zh=hint[1] + "每个问题单独阅读，请核对原文。",
        verification=receipt,
    )


def restore():
    return language.Reader.load(
        summarize=bool(getattr(workbook_models, "BILINGUAL_FAST", False))
    )


def answer(reader, paper, question, record, cancel):
    result, view, capture = reader.read(paper, question)
    check(cancel)
    if capture is not None:
        record.add("capture", capture.stream(0, len(capture)), field=capture)
    changed = record.capture(view, len(view.question))
    selected = result.answer
    loc = []
    if selected is not None:
        loc.append(
            record.span(
                view, selected.left, selected.right, "quote", source=selected.evidence
            )
        )
        record.add("answer", selected.visual)
        if selected.visual != view.original.stream(
            selected.left, selected.right, proposed=True
        ):
            raise ArithmeticError("Spelling points to another quotation")
        if selected.visual != selected.evidence:
            record.add("original", selected.evidence)
    return dict(
        action="declined" if selected is None else "quote",
        used_previous=False,
        locations=loc,
        changed=changed,
        windows=len(view.windows),
        mass=float(selected.probability) if selected is not None else None,
        gate=dict(
            score=float(result.score),
            threshold=float(result.cutoff),
            language=int(result.language),
            empty=float(result.probability_empty),
        ),
    )
