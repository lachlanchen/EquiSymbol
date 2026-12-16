"""Read the same public paragraph from type and unlabeled pictures.

This is an interface example selected for inspection. It does not enter
the benchmark. The questions were fixed before running the example.
"""

import json
import re
from hashlib import sha256
from pathlib import Path

import torch
from equisymbol.pooled_reader import Reader
from equisymbol.answering import AnswerPipeline

BASE = Path("models/glyph-stream/pooled-reader")
ARTICLE = Path("evidence/stream-v1/pooled-reader/preparation.md")
MODEL = "1c5b482dae1d04d9a7e78ed2ca48b31651d81a739a86d1bea140c7258e4d0c9e"
QUESTIONS = (
    "How many training examples did the teacher run cover?",
    "Which graphics card was used?",
    "How long did the projection loop take?",
)


def main():
    torch.set_num_threads(1)
    output = BASE / "example"
    output.mkdir(exist_ok=True)

    def save(label, raw):
        target = output / label
        if target.exists():
            assert target.read_bytes() == raw, label
        else:
            target.write_bytes(raw)
        return sha256(raw).hexdigest()

    reader = Reader.load(BASE / "aligned.safetensors", arm="aligned", checksum=MODEL)
    pipe = AnswerPipeline(reader)
    raw = ARTICLE.read_bytes()
    text = re.sub(
        r"\[([^\]]*)\]\([^\)]*\)",
        r"\1",
        next(s for s in raw.decode().splitlines() if s.startswith("The [teacher run]")),
    )
    source = pipe.prepare(text).working.blind().visual
    result = dict(
        article=str(ARTICLE),
        sha=sha256(raw).hexdigest(),
        text=text,
        model=MODEL,
        source_png=save("paragraph.png", source.framed()),
        questions=[],
    )
    for i, q in enumerate(QUESTIONS):
        question = pipe.prepare(q).working.blind().visual
        typed = pipe.read(q, text)
        glyph = pipe.read(question, source)
        framed = pipe.read(question.framed(), source.framed())
        assert typed.evidence.framed() == glyph.evidence.framed() == framed.evidence.framed()
        assert [x.locate(0)["position"] for x in (typed, glyph, framed)] == [
            typed.locate(0)["position"]
        ] * 3
        result["questions"].append(
            dict(
                question=q,
                question_png=save(f"question{i+1}.png", question.framed()),
                start=typed.locate(0)["position"],
                length=len(typed.evidence),
                spelling=typed.spelling().text,
                glyphs=typed.evidence.fingerprint,
                answer_png=save(f"answer{i+1}.png", typed.evidence.framed()),
            )
        )
    print(save("replay.json", (json.dumps(result, indent=2) + "\n").encode()))
    print([r["spelling"] for r in result["questions"]])


if __name__ == "__main__":
    main()
