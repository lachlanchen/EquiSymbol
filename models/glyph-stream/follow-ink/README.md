# Page reader for short visual answers

[Try a response](../../../evidence/stream-v1/follow-ink/examples/printed-0.png) · [Change the passage](../../../evidence/stream-v1/follow-ink/examples/printed-1.png) · [Evaluation](../../../evidence/stream-v1/follow-ink/individual-result.json) · [Training](../../../research/follow_ink/fit.py)

The reader accepts a question and a separate page. You can type both. It learns to give a short answer in the words of the source. Its answer is a sequence of glyphs. Save the original stream to ask another question about it. For a conversation without a page the update is inactive.

From the repository root, [set up the public reader](../../../evidence/stream-v1/public-reader/) once. This example uses one RTX 4090 D. You can supply a picture of the page or replace the question with a received stream.

```python
from equisymbol.reading import Reader, open_reader
from equisymbol.visual_dialogue.fitted_page import activate

with open_reader(model="public", device="0") as base:
    reader = Reader(activate(base.model), camera=base.camera)
    turn = reader.ask(
        "How many lamps did the depot issue on Friday?",
        page="On Tuesday the depot issued 38 helmets and 71 lamps. On Friday it issued 26 helmets and 54 lamps.",
        limit=64,
    )
    print(turn.result.answer.record())
```

### Contents and intended use

The [reader weights](reader.safetensors) contain only 2,605,056 updated parameters in float32. The model still needs [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203), its processor and the public line reader. The installed system has **2,134,181,270 parameters** in total. [The manifest](fit.json) identifies the training run and the exact source and evaluation records. The loader verifies both parts before inference.

The final update learned from 1,736 English paragraphs from [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) and 1,736 Chinese paragraphs from [CMRC 2018](https://github.com/ymcui/cmrc2018), using two questions per paragraph and two presentations of each question. No original pages are contained in this directory. Consult the source projects for their terms and the base model licence. These weights are for research on short answers with an attached source. They have no training objective for extended conversation, refusal on an irrelevant page or factual verification.

On [MLQA](https://github.com/facebookresearch/MLQA) in the single-request application, the reader gave both requested strings and neither after a page exchange on 46/128 English and 12/82 Chinese articles. The images were typeset at evaluation. Confidence in photographed, handwritten or unusual pages needs separate evidence. Check the source before relying on an answer. The update often writes a plausible answer to a question the page cannot answer. The attention overlay frequently misses the relevant words even on correct replies.
