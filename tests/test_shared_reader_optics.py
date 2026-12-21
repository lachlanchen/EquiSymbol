"""Unskip when the public processor is installed. Never touches a reference set."""

from pathlib import Path
import pytest
import torch
from PIL import Image

from equisymbol.visual_dialogue import (
    shared_reader as reader,
    prompt,
    ink,
    reading,
    layout,
)
from research.reading_field.fetch import SOURCE, verify, spec


@pytest.mark.skipif(
    not (SOURCE / "tokenizer.json").is_file(),
    reason="Install the 8B processor to check projection",
)
def test_same_public_picture_and_tokens():
    from transformers import AutoProcessor
    from research.ink_prediction.sources import SUFFIX

    for name, record in spec()["files"].items():
        if not name.endswith(".safetensors"):
            verify(Path(SOURCE) / name, record)
    proc = AutoProcessor.from_pretrained(SOURCE, local_files_only=True)
    assert SUFFIX == reader.SUFFIX
    image = Image.new("RGB", (321, 180), (240, 245, 250))
    sheet = reading.take(layout.Page.take(image, ()))
    assert reading.restore(sheet.assets()) == sheet
    for word in (
        "Which route continues to the harbour?",
        "哪里有木字？",
        "Cuánto cuesta el billete?",
    ):
        text = word + SUFFIX
        obj = reading.take(text)
        assert obj.lexical(proc.tokenizer) == text
        for present in (True, False):
            on, line = reader.picture_prompt(proc, sheet, obj, sight=present)
            assert (line is None) == present
            planes = [prompt.Plane.prepare(proc, image, prompt.PAGE)]
            if present:
                ref = ink.snapshot(prompt.drawable(text))
                assert obj.picture().tobytes() == ref.tobytes()
                planes.append(prompt.Plane.prepare(proc, ref, prompt.ASK))
            ids = prompt.script(
                proc.tokenizer,
                prompt.roles(text, True, present),
                [x.length for x in planes],
            )
            assert on.ids == ids
            for a, b in zip(on.planes, planes, strict=True):
                assert a.grid == b.grid
                assert torch.equal(a.values, b.values)
