from itertools import combinations
from dataclasses import replace

import pytest
import torch
from torch.nn.functional import normalize
from PIL import Image

from radial.stream_folio import Folio, Glyph
from radial.stream_optical_words import ROWS, OpticalReader, recover, encode


def test_every_label_survives_two_known_erasures():
    for i in range(ROWS):
        code = encode(i)
        assert recover(code) == i
        for lost in combinations(range(4), 2):
            assert recover(None if k in lost else v for k, v in enumerate(code)) == i
    for item in [[1, 2, 4, 5], [1, None, None, None], [192, 192, None, None], [1, 0, 193, 0]]:
        with pytest.raises(ValueError):
            recover(item)


def eyes():
    x = normalize(torch.randn(ROWS, 128, generator=torch.Generator().manual_seed(128777)))
    return OpticalReader(torch.nn.Identity().eval(), x, "".join(chr(0x10000 + i) for i in range(ROWS)))


def test_projection_does_not_change_original_even_if_the_reading_changes():
    cell = Glyph.from_image(Image.new("RGB", (28, 32), "red"), text="佯")
    sheet = Folio((cell, cell))
    data = torch.zeros((2, 384))
    reader = eyes()
    data[:, :128] = reader.bank[[123, 67]]
    result = reader.project([sheet], [data])[0]
    assert result.original is sheet and result.letters == reader.alphabet[123] + reader.alphabet[67]
    newer = reader.project([sheet], [data.flip(0)])[0]
    assert newer.letters == result.letters[::-1]
    assert newer.original.fingerprint == sheet.fingerprint
    censored = replace(newer, probability=(0.5, 0.8), rival=(0.4, 0.1)).annotated(threshold=0.61)
    assert censored.project(suggestions=True) == "\ufffc" + newer.letters[-1]
    assert (
        censored.project() == "\ufffc" * 2 and censored.strip_labels().fingerprint == sheet.fingerprint
    )


def test_reassembly_and_empty_stream():
    cell = Glyph.from_image(Image.new("RGB", (1, 1), "blue"))
    reader = eyes()
    page = Folio((cell,) * 389)
    data = torch.zeros((len(page), 384))
    data[:, :128] = reader.bank[: len(page)]
    result = reader.project([Folio(()), page], [data[:0], data], max_positions=192)
    assert result[1].letters == reader.alphabet[:389] and result[0].letters == ""
    with pytest.raises(ValueError):
        reader.project([page], [data[:2]])
    data[4, 1] = torch.inf
    with pytest.raises(ValueError):
        reader.project([page], [data])
