from pathlib import Path
from hashlib import sha256
import pytest
import torch

from radial.print_top import Press
from radial.stream_picture_check import pack, unpack

PUBLIC = Path("evidence/stream-v1/page-encoder/impressions/short/pictures")
SAMPLES = [
    (
        "bc9b9d22fcc5c281d9715168e52cadb798d29f27e089a5cb96a2bd37b4dad439",
        "e24875a3b5095e558580c4314fe5fe267d4f52ced0eb151509f67d8e3064f6a3",
    ),
    (
        "2543f1608d1986b838fdda0daad67de4ab9908eb1ff747df56f617378a86e948",
        "f20b474bc5f86ac3e9a21051405064cf7622a6629ec08203567792a5f4adfd16",
    ),
]


@pytest.fixture(scope="module")
def press():
    return Press.load()


@pytest.mark.parametrize("image,expected", SAMPLES)
def test_measured_ink(press, image, expected):
    png = (PUBLIC / (image + ".png")).read_bytes()
    assert sha256(png).hexdigest() == image
    out = press.apply(png)
    assert out.input == png
    assert torch.equal(unpack(out.sheet), unpack((PUBLIC / (expected + ".png")).read_bytes()))
    assert len(out.cells) == 1 and out.cells[0]["ties"] >= 1


def test_multiple(press):
    x = torch.randint(256, (135, 256), dtype=torch.uint8, generator=torch.Generator().manual_seed(2374))
    result = press.apply(pack(x[None]))
    ids = torch.cat([press.model.model(row).argmax(1) for row in x.split(128)])
    assert torch.equal(unpack(result.sheet)[0], press.model.pictures.tiles.index_select(0, ids))
    assert [p["winner"] for p in result.cells] == ids.tolist()
    with pytest.raises(ValueError):
        press.apply(result.sheet, batch=True)
    with pytest.raises(ValueError):
        press.apply(b"")
