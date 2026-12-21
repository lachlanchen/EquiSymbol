from io import BytesIO
from PIL import Image
import pytest
from equisymbol.visual_dialogue import ink, transfer_amounts as a


@pytest.mark.parametrize(
    "kind,mode",
    [
        ("PNG", "RGBA"),
        ("PNG", "RGB"),
        ("PNG", "P"),
        ("JPEG", "RGB"),
        ("WEBP", "RGBA"),
        ("PNG", "transparent"),
        ("PNG", "oriented"),
    ],
)
def test_geometry(kind, mode):
    p = Image.new("RGBA", (37, 21), (255, 0, 18, 255))
    p.putpixel((13, 4), (1, 128, 2, 125))
    opts = {}
    if mode == "transparent":
        opts["transparency"] = (255, 0, 18)
    if mode == "oriented":
        tags = Image.Exif()
        tags[274] = 8
        opts["exif"] = tags.tobytes()
    f = BytesIO()
    p.convert(mode if mode in {"RGBA", "RGB", "P"} else "RGB").save(f, kind, **opts)
    before = ink.photo(f.getvalue())
    after = a.photo(f.getvalue())
    assert after.mode == before.mode == "RGB" and after.size == before.size
    assert before.tobytes() == after.tobytes()


def test_degenerate():
    for bad in (None, b"", b"not an image"):
        with pytest.raises(ValueError):
            a.photo(bad)
