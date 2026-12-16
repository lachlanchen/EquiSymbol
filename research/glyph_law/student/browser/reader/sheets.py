"""Generate the two input-only examples for the offline page reader."""

from radial.build_web_pen import HOME, signature
from research.glyph_law.student.layout.collect import print_page, typefaces

PAGES = {
    "hill": ("Sans", "Translate into English.\n山上有一座房子。"),
    "noon": ("Serif", "请翻译成中文。\nThe rain stopped at noon."),
}


def pictures():
    faces = dict(typefaces())
    for name, (font, prompt) in PAGES.items():
        picture, missing = print_page(prompt, *faces[font])
        assert not missing
        yield name, picture


if __name__ == "__main__":
    for name, picture in pictures():
        path = HOME / ("line_" + name + ".png")
        if path.exists():
            assert path.read_bytes() == picture
        else:
            path.write_bytes(picture)
        print(name, len(picture), signature(picture))
