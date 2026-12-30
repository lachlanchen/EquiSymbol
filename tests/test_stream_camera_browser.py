from research.stream_camera import render
from PIL import Image
from io import BytesIO


def test_local_views_keep_indices_and_large_scroll():
    with render.sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            for kind in render.VIEWS:
                pg = render.open_face(browser, kind)
                sample = (
                    "Text after the 🌕  moon — including  a  gap in the line. " * 30
                )
                for text in (sample, "Which mark?"):
                    data, plane, error = render.capture(pg, text)
                    assert error is None and len(plane["boxes"]) == len(text)
                    w, scale = render.FACES[kind][:2]
                    with Image.open(BytesIO(data)) as pic:
                        assert pic.width == w * scale
                        if kind == "phone" and text == sample:
                            assert pic.height > 720 * scale, pic.size
                        assert len(pic.getcolors(100000)) > 10
                        assert all(
                            0 <= x <= pic.width and 0 <= y <= pic.height
                            for x, y, _, __ in plane["boxes"]
                        )
                pg.close()
        finally:
            browser.close()
