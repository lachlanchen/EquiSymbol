"""Exercise the two-photo browser check without a trained writer."""

from io import BytesIO
from PIL import Image
import pytest
from radial.stream_folio import Glyph
from test_ink_studio import Identity, desk


def test_two_original_images(tmp_path, monkeypatch):
    pytest.importorskip("playwright.sync_api")
    from research.ink_studio import notes

    class OneMark(Identity):
        def prepare(self, *parts):
            def image(x):
                if isinstance(x, bytes):
                    with Image.open(BytesIO(x)) as im:
                        return Glyph.from_image(im)
                return x

            return super().prepare(*(image(x) for x in parts))

    binding = dict(entries=0, weights="test")
    instance = desk.Workspace(None, binding, restore=lambda _: OneMark())
    private = tmp_path / "local"
    private.mkdir()
    with notes.verify.serving(instance) as url, notes.sync_playwright() as env:
        monkeypatch.setattr(notes, "URL", url + "/write")
        browser = env.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            tab = browser.new_page()
            tab.set_default_timeout(10000)
            output = notes.run(tab, "train", 0, 0, private, tmp_path, binding)
            assert (
                not output["exact"]
                and output["published"]["input"] == output["published"]["reply"]
            )
            assert output["published"]["screen"] == output["evidence"]
        finally:
            browser.close()
