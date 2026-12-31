"""Offer the image comparison's two-view decision on photographs only."""

from . import ink_choice, reading_switch

# These are the terminal image weights from the 20-pass fit.
PHOTO = "ed4df20b614cd79a63816dd5b2020940e55304490ad465e5049e7b2af48e397e"


class Auto(reading_switch.Reader):
    @classmethod
    def load(cls):
        reader = reading_switch.Reader.load(device="cuda:0", graphs=True)
        eye = ink_choice.restore("photo", PHOTO, "cuda:0")
        # Reader.ask measures images only. Typed and glyph-framed pages
        # continue straight to Lines. Only this one selector stays resident.
        return cls(eye, reader.native, reader.companion)

    def usage(self):
        return dict(
            mode="auto",
            photo_weights=PHOTO,
            parameters=ink_choice.PARAMETERS,
            direct="native",
            companion="Qwen3-VL-2B-Instruct",
        )
