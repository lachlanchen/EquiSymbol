from io import BytesIO
import numpy as np
from PIL import Image
from research import prepare_stream_image_controls as images
from research import grade_stream_image_controls as score
from research import recount_stream_image_controls as audit


def blob(height, width):
    im = Image.fromarray(np.arange(height * width, dtype="uint8").reshape(height, width))
    f = BytesIO()
    im.save(f, format="PNG")
    return f.getvalue()


def test_two_image_interventions():
    dims, a, b = images.pictures(blob(36, 52), blob(25, 78))
    first, second = map(lambda x: Image.open(BytesIO(x)), (a, b))
    assert dims == (52, 36) == first.size == second.size
    assert first.getextrema() == ((255, 255),) * 3
    assert second.getextrema() != first.getextrema()
    assert (a, b) == images.pictures(blob(36, 52), blob(25, 78))[1:]


def test_blind_contrast_replay():
    votes = {}
    rng = np.random.default_rng(12)
    for language, n in (("en", 96), ("zh", 76)):
        for tag in score.TAGS:
            for i in range(n):
                for j in range(2):
                    key = (language, tag, i, j)
                    votes[key] = dict(
                        lang=language,
                        arm=tag,
                        task="read",
                        unit=i,
                        number=j,
                        exact=int(tag == score.BASE or (tag != "exchange" and j == 1)),
                        f1=float(rng.random()),
                        eos=1,
                        missing=0,
                        truncated=0,
                        nonempty=1,
                        valid=1,
                        length=int(rng.integers(48)),
                        characters=int(rng.integers(36)),
                    )
    result = score.analyze(votes.values())
    drift = []
    comparisons, checks = audit.totals(votes, result, drift)
    assert comparisons == 96 and len(checks) == 4 and all(checks.values()) and max(drift) < 1e-12
    assert result["en"]["intact_minus"]["blank"]["exact"]["interval"] == [0.5, 0.5]
    assert result["zh"]["scores"]["exchange"]["both"] == 0
