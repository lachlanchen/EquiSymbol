from research import time_stream_scroll as speed
from radial.stream_folio import Glyph


def test_no_speed_credit_for_skipped_glyphs():
    ledger = [
        dict(
            iteration=j,
            arm=a,
            lang=lang,
            index=i,
            ns=(10 if a == "aligned" else 20) * 1000 if j else 7000000,
            source=1234,
            working=969 if a == "prefix" else 2260 if a == "aligned" else 1234,
            address=bool(i + j),
            ink=True,
        )
        for j in range(4)
        for a in speed.run.geom.ARMS
        for i, lang in enumerate(["zh", "en"])
    ]
    t = speed.summarize(ledger, 2)
    assert t["both"]["aligned"]["times_global"] == 2
    assert t["zh"]["aligned"]["address"] == 3 and t["en"]["aligned"]["address"] == 4
    assert (
        t["both"]["prefix"]["charged"] < t["both"]["prefix"]["glyphs"] < t["both"]["aligned"]["charged"]
    )


def test_reentry_after_protected_channel_errors():
    original = (Glyph(14, 13, bytes(14 * 13 * 4)),) * 1030
    r = speed.transport((None, original, None))
    assert r["after_1024"] and r["errors"] == (31, 31, 31, 63)
    assert r["bytes"] == 80 and r["packet"] and r["html"] and r["frame"]
