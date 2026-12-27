"""Validate each mass witness, packet and advance certificate."""

from research.reading_on import release as r
from . import study as z

INTERNAL = (z.R / "release.py", *r.INTERNAL)


def restore(row, key, p, q, table, known):
    assert row["input"] == key and set(row["arms"]) == set(z.FITS)
    tiles = r.address(p, q)
    for arm in z.FITS:
        rec = row["arms"][arm]
        raw = r.verify_trace(arm, rec, tiles, table, known, duration=True)
        assert len(raw) == rec["length"] * 128 and z.c.digest(raw) == rec["display"]
        if arm == "length":
            assert len(rec["horizon"]) == rec["length"]
            for t, h in enumerate(rec["horizon"]):
                # Strict majority is computed in binary64 from the stored forward state.
                assert (
                    isinstance(h, int)
                    and not isinstance(h, bool)
                    and 0 <= h <= min(31, rec["length"] - t)
                )
                carried = rec["trace"][t][-1]
                if abs(carried - 0.5) > 2e-6:
                    assert (h > 0) == (carried > 0.5)
                if h:
                    assert t > 0
                    assert any(
                        1 <= i
                        and tiles[i - 1 : i + h]
                        == list(r.units(raw[(t - 1) * 128 : (t + h) * 128]))
                        for i in range(1, len(tiles))
                        if tiles[i - 1] == raw[(t - 1) * 128 : t * 128]
                    )
        yield arm, rec, raw
