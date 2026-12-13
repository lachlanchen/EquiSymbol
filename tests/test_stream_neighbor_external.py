"""No real held images enter this test."""

from research import register_stream_neighbor as panel
from research.stream_neighbor_sources import choose
from radial.stream_codec import V


def words(text):
    return list(text.encode())


def sheets(index, n=12):
    cells = [
        dict(raw=chr(0x4E00 + index), scalar=chr(0x4E00 + index), offset=i, sha=f"{index}/{i}")
        for i in range(n)
    ]
    return dict(
        id=index,
        group=1,
        source=str(index),
        cells=cells,
        reference=list(range(index * 100, index * 100 + n)),
        automatic=list(range(index * 100 + 50, index * 100 + 50 + n)),
        relation=[[i, i] for i in range(n)],
        pairs=[],
    )


def test_selection_no_position_or_label_passed():
    x, y = sheets(0), sheets(1)
    for p in (x, y):
        p["cells"][3].update(raw="石", scalar="石")
        p["cells"][5].update(raw="人", scalar="人")
    z = choose([x, y], set("人"), 8)
    assert z["selected"] == 4 and z["outside"] == 2 and z["disjoint"] == 4
    events = list(panel.page_items([x, y], words, set()))
    assert len(events) == 48 and all(len(e[0].positions) == 13 and not e[0].target for e in events)
    for bound, info in events:
        assert (bound.prompt[bound.positions[-1]] == V + 12) == (info["cue"] == "alternate")
        assert info["goal"] == info["position"] + panel.ROLES.index(info["role"]) - 1


def test_missing_center_counts_failure_and_is_not_inserted():
    x, y = sheets(0), sheets(1)
    x["relation"] = [[0, 0], [1, 1], [3, 3]]
    x["pairs"] = [
        dict(pos=2, donor=[1, 3], outside=True, supplementary=True, key_seen=False, query_seen=False)
    ]
    trials = list(panel.page_items([x, y], words, set()))
    assert len(trials) == 12
    assert trials[7][1]["target"] is None and trials[7][0] is not None
    assert all(z is None and r["status"] == "missing_repeat" for z, r in trials[-3:])
    assert trials[6][1]["target"] == 51 and trials[8][1]["target"] == 53


def test_cross_page_tables_follow_visual_substitution():
    pages = [sheets(i) for i in range(10)]
    for i, p in enumerate(pages):
        p["pairs"] = [dict(pos=4, donor=[(i + 1) % 10, 1])]
        p["cells"][5].update(raw=chr(0x5E01 + i))
    tables, missing = panel.assemble(pages)
    assert len(tables) == 1 and missing["leftover"] == 2
    answers = list(panel.table_items(tables, words))
    for i, (q, r) in enumerate(answers):
        j, h = divmod(i, 4)
        assert len(q.positions) == 17 and not q.target
        assert q.objects[2 * ((j + (3 if h == 2 else 0)) % 8) + 1] == r["target"]
        assert r["target"] == (j - int(h == 1)) % 8 * 100 + 5
