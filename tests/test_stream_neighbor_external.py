"""No real held images enter this test."""

from research import register_stream_neighbor as panel
from research.stream_neighbor_sources import choose
from radial.stream_codec import V
from radial.stream_local_words import Bound
from radial.stream_neighbor import CHANNELS
from radial.stream_match_router import Router
from radial.stream_language import StreamLM, LanguageConfig
from radial.stream_interleaved import Adapter
from research import emit_stream_neighbor as output, score_stream_neighbor as grading
import torch
from research import check_stream_neighbor as audit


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
    pairs = [(p, r) for p in (x, y) for r in p["pairs"]]
    for n, (bound, info) in enumerate(events):
        ref, target = audit.labels(pairs, {0: x, 1: y}, info, n)
        assert ref == audit.extracted(dict(prompt=bound.prompt, bank=bound.objects))
        assert target == info["target"]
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
        plan, reading = audit.table_ref(r, tables, {p["id"]: p for p in pages}, i)
        assert plan == audit.extracted(dict(prompt=q.prompt, bank=q.objects)) and reading == r["target"]
        j, h = divmod(i, 4)
        assert len(q.positions) == 17 and not q.target
        assert q.objects[2 * ((j + (3 if h == 2 else 0)) % 8) + 1] == r["target"]
        assert r["target"] == (j - int(h == 1)) % 8 * 100 + 5


def test_literal_decode_every_branch_without_private_assets():
    torch.manual_seed(241)
    lm = (
        StreamLM(LanguageConfig(width=24, heads=3, kv=1, hidden=32, depth=4, repeat=1, context=512))
        .eval()
        .requires_grad_(False)
    )
    adapter = Adapter(lm.cfg, output.OLD).eval().requires_grad_(False)
    gate = Router().eval().requires_grad_(False)
    views = torch.randn(179, CHANNELS)
    requests = []
    for key, size in (("page", 167), ("page", 24), ("table", 16)):
        prefix = (1, 2, *range(V, V + size), 3, 4, V + 2, 5)
        requests.append((key, Bound(prefix, (), tuple(range(size)))))
    answers = [dict(answers={}, matches=None) for _ in requests]
    for kind, methods in output.ARMS.items():
        for branch in methods:
            net = (
                output.train.setup(branch, lm, adapter).eval().requires_grad_(False)
                if kind == "page"
                else adapter
            )
            memo = output.respond(kind, branch, lm, net, requests, views, gate, answers)
            assert memo["executed"] == (1 if kind == "table" else 2) and memo["changed"] == 0
    assert all(r["matches"] == dict(original=2, brush=2) for r in answers[:2])
    for (mode, _), row in zip(requests, answers):
        assert tuple(row["answers"]) == output.ARMS[mode]
        assert all(len(y["actions"]) == len(y["logps"]) for y in row["answers"].values())


def test_promotion_requires_two_directions_and_three_books():
    groups = []
    for i in range(8):
        block = []
        for j, role in enumerate(panel.ROLES):
            grades = {
                k: dict(success=k == "displace" and (i % 2 == 0 or j == 0), available=True, asked=True)
                for k in grading.ALL
            }
            block.append(
                dict(
                    group=i // 2,
                    pair=i,
                    language=i % 2,
                    role=role,
                    disjoint=True,
                    key_oov=True,
                    key_high=False,
                    unlisted=False,
                    supplementary=False,
                    opaque=False,
                    uncertain=False,
                    status="available",
                    grades=grades,
                )
            )
        groups.append(block)
    h = grading.panel(groups)
    assert (
        audit.audit_panel(
            [
                (row, {k: r["success"] for k, r in row["grades"].items()})
                for rows in groups
                for row in rows
            ],
            h,
        )
        == 13
    )
    assert h["both"]["displace"] == 4 and h["roles"][panel.ROLES[0]]["correct"]["displace"] == 8
    p = {"automatic": {"alternate": h}}
    assert grading.decision(p)["option"] == "displace" and grading.decision(p)["contribution"]
    h["differences"]["displace_minus_frozen"]["wins"] = 2
    assert grading.decision(p)["option"] is None
    h["differences"]["displace_minus_frozen"]["wins"] = 4
    h["evidence"]["displace"]["changes"] = 1
    assert grading.decision(p)["option"] is None
