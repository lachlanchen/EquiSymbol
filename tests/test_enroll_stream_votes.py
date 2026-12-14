from research.enroll_stream_votes import census, sites, Shaper


def doc(t, q, uid=1):
    return dict(paragraphs=[dict(context=t, qas=[dict(question=q, id=uid)])])


def test_connect_before_display():
    shared = "abc" + ("z" * 62)
    docs = [
        doc("the first one" + shared, "Who?", 1),
        doc(shared, "a", 2),
        doc("c", "A.", 3),
        doc("d", "another", 1),
        doc("is different", "b", 5),
        doc("q", "hello!", 6),
    ]
    docs[2]["paragraphs"].append(doc("long", "x", 9)["paragraphs"][0])
    rows = census(docs)
    assert [x[0] for x in rows] == [0, 0, 0, 0, 0, 5, 6]


def test_legal_ink_at_repeated_positions():
    p = Shaper()("天晴了，天晴了。")
    refs, ok, bad = sites(p, [dict(text="晴了", answer_start=1), dict(text="天", answer_start=9)])
    assert [r[:2] for r in refs] == [[0, 1], [1, 3], [4, 5], [5, 7]] and ok == bad == 1
    assert not sites(Shaper()("   "), [dict(text=" ", answer_start=0)])[0]
