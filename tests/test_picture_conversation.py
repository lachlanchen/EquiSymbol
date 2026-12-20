"""Conversation timing and scoring fixtures. Never load development answers."""

from time import perf_counter

from equisymbol.visual_dialogue import session as s, prompt, layout, ink
from research.picture_conversation import data, emit, grade


pytest_plugins = ["test_visual_dialogue_session"]


def test_public_followups(caller, monkeypatch):
    step = 0
    original = s.network.projector

    def finish(trunk, h):
        nonlocal step
        step += 1
        result = original(trunk, h)
        result[:, prompt.END if step % 2 == 0 else 19] = 5000
        return result

    monkeypatch.setattr(s.network, "projector", finish)
    monkeypatch.setattr(layout, "read", lambda _, im: layout.Page.take(im, []))
    page = ink.snapshot("The first day was bright.")
    questions = [ink.snapshot(q) for q in ("When?", "Why?", "Who?", "What?")]
    story = dict(index=0, ordinal=0, page=ink.visual_hash(page))
    asks = [layout.png(q) for q in questions]
    rows = []
    for reuse in emit.route(story):
        run = emit.run_case(caller, layout.png(page), asks, story, reuse, perf_counter)
        assert run["full_s"] > run["open_s"] > 0
        seq = run["rows"]
        for z in seq:
            assert z["output"].complete and not z["unavailable"]
            assert z["question"] == ink.visual_hash(questions[z["turn"]])
            assert bool(z["reused"]) == reuse
        assert seq[-1]["n"] > seq[-2]["n"] > seq[0]["n"]
        if reuse:
            assert seq[4]["reused"] == seq[0]["n"] + 1
        rows.extend((reuse, z["history"], z["turn"]) for z in seq)
    assert rows == list(emit.plan(story))


class Evaluator:
    def compute_turn_score(self, key, n, text):
        assert 1 <= n <= 4 and text.strip()
        x = float(text == str(n))
        return dict(em=x, f1=x)


def test_capped_empty_and_missing():
    for text, stop in (("1", "cap"), (None, "stop"), (" \t", "close")):
        row = dict(
            turn=0, unavailable=False, record=dict(valid=True, text=text, stop=stop)
        )
        assert grade.scored(Evaluator(), "s", row)["f1"] == 0
    missing = dict(turn=3, unavailable=True)
    result = grade.scored(Evaluator(), "s", missing)
    assert result["missing"] and result["em"] == 0 and not grade.match(missing, missing)


def record(k, high):
    story = dict(id=str(k), ordinal=k, index=k % 20, domain=data.DOMAINS[k // 20])
    calls = []
    for reuse in emit.route(story):
        rows = []
        for cache, history, i in emit.plan(story):
            if reuse != cache:
                continue
            answer = str(i + 1) if not i or (history and high) else "unrelated"
            rows.append(
                dict(
                    turn=i,
                    history=history,
                    packet=answer,
                    marks=answer,
                    unavailable=False,
                    record=dict(feedback=[1, 2], stop="close", valid=True, text=answer),
                )
            )
        calls.append(
            dict(
                reuse=reuse,
                rows=rows,
                full_s=5 if reuse else 9,
                turn_s=[1 if reuse else 2] * 4,
                open_s=1,
            )
        )
    return grade.one(Evaluator(), story["id"], story, dict(id=story["id"], runs=calls))


def test_repeated_story_is_one_vote_and_time():
    result = {a: [record(i, a == "predict") for i in range(100)] for a in emit.ARMS}
    report = grade.report(result)
    assert report["passes"]
    assert report["contrasts"]["predict_minus_untouched"]["f1"]["n"] == 100
    assert report["arms"]["predict"]["follow"]["all"]["all_four_exact"] == 100
    assert report["arms"]["untouched"]["independent"]["all"]["all"]["em"] == 0.25
    main = result["predict"]
    stats = grade.timing(main)
    assert stats["passes"] and stats["paired"] == 24 and stats["ratio"] == 9 / 5
    assert stats["startup"]["same"] == [True] * 4 and stats["same"] == 96
    main[1]["matched"]["same"][1] = False
    assert not grade.timing(main)["passes"]
    assert not grade.report(dict(predict=main, untouched=main))["passes"]
