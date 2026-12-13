"""Independent resampling, answer and input checks on public fixtures."""

from copy import deepcopy
import numpy as np
import pytest

from radial.stream_actions import Alphabet
from radial.stream_factor_code import VisualChannel
from radial.stream_folio import Folio
from radial.stream_partner import request, STOPS
from radial.stream_tape import Joint
from research import recount_stream_page_language as audit

grade = audit.report


def test_matched_rows_include_all_controls_and_ties():
    rng = np.random.default_rng(1800)
    votes = {}
    for lang in ["en", "zh"]:
        for task in ["translate", "read"]:
            for arm in grade.conditions(task):
                for i in range(7):
                    for j in range(1 + int(task == "read")):
                        bad = int(arm.startswith("native") and j == 1)
                        x = dict(
                            arm=arm,
                            task=task,
                            unit=i,
                            number=j,
                            lang=lang,
                            source=["left", "right"][i % 2],
                            exact=1 - bad,
                            f1=rng.random(),
                            eos=1,
                            nonempty=1,
                            valid=1,
                            missing=0,
                            truncated=0,
                            chrf=rng.random(),
                            donor=rng.random(),
                        )
                        votes[lang, task, arm, i, j] = x
    r = grade.summarize(votes.values())
    assert r["read/en"]["methods"]["native-noisy-learned"]["both"] == 0
    assert grade.decide(r) == dict(beats_native=True, beats_photograph=False, combined=False)
    assert r["read/zh"]["compare"]["noisy-learned/native-noisy-learned"]["primary"]["lower"] == 0.5
    errors = []
    assert audit.stats(votes, r, errors) == 174
    assert max(errors) < 1e-14
    r["read/en"]["methods"]["noisy-photo"]["exact"] -= 1
    with pytest.raises(AssertionError):
        audit.stats(votes, r, [])


def test_receipt_reads_the_ink_first():
    _, joint = audit.data.old.lexicon()
    a = joint.alphabet.spelling
    v = a.render("Read 水".encode())
    channel = VisualChannel(Alphabet(a, tuple(bytes([k]) for k in range(256)), lambda s: s.encode()))
    q = request(channel, ["Read 水"])
    audit.check_query(channel.alphabet, v, q.describe(), dict(image=None, text="Read 水"))
    raw = Folio(tuple(p for i in "水".encode() for p in channel.alphabet.action(i).cells))
    steps = [[1, Folio((r,)).fingerprint, "word"] for r in raw.cells] + [
        [0, Folio(()).fingerprint, "stop"]
    ]
    reply = dict(strokes=steps, ids=[*"水".encode(), min(STOPS)], text="水", valid_utf8=True, stop="eos")
    # The miniature vocabulary still uses the full model's two role addresses.
    j = Joint(channel.alphabet)
    j.code = joint.code.__class__(max(STOPS) + 5)
    visible = a.render("水".encode())
    assert audit.check_target(j, raw, visible, reply) == 1
    broken = deepcopy(reply)
    broken["ids"][2] -= 1
    with pytest.raises(AssertionError):
        audit.check_target(j, raw, visible, broken)
