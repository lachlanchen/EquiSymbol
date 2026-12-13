"""Keep the sealed teacher bank and the terminal student under distinct paths.

The original entry points use the same basename for these two different files.
No data, score, checkpoint or producer program is modified by this change.
"""

import os
import sys
from research import stream_writing_teacher as teacher
from research import train_stream_writing as training
from research.stream_legend import sha, read, write

BANK = teacher.LOCAL / "teacher-features.safetensors"
NOTE = teacher.PUB / "separation.json"


def separate(old, new, digest):
    if old == new or old.is_symlink() or new.is_symlink():
        raise ValueError("Need separate local files")
    if not new.exists():
        if sha(old) != digest:
            raise ValueError("Expected sealed features")
        os.link(old, new)
    if sha(new) != digest:
        raise ValueError("Wrong teacher bank")
    if old.exists():
        if not old.samefile(new):
            raise FileExistsError("An independent file occupies the requested path")
        old.unlink()
    return new


def finish(data, audit, draws, teacher_pin, repeat, faces, *resume):
    if not __debug__ or len(resume) > 1 or sha(teacher.CARD) != teacher_pin:
        raise ValueError("Need the actual teacher seal")
    meta = read(teacher.CARD)
    inputs = training.inputs(data, audit, draws) | dict(teacher=teacher_pin)
    assert meta["inputs"] == inputs["inputs"] and not training.FIT.exists()
    for tag, token in zip(("repeat", "faces"), (repeat, faces), strict=True):
        asset, card, _ = training.files(tag)
        assert sha(card) == token
        report = read(card)
        assert report["steps"] == training.STEPS and report["pins"] == inputs
        assert report["weights"] == sha(asset) and report["method"] == tag
    student, card, state = training.files("vision")
    assert not card.exists() and student == teacher.VECTOR == training.VECTOR
    assert (resume and sha(state) == resume[0]) or (not resume and not state.exists())
    bank = separate(student, BANK, meta["sha256"])
    # Both producers imported the feature path. Bind both reads to the same verified bytes.
    teacher.VECTOR = bank
    training.VECTOR = bank
    assert teacher.verify_state(teacher_pin, inputs["inputs"]) == meta
    note = dict(
        wrapper=sha(__file__),
        features=meta["sha256"],
        bytes=bank.stat().st_size,
        teacher=teacher_pin,
        bank=bank.name,
        student=student.name,
        completed=[repeat, faces],
        original=inputs["programs"],
        first_invocation=read(training.files("repeat")[1])["compute"]["invocation"],
    )
    if NOTE.exists():
        assert read(NOTE) == note
    else:
        write(NOTE, note)
    print("separation", sha(NOTE), flush=True)
    training.fit(data, audit, draws, teacher_pin, repeat, faces, *resume)
    assert sha(student) == read(card)["weights"] and sha(bank) == meta["sha256"]
    assert read(training.FIT)["arms"]["vision"] == sha(card)
    print("closed", sha(training.FIT), sha(card), sha(student))


if __name__ == "__main__":
    finish(*sys.argv[1:])
