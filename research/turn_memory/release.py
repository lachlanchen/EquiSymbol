"""Reopen the terminal read model only if the registered acceptance criteria hold."""
import sys
from uuid import uuid4

def release(task, pin):
    if task=="english":
        from research.turn_memory import study as s, grade
        from equisymbol import turn_reader as runtime
    elif task=="bilingual":
        from research.shared_turns import study as s,grade,seal
        from equisymbol import shared_turns as runtime
    else:
        raise ValueError("Use english or bilingual")
    from . import study
    now,bind=s.begin("release",study.R/"release.py",s.path("check"),s.path("result"),
                      s.path("seal"),s.R/"grade.py",s.R/"seal.py")
    audit=s.read("check",pin)
    assert audit["verified"]
    score=s.read("result",audit["result"])
    closure=s.read("seal",score["seal"])
    assert closure["verified"]
    if task=="english":
        choice="choice"
        assert score["decision"]==grade.decision(score["reports"],score["pairs"])
        runs=grade.ready(score["seal"])
    else:
        choice="application"
        assert score["decision"]==grade.decision(score["scores"],score["pairs"])
        runs=seal.runs(closure["runs"])
    arm=score["decision"][choice]
    if not arm:
        raise ValueError("The tested reader did not pass the application criteria")
    weights=runs[arm]["weights"]
    if task=="bilingual":
        assert arm==audit["admitted"][0]
        obj=dict(format=runtime.FORMAT,reader=weights)
    else:
        assert weights==closure["weights"][arm]
        obj=dict(format="EquiSymbol/TurnReader/1",arm=arm,weights=weights)
    assert s.W.resolve()==runtime.DEFAULT.resolve()
    target=s.W/runtime.MANIFEST
    q=target.with_name(".pending-"+uuid4().hex)
    try:
        sha=s.c.save(q,obj)
        if target.exists():
            assert s.c.read(target,sha)==obj
        else:
            target.hardlink_to(q)
    finally:
        q.unlink(missing_ok=True)
    loaded=runtime.Reader.load(sha256=sha)
    assert len(loaded.words)==8 and loaded.mode==(arm if task=="english" else "words")
    files={target.name:sha}
    s.finish("release",now,bind,check=pin,arm=arm,reader=sha,files=files,verified=True,
             task=task,read_weights=weights["state"])

if __name__=="__main__":
    assert __debug__
    release(*sys.argv[1:])
