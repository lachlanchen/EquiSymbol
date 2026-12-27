"""Operate the actual worker in the published app, with raw PNG bytes or typed text."""

from base64 import b64encode, b64decode
import sys
from . import study as a
from .study import s, c, local
from research.point_and_read import write as w

INIT = """async () => {
    const w = new Worker("./run.mjs", {type:"module"});
    const ready=await new Promise((res,rej) => {
        w.onerror = e=>rej(Error(e.message));
        w.onmessage = e=>e.data.ready?res(e.data):rej(Error(e.data.failed));
    });
    window.sendPhoto = d=>new Promise((res,rej)=>{
        w.onerror = e=>rej(Error(e.message));
        w.onmessage = ({data})=>{
            if(data.error||data.failed||data.id!==d.id)rej(Error(data.error||data.failed||"Different response"));
            else {
                if(data.packet){
                    let str="";
                    for(let j=0;j<data.packet.length;j+=8192)
                        str+=String.fromCharCode(...data.packet.subarray(j,j+8192));
                    data.packet=btoa(str);
                }
                res(data);
            }
        };
        if(d.photo) {
            const file = new Blob([Uint8Array.from(atob(d.photo),c=>c.charCodeAt(0))], {type:"image/png"});
            w.postMessage({id:d.id,kind:"photo",file,brief:true});
        }else w.postMessage({id:d.id,kind:"typed",text:d.text,brief:true});
    });
    return ready;
}"""
BATCH = """async rows=>{const records=[];for(const r of rows)records.push(await window.sendPhoto(r));return records;}"""


def payload(plan):
    for i, side, h in w.cases(plan):
        tag = f"{i}-{side}"
        raw = c.check(s.BANK / (tag + ".png"), h).read_bytes()
        yield dict(id=tag, photo=b64encode(raw).decode())
    for q in plan["cases"]:
        yield dict(id=str(q["index"]) + "-typed", text=q["text"])


def main(build, pin):
    t, b = a.begin(
        "issued",
        a.R / "issue.py",
        a.path("build"),
        s.path("reservation"),
        s.R / "write.py",
    )
    release = a.read("build", build)
    d = s.read("reservation", pin)
    requests = list(payload(d))
    assert len(requests) == 22 * len(d["people"])
    ledger = []
    sink = a.W / "packets"
    sink.mkdir()
    with local.open_site() as (tab, seen):
        ready = tab.evaluate(INIT)
        assert ready["fit"] == release["fit"] and ready["entries"] == 1628
        latest = len(seen)
        version = tab.context.browser.version
        tab.context.set_offline(True)
        tab.set_default_timeout(180000)
        for j in range(0, len(requests), 32):
            group = requests[j : j + 32]
            outputs = tab.evaluate(BATCH, group)
            assert len(seen) == latest
            for q, z in zip(group, outputs, strict=True):
                assert z["id"] == q["id"] and z["ms"] > 0
                if z["packet"]:
                    raw = b64decode(z["packet"], validate=True)
                    z["packet"] = c.install(
                        sink / (z["id"] + ".eqg"), lambda f: f.write(raw)
                    )
                assert bool(z["packet"]) == bool(z["cells"])
                ledger.append(z)
            if len(ledger) % 128 == 0:
                print("browser", len(ledger), len(requests), flush=True)
        assert latest == len(seen)
    h = c.rows(a.W / a.DRAFT, ledger)
    a.finish(
        "issued",
        t,
        b,
        build=build,
        reservation=pin,
        ledger=h,
        questions=len(requests),
        startup=ready,
        version=version,
        network_after_start=0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
