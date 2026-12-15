"""Erased questions must not match even a blank passage cell."""

import json
import shutil
import subprocess

import pytest

from radial import build_bilingual as app

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Optional browser test")


def run(tmp_path, js):
    runner = tmp_path / "run.mjs"
    runner.write_text(
        "\n".join((app.HOME / f).read_text() for f in ["core.js", "bilingual.js"]) + "\n" + js
    )
    return json.loads(subprocess.check_output(["node", str(runner)]))


def test_script(tmp_path):
    html = app.page({})
    assert html.count(b"PocketPanel.hide(input)") == 1
    assert html.count(b' id="version"') == 1
    assert html.count(b' id="compare"') == 1
    assert b"connect-src 'none'" in html
    js = html.split(b"<script>")[1].split(b"</script>")[0]
    assert all(x.encode() in js for pair in app.DEMO.values() for x in pair)
    subprocess.run(["node", "--check"], input=js, check=True, cwd=tmp_path)


def test_identity(tmp_path):
    r = run(
        tmp_path,
        """
    const ink=new Uint8Array(3*256); ink.fill(255,256,512);ink.fill(27,512,768);
    const obs={q:2,ink,ids:Int32Array.from([0,1,1,0,1])};
    const orig=PocketEngine.layout(obs.ids,obs.q);
    const hidden=PocketPanel.hide(obs), f=PocketEngine.layout(hidden.ids,obs.q);
    const same=PocketPanel.hide({q:2,ink,ids:Int32Array.from([2,2,1,0,1])});
    console.log(JSON.stringify([
        [...hidden.ids],[...obs.ids],hidden.ink[0],hidden.ink[256],hidden.ink[512],
        hidden.ink.every((v,i)=>v===same.ink[i]),hidden.ids.every((v,i)=>v===same.ids[i]),
        orig.some((v,i)=>i%18>=8&&v>0),
        f.every((v,i)=>v===(i%18>=8?0:orig[i]))]));
    """,
    )
    assert r == [[0, 0, 1, 2, 1], [0, 1, 1, 0, 1], 0, 255, 0, True, True, True, True]


def test_bounds(tmp_path):
    assert (
        run(
            tmp_path,
            """
    const ink=new Uint8Array(256);let errors=0;
    for(const [q,ids] of [[1,[0,-1]],[1,[0,1]],[2,[0,0]],[0,[0,0]]]){
        try{PocketPanel.hide({ink,ids:new Int32Array(ids),q})}catch{errors++}
    }
    console.log(errors);
    """,
        )
        == 4
    )
