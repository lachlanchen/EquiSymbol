"""Test the browser runtime before any trained small writer is available.

The optical weights and drawing inventory are real. The text model here is
an initialized fixture. Biases force all five actions for interface coverage.
"""

import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch

from radial import build_web_pen as web, stream_written_page as page, stream_visible_steps as steps
from radial.ilm.tokens import lexicon, vocabulary
from radial.stream_unlabelled_reader import camera

pytestmark = pytest.mark.skipif(
    not shutil.which("node")
    or not shutil.which("clang++")
    or not (shutil.which("wasm-ld") or shutil.which("rustc")),
    reason="Requires Node, clang++ and a wasm linker",
)

QUERY = "Translate.\n中水ȋƶ阝𪚥"
SOURCE = "A. 山 in 水"
NODE = r"""
const fs=require("fs"), path=require("path"), assert=require("assert/strict");
const input=global.PenInput=require("./radial/offline/pen_input.js");
const engine=require("./radial/offline/pen_engine.js");
async function main(){
 const cfg=JSON.parse(fs.readFileSync(process.env.CARD));
 const file=k=>path.join(cfg.root,k);
 const blobs=Object.fromEntries(cfg.keys.map(k=>[k,new Uint8Array(fs.readFileSync(file(k)))]));
 const press=input.letters(blobs);
 const qs=press.tokens(cfg.ids), src=press.text(cfg.s);
 assert.deepEqual(qs,press.text(cfg.q));
 const same=press.pieces([new Uint8Array([230]),new Uint8Array([176,180])]);
 assert.deepEqual(same,press.text("水"));
 assert.throws(()=>press.tokens([16368]));
 assert.throws(()=>press.pieces([new Uint8Array([128])]));
 assert.throws(()=>press.text(String.fromCharCode(0xd901)));
 const labels=new Int32Array(blobs.reverse.buffer);
 assert.equal(press.name(press.draw(labels.indexOf(-1))).reason,"ambiguous");
 const sheet=new Uint8Array(4*15*13).fill(255);
 for(let k=0;k<11;k++)sheet[4*((k+1)*15+k)]=0;
 const foreign={width:15,height:13,rgba:sheet};
 assert.equal(press.name(foreign).reason,"unknown");
 const weights=new Float32Array(blobs.weights.buffer);
 const answer=[];
 for(let i=0;i<5;i++){
   weights.fill(0,cfg.bias,cfg.bias+5);
   weights[cfg.bias+i]=20;
   const model=await engine.load(blobs);
   const result=model.generate(qs,{source:src,maximum:4,inspect:true});
   const events=result.events.map(e=>[e.action,e.begin??null,e.end??null,e.action==="draw"?Array.from(input.stamp(e.cells[0])):null]);
   answer.push({events,stop:result.stop,states:result.probe.states.map(x=>Array.from(x)),
      groups:result.events[0].groups,where:result.events[0].origin});
   if(i===0){
      assert.deepEqual(model.view([cfg.q]),qs);
      assert.equal(model.read({events:[{cells:qs}]}).text,cfg.q);
      assert.deepEqual(press.tokens(model.read({events:[{cells:qs}]}).ids),qs);
      assert.throws(()=>model.generate(qs,{maximum:257}));
      assert.throws(()=>model.generate(qs,{history:[{action:"draw",cells:[foreign]}]}));
      const before=model.generate(qs,{source:src,maximum:3,history:result.events.slice(0,1)});
      assert.deepEqual(before.events,result.events.slice(1));
      assert.deepEqual(result.events,model.generate({tokens:cfg.ids},{source:src,maximum:4}).events);
      assert.ok(model.generate([foreign],{maximum:1}).events.length===1);
      const copy=qs[0].rgba.slice(),v1=model.observe(qs[0]);
      qs[0].rgba.fill(255);
      assert.notDeepEqual(model.observe(qs[0]),v1);
      qs[0].rgba.set(copy);
      assert.deepEqual(model.observe(qs[0]),v1);
      for(const k of ["roles","pixels","features"])
         fs.writeFileSync(file(k),new Uint8Array(result.probe[k].buffer));
   }
 }
 console.log(JSON.stringify(answer));
}
main().catch(e=>{console.error(e);process.exitCode=1;});
"""


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    folder = tmp_path_factory.mktemp("browser-student")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        eye = camera()
        ink = web.small_pen.model.stream_whole_ink.read_pictures(web.BANK, file=web.FILES / "paint.u8")
        net = web.small_pen.new_writer(ink).eval()
    spec = web.payload(eye, net)
    header, _ = web.product(eye, net)
    offset = int(re.search(r"choose_bias=params\+(\d+);", header).group(1))
    for k, b in spec.items():
        (folder / k).write_bytes(b)
    ids = vocabulary().encode(QUERY)
    card = folder / "test.json"
    card.write_text(
        json.dumps(dict(root=str(folder), keys=list(spec), bias=offset, q=QUERY, s=SOURCE, ids=ids))
    )
    cases = json.loads(
        subprocess.check_output(
            ["node", "-e", NODE], cwd=web.ROOT, env={**os.environ, "CARD": str(card)}, timeout=70
        )
    )

    def typed(text):
        return lexicon().alphabet.spelling.render(text.encode()).strip_labels()

    request = page.Page.query(typed(QUERY), passage=typed(SOURCE))
    pixels, roles = page.observe(eye, [request], "cpu")
    return net, folder, request, pixels, roles, cases


@torch.inference_mode()
def test_browser_measurements(sample):
    net, folder, request, x, roles, _ = sample
    n = len(request.roles)
    assert list(np.fromfile(folder / "roles", dtype="<i4")) == list(request.roles)
    optical = np.fromfile(folder / "pixels", dtype="<f4").reshape(n, -1)
    np.testing.assert_array_equal(optical[:, 128:], x[0, :n, 128:])
    np.testing.assert_allclose(optical[:, :128], x[0, :n, :128], atol=0.0003)
    visible = np.fromfile(folder / "features", dtype="<f4").reshape(n, -1)
    np.testing.assert_allclose(visible, net.encode(x, roles).visible[0, :n], atol=0.001)


@pytest.mark.parametrize("verb", range(5))
@torch.inference_mode()
def test_browser_actions(sample, verb):
    net, _, _, x, roles, cases = sample
    net.choose.bias.zero_()
    net.choose.bias[verb] = 20
    memory = net.encode(x, roles)
    previous = steps.fresh(1, "cpu")
    stamps = (x[:, :, 128:] * 255).round().byte()
    past = None
    turns = []
    item = cases[verb]
    for j in range(4):
        state, past = net.decode(memory, previous, past=past, cache=True)
        np.testing.assert_allclose(state[0, 0], item["states"][j], atol=0.0003)
        turn = steps.decide(net, memory, state, torch.tensor([True]), full=True)
        assert turn.verb.item() == verb
        turns.append(turn)
        previous = steps.feed(stamps, turn)
        if verb == 2:
            break
    (result,) = steps.collect(turns, 4096)
    assert item["stop"] == result.stop
    keys = ("draw", "lift", "halt", "find", "break")
    assert item["events"] == [
        [keys[t.verb], t.begin, t.end, list(t.ink) if t.ink else None] for t in result.events
    ]
    if verb == 0:
        assert item["groups"] > 0
    if verb == 1:
        assert item["where"]["section"] in ("question", "source")


def test_offline_session(sample):
    sync = pytest.importorskip("playwright.sync_api")
    net, folder, *_ = sample
    # This changes only the page fixture. The export CLI requires a signed terminal receipt.
    with torch.no_grad():
        net.choose.bias.zero_()
        net.choose.bias[0] = 20
    data = web.pack_blobs(web.payload(camera(), net))
    f = folder / "fixture.html"
    f.write_bytes(
        web.html_bytes(data, dict(display="Layout test", writer=4107678, eye=908352, sha256="fixture"))
    )
    errors = []
    requests = []
    with sync.sync_playwright() as w:
        browser = w.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            p = browser.new_page(viewport=dict(width=390, height=844), offline=True)
            p.set_default_timeout(15000)
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.on(
                "request",
                lambda r: requests.append(r.url) if r.url.startswith(("http:", "https:")) else None,
            )
            p.goto(f.as_uri() + "?lang=zh")
            p.locator("#size:not(:empty)").wait_for()
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            p.select_option("#limit", "32")
            p.click("#run")
            p.locator("#save:enabled").wait_for()
            p.locator("#events button").nth(1).click()
            p.fill("#replace", "火")
            from equisymbol.draft import Draft

            with p.expect_download() as saved:
                p.click("#save-draft")
            f1 = folder / "draft.png"
            saved.value.save_as(f1)
            identity = Draft.load(f1.read_bytes())
            assert identity.history.events == ("stamp", 1)
            assert identity.source is None
            p.click("#reset")
            p.click("[data-tab=draft]")
            p.set_input_files("#draft-file", f1)
            p.locator("#events .held.ink").wait_for()
            assert p.input_value("#through") == "2"
            assert p.locator("#incoming canvas").count() == len(identity.question)
            assert p.locator("#events .held").count() == 2
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            p.click("#run")
            p.locator("#save:enabled").wait_for()
            assert p.locator("#events button").count() == 34
            p.click("#reveal")
            p.locator("#codes:not([hidden])").wait_for(state="attached")
            assert "火" in p.inner_text("#words")
            p.fill("#through", "1")
            p.locator("#save-draft:enabled").wait_for()
            assert p.locator("#events button").count() == 1
            with p.expect_download() as saved:
                p.click("#save-draft")
            saved.value.save_as(f1)
            assert Draft.load(f1.read_bytes()) == identity.through(1)
            p.click("[data-tab=text]")
            p.click("[data-sample=picture]")
            p.select_option("#limit", "32")
            p.click("#run")
            p.locator("#save:enabled").wait_for()
            p.locator("#events button").nth(1).click()
            p.fill("#replace", "火")
            p.click("#continue")
            p.locator("#events .held.ink").wait_for()
            p.locator("#save:enabled").wait_for()
            assert p.locator("#events button").count() == 34
            p.click("#reveal")
            p.locator("#codes:not([hidden])").wait_for(state="attached")
            assert "火" in p.inner_text("#words")
            p.click("[data-tab=ids]")
            p.click("#encode")
            p.locator("#size:not(:empty)").wait_for(state="attached")
            assert p.locator("#size").inner_text() == str(len(p.input_value("#q")))
            assert p.evaluate("""async () => {
              const pen=window.EquiSymbolWriter
              const source=await pen.prepare("山水")
              const e=await pen.cut(await pen.save(source))
              if(!e.cells.every((g,i)=>source[i].rgba.every((v,j)=>g.rgba[j]===v)))throw Error("Image mismatch")
              const q=await pen.prepare({tokens:[15]},source)
              const request=pen.write(q,{maximum:64}).catch(e=>e.name)
              pen.cancel()
              const reason=await request
              const f=await pen.restore()
              return [q.length,e.cells.length,reason,f.sha256.length]
            }""") == [3, 2, "AbortError", 64]
            assert not requests and not errors
        finally:
            browser.close()
