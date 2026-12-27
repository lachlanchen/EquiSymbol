"""Recreate the numeric tables from public article-level ledgers and fixed receipts."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import median


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def interval(x):
    return f"[{x[0]*100:.1f}, {x[1]*100:.1f}]"


def textrow(*fields):
    return " & ".join(map(str,fields))+r" \\"


class Inputs:
    def __init__(self, root, locks):
        self.pool=Path(root)/"evidence/stream-v1"
        self.pins=json.loads(Path(locks).read_text())
        self.images={}
        self.data={}
        self.lines={}
        for file,pin in self.pins.items():
            path=self.pool/file
            if digest(path)!=pin:
                raise ValueError(f"Changed release at {file}")
            if file.endswith(".json"):
                self.data[file]=json.loads(path.read_bytes())
            if file.endswith(".jsonl.gz"):
                with gzip.open(path) as f:
                    self.lines[file]=[json.loads(line) for line in f]

    def image(self,path,expected):
        assert digest(self.pool/path)==expected, path
        self.images[path]=expected

    def load(self,name):
        return self.data[name]

    def verify(self,rows,pin):
        assert self.pins[rows]==pin
        return self.lines[rows]


G="page-encoder/glance/"
W="page-encoder/writing/"
T=W+"transfer/"


def picture_study(x):
    score=x.load(T+"results.json")
    rows=x.verify(T+"grades.jsonl.gz",score["ledger"])
    assert len(rows)==2160
    table=[]
    stats={}
    for track,lang,term in [
        ("original","en","One passage, English"),
        ("separate","en","Two passages, English"),
        ("separate","zh","Two passages, Chinese")]:
        group=score["studies"][track][lang]["pictures"]["full"]
        by_rank=defaultdict(dict)
        same_length=set()
        for r in rows:
            if r["track"]==track and r["language"]==lang and r["mode"]!="original":
                g=by_rank[r["rank"]]
                key=r["mode"],r["side"],r["blank"]
                assert key not in g
                measurement=r["grades"]["writer"]
                val=measurement["exact"]
                assert val==int(measurement["correct_without_end"] and measurement["complete"])
                g[key]=val
                if r["same_lengths"]:same_length.add(r["rank"])
        n=len(by_rank)
        assert n==group["families"] and all(len(a)==8 for a in by_rank.values())
        cols=[]
        history=[]
        for blank,label in [(0,"scores"),(1,"blank")]:
            official=group[label]["writer"]
            for mode in ("pictures","exchange"):
                values=[sum(a[mode,i,blank] for i in (0,1)) for a in by_rank.values()]
                assert sum(values)==official["by_mode"][mode]["exact"]
                assert values.count(2)==official["by_mode"][mode]["both"]
                if not blank: cols.append(sum(values))
            hist=Counter(sum(z for (_,_,b),z in a.items() if b==blank) for a in by_rank.values())
            assert hist[4]==official["all_correct"]
            cols.append(hist[4]);history.append(dict(hist))
        delta=group["intact_minus_blank"]["writer"]["all_correct"]
        assert isclose((cols[-2]-cols[-1])/n,delta["delta"],abs_tol=1e-12)
        table.append(textrow(term,n,*cols,interval(delta["interval"])))
        stats[track+"-"+lang]=dict(n=n,same_width=len(same_length),hist=history,delta=delta)
    assert score["primary"]["passed"] is False and score["primary"]["by_language"]["zh"]["families"]==0
    return table,stats


def compact(x):
    score=x.load(G+"result.json")
    rows=x.verify(G+"scores.jsonl.gz",score["evidence"])
    assert len(rows)==6671 and score["draws"]==10000
    study=score["measurements"]
    table=[]
    checks={}
    for lang,title in [("en","English"),("zh","Chinese")]:
        for section,view,label in [("new",None,"additional"),("primary","mixed","earlier")]:
            rec=study["new"][lang] if not view else study[section][view][lang]
            chosen=[r for r in rows if r["section"]==section and r.get("view")==view and r["lang"]==lang]
            by=Counter(r["doc"] for r in chosen)
            assert len(chosen)==rec["questions"]
            assert len(by)==rec["articles"] and set(by.values())=={1 if not view else 2}
            counts=[]
            for method in ("pages","shift","fixed","wide","fresh","shift-erased"):
                hits=sum(int(r["arms"][method]["exact"]) for r in chosen)
                assert hits==rec["scores"][method]["correct"]
                counts.append(hits)
            table.append(textrow(title+", "+label,len(chosen),*counts))
            if view:continue
            for other in ("pages","shift-erased"):
                source=rec["comparisons"]["shift/"+other]["single"]
                signed=[int(r["arms"]["shift"]["exact"])-int(r["arms"][other]["exact"]) for r in chosen]
                assert (signed.count(1),signed.count(-1))==(source["gained"],source["lost"])
                assert isclose(sum(signed)/len(chosen),source["change"])
                checks[lang+"-"+other]=source
    for name in ("shift","fixed","fresh","wide"):
        fit=x.load(G+"find-"+name+".json")
        assert fit["arm"]==name and fit["steps"]==13575
    assert x.load(G+"paint-shift.json")["steps"]==16384
    return table,checks


def clocks(x):
    results={}
    for device in ("cpu","cuda"):
        result=x.load(G+"cost/"+device+"/result.json")
        times=x.verify(G+"cost/"+device+"/times.jsonl.gz",result["ledger"])
        values=defaultdict(dict)
        for r in times:
            assert r["match"] and r["answer"]==r["expected"]
            k=r["arm"]+"/"+r["mode"],r["iteration"]
            key=r["index"],r["language"]
            assert key not in values[k]
            values[k][key]=r["ns"]
        samples=set(values["pages/plain",0])
        assert len(samples)==64
        assert len(values)==6*len(result["timing"])
        for k,a in result["timing"].items():
            assert all(set(values[k,i])==samples for i in range(6))
            costs=[sum(values[k,i].values()) for i in range(6)]
            assert costs==[a["warmup_ns"]]+a["sweeps_ns"]
            ms=median(costs[1:])/64e6
            assert isclose(ms,a["mean_ms_per_request"])
            results[device+"/"+k]=ms
    cpu=x.load(G+"cost/cpu/result.json")
    table=[]
    for k,title in [("pages","Full"),("wide","Wider"),("shift","Compact"),("native","Compact, C++")]:
        hw=cpu["storage"][k]
        assert hw["parameters"]==dict(pages=40566178,wide=1461538,shift=381666,native=381666)[k]
        times=[results.get(d+"/"+k+"/"+m) for d,m in [
            ("cpu","plain"),("cpu","cache"),("cuda","plain")]]
        table.append(textrow(title,f"{hw['parameters']:,}",*(f"{t:.2f}" if t else "--" for t in times)))
    # Each instance is the original output. Text remains selectable in the captions.
    for name in ("river","solar"):
        report=cpu["typed"][name]
        for item in ("source","question","pages","native"):
            f=item+".png"
            x.image(G+"cost/cpu/"+name+"/"+f,report["files"][f])
    return table,results


def glyphs(x):
    m=x.load("ancient/outside/result.json")
    assert m["results"]["whole"]=={"n":2315,"learned":2312,"raw":1968}
    for k in ("first","win","loss","both_wrong"):
        assert m["results"]["first"][k]==m["examples"][k]["ordinal"]
        for v in m["examples"][k]["pixels"].values():
            x.image("ancient/outside/"+v["file"],v["png"])


def retention(x):
    record=x.load(W+"fit.json")
    assert record["steps"]==165707 and record["parameters"]["total"]==54752710
    assert record["corpus"]["actions"]==2004016578
    findings=x.load(W+"generation/ordinary-results.json")["results"]
    table=[]
    for task,name in [("mlqa","MLQA"),("xquad","XQuAD"),("numbers","Short arithmetic"),("mgsm","MGSM")]:
        l=[findings[task][lang+("/intact" if task=="mlqa" else "")] for lang in ("en","zh")]
        assert l[0]["n"]==l[1]["n"]
        table.append(textrow(name,l[0]["n"],*[r["scores"][k]["exact"] for r in l for k in ("prior","writer")]))
    covers=x.load(W+"generation/illustrated-results.json")["scores"]["both"]["intact"]
    assert covers["n"]==1024
    b=covers["counts"]
    assert (b["writer"]["pictures"],b["writer"]["main"],b["prior"]["main"])==(941,572,950)
    assert sum(values["scores"]["writer"]["eos"] for values in findings["translate"].values())==2
    return table



def other(x):
    votes=x.load(G+"cpu/parity.json")["all_inputs"]
    assert votes["n"]==votes["certified"]==votes["same_address"]==votes["same_rgba"]==5631
    assert votes["logits"]==192382981
    clocks=x.load(G+"cost/cpu/result.json")
    dates={title:[round(clocks["cold"][lang]["commands"][title]["seconds"],3)
                     for lang in ("zh","en")] for title in ("pages","native")}
    assert dates=={"pages":[2.974,2.29],"native":[0.188,0.144]}
    which=x.load(G+"offline/browser.json")
    assert which["offline"] and len(which["checks"])==19
    options=x.load(G+"desk/transport.json")["all_inputs"]
    assert options["cells"]==27574 and options["n"]==options["restored"]==64
    assert list(options["per_condition"].values())==[64]*7
    transfer=x.load(W+"replay/result.json")["analysis"]
    assert transfer["permutations"]==dict(events=44,different=44,measured=0,action=0)
    for k,n,changed in [("lift",30,8),("draw",12,12)]:
        b=transfer["probes"][k]
        assert b["n"]==b["total_variation"]==n and b["actual"]==changed
    repeats=x.load(W+"drift/result.json")["combined"]["repetition"]
    assert repeats["text"]["detected"]==254 and repeats["image"]["detected"]==0
    assert repeats["text"]["periods"]=={"1":254}
    atlas=x.load(W+"whole-ink/atlas.json")
    assert atlas["size"]==256*atlas["shapes"]==9658624 and atlas["labels"]==37951
    assert atlas["collisions"]==214 and atlas["direct"]==64
    assert atlas["groups"]==148 and atlas["last_group"]==33
    return dict(cold_seconds=dates,cpu_comparison=votes,forms=options["per_condition"],
                offline=len(which["checks"]), changed=transfer["probes"],
                repetitions={k:v["detected"] for k,v in repeats.items()})



def writing_controls(x):
    """Tie each evaluated writer to the completed exposure schedule."""
    root=W+"reciprocal/"
    fits={}
    for arm,param in (("tied",537019),("separate",561595),("whole",544774)):
        folder=root+arm+"/" if arm!="whole" else W+"whole-ink/"
        fit=x.load(folder+"fit.json")
        assert fit["arm"]==arm and fit["steps"]==fit["selected"]["step"]==165707
        assert fit["parameters"]["total"]==param and fit["elapsed_train"]>0
        assert x.pins[folder+"curve.json"]==fit["curve"]
        assert x.load(folder+"fit-audit.json")["fit"]==x.pins[folder+"fit.json"]
        fits[arm]=fit
    assert fits["whole"]["control"]==x.pins[root+"tied/fit.json"]
    for key in ("batches","replay","corpus"):
        assert all(v[key]==fits["tied"][key] for v in fits.values())
    assert fits["separate"]["frozen_reader"]==fits["tied"]["frozen_reader"]==460117
    assert fits["whole"]["reader_parameters_during_fit"]==0
    return {k:dict(seconds=v["elapsed_train"],parameters=v["parameters"]["total"],weights=v["selected"]["weights"]) for k,v in fits.items()}


def writing_scores(x):
    """Check that the shared control answers retain their original grades."""
    rr=W+"reciprocal/"
    rw=W+"whole-ink/"
    r=x.load(rr+"result.json")
    w=x.load(rw+"result.json")
    assert w["bindings"]["comparison"]==x.pins[rr+"result.json"]
    assert w["rows"]==r["rows"]==15280 and w["draws"]==r["draws"]==10000
    assert w["seed"]==8123241 and r["seed"]==8123054
    panels=[
       ("mlqa","en/intact","exact"),("mlqa","zh/intact","exact"),
       ("xquad","en","exact"),("xquad","zh","exact"),
       ("articles","all/intact","pictures"),("articles","all/intact","main")
    ]
    rows=[]
    def scores(artifact,arm):
        return [artifact["tables"][task][panel]["scores"][arm][field] for task,panel,field in panels]
    denoms=[w["tables"][task][panel]["n"] for task,panel,field in panels]
    assert denoms==[512,512,1190,1190,1024,1024]
    assert scores(r,"full")==[305,81,744,334,941,572]
    for k in ("full","tied/teacher","tied","assistant"):
        assert scores(r,k)==scores(w,k)
    for arm,title,src in (
        ("assistant","Earlier assistant",r),("full","Large",r),
        ("separate","Independent pen",r),("tied","Tied pen",r),
        ("separate/teacher","Independent, fixed",r),("tied/teacher","Tied, fixed",r),
        ("whole","Stamps, fixed",w),("whole/unique","Stamps, unique",w)):
        rows.append(textrow(title,*scores(src,arm)))
    t=w["translation"]["whole"]
    assert t["all"]["n"]==256 and t["zh"]["n"]==t["en"]["n"]==128
    return rows,dict(denominators=denoms,decisions=r["decision"],whole=w["decisions"],
                    repeats=w["repetitions"],translation=t)


def optical_scores(x):
    """Ablations on the inputs. Average physical pages before averaging books."""
    base="column-phase/"
    report=x.load(base+"result.json")
    assert report["model"]==x.pins[base+"fit.json"] and report["freeze"]==x.pins[base+"freeze.json"]
    assert report["seed"]==851603 and report["draws"]==10000
    rows=[]
    for k,label,n in (("ayto","English",33),("omt","Japanese",68)):
        g=report["groups"][k+"/test"]
        assert g["pages"]==n
        for method,name in (("line","Given"),("auto","Inferred")):
            ar=g[method]["arms"]
            vals=[ar[m]["mean"] for m in ("phase","rate","projection")]
            d=g[method]["versus"]
            for j,model in enumerate(("rate","projection"),1):
                assert isclose(d[model]["mean"],vals[0]-vals[j],abs_tol=1.e-12)
            rows.append(textrow(label,n,name,*(f"{v:.5f}" for v in vals),
                            *(f"[{d[m]['interval'][0]*100:.2f}, {d[m]['interval'][1]*100:.2f}]" for m in ("rate","projection"))))
    for group,ok in report["criterion"].items():
        assert ok==all(report["groups"][k+"/test"][group]["versus"][v]["interval"][0]>0
                   for k in ("ayto","omt") for v in ("rate","projection"))
    for (kind,mode),control in {( "ayto/test","auto"):(115376,1426,1432,61711),("omt/test","auto"):(0,574,680,7482),("columns-zh/test/upright","auto"):(0,4,48,615),("columns-zh/test/upright","line"):(0,48,48,615)}.items():
        got=report["groups"][kind][mode]["arms"]["phase"]["counts"]
        assert tuple(got[k] for k in ("outside","whole","lines","gold"))==control
    assert report["criterion"]=={"auto":True,"line":False}
    return rows,report["criterion"]


def optical_font(x):
    base="ancient/recurrent/"
    r=x.load(base+"result.json")
    assert r["freeze"]==x.pins[base+"freeze.json"]
    assert r["parameters"]==[8004,908352]
    rows=[]
    for subset,title,n in (("original","Original",2315),("light","Light",2257),("multiple","Several faces",2119)):
        s=r["results"][subset]
        assert s["n"]==n
        for key in ("small","large","raw"):
            z=s["arms"][key]
            assert isclose(z["rate"],z["correct"]/n)
        h=s["paired"]
        assert s["passed"]==(h["large"]["interval"][0]>-0.02 and h["raw"]["interval"][0]>0)
        rows.append(textrow(title,s["identities"],n,*(s["arms"][a]["correct"] for a in ("small","large","raw")),
                            interval(h["large"]["interval"]),interval(h["raw"]["interval"])))
    recount=x.load(base+"recount.json")
    assert recount["pins"]["result"]==x.pins[base+"result.json"]
    assert recount["verified_choices"]==40146 and recount["recovered_rgba"]==27432
    assert r["deployment"]==[35448,3654024] and r["multiple_index_bytes"]==[11141208]*2
    cpu=x.load(base+"cpu.json")["delivery"]
    for eye,ms in (("large",8.50),("small",2.56)):
        assert cpu[eye]["stored_bytes"]==1185280 and not cpu[eye]["batch_changes"]
        assert round(cpu[eye]["response"]["median_ns"]/256.e6,2)==ms
    o=x.load(base+"missing/result.json")
    assert o["primary"]=="ratio-2" and not o["competitive"]
    for arm,target in (("large",(727,36,0,4)),("small",(414,194,0,3))):
        v=o["methods"][arm][o["primary"]]
        assert (v["present"]["n"],v["missing"]["n"],v["calibration"]["n"])==(801,648,808)
        assert (v["present"]["both_hit"],v["present"]["one_hit"],v["present"]["any_wrong"],v["missing"]["any_wrong"])==target
    bound=x.load(base+"missing/bound.json")
    assert abs(bound["union"]-0.047028)<1.e-6
    return rows,dict(complete=r["passed"],missing=o["competitive"])

def two_prints(x):
    a="ancient/chronicle/"
    f=a+"faces/"
    s=x.load(a+"result.json")
    audit=x.load(a+"recount.json")
    assert audit["signed"]==x.pins[a+"result.json"]
    assert s['decision']['served_absent']==14 and not s['decision']['joint_gain']
    assert audit['primary']['en']['independent'][1]>0>audit['primary']['zh']['independent'][1]
    orig=s['report']['page/serif/original']['language']
    assert [(orig[k]['n'],orig[k]['families']) for k in ('en','zh','bare')]==[(1280,256),(1280,256),(256,256)]
    rows=[]
    for mode,name in [("fixed","First match"),("independent","Independent"),("local","Joint, local"),("joint","Joint, legal")]:
        rows.append(textrow(name,*[orig[k]["arms"][mode]["whole"]for k in ("en","zh","bare")]))
    z=x.load(f+"result.json")
    t=x.load(f+"recount.json")
    assert t["score"]==x.pins[f+"result.json"] and t["recount"]["conditions"]==z["outcomes"]==55494
    assert not any(z["differences"].values()) and z['rule']['whole_arm']
    assert all(v==14 for v in z['rule']['absent_served'].values())
    rows.append(r"\midrule")
    for view in ["sans","alternating","subject"]:
        for arm,name in [('raw','Raw'),('lookup','Lookup'),('whole','All cells')]:
            series=[z["comparison"][view+"/page/"+lang]["methods"][arm]["whole"] for lang in ("en","zh","bare")]
            if view=="sans":
                rows.append(textrow(name,*series))
            if arm=="whole":assert series==[1241,1170,254]
    for lang in ("en","zh"):
        assert z["comparison"]["sans/page/"+lang]["gain"]["lookup"]["ci"][0]>0
    assert z["comparison"]["subject/page/zh"]["gain"]["lookup"]["ci"][1]<0
    parity=x.load(a+"reader/parity.json")
    assert all(k==6882 for k in parity["counts"].values()) and not parity["different"]
    rec=x.load(f+"example/records.json")
    assert t["check"]==rec["check"]==x.pins[f+"portable/check.json"]
    assert len(rec['files'])==9 and [e["stage"] for e in rec["plates"]]==["seal","bronze"]
    for path,h in rec['files'].items():x.image(f+"example/"+path,h)
    for v,case in rec['questions'].items():
        previous=x.load(f+"portable/check.json")["checks"][v]
        assert case["wire"]==previous["wire"] and previous["output"]==rec["reply"]
        assert case["original"][case["selected"]]==rec["stamps"][0]!=case["visible"][case["selected"]]
        assert previous["order"]==[4,1]
    extra=x.load(a+"camera/result.json")["groups"]["different"]
    assert extra["n"]==2765 and extra["families"]==1351
    assert [extra[k]["totals"]["correct"] for k in ("central","full","compact")]==[719,1107,655]
    return rows,dict(sans=z["rule"],times=t["timing"]["ms_each"],independent=audit["primary"],transfer=extra["full"]["totals"])


def pen_cost(x):
    p=W+"reciprocal/"
    summaries={}
    rows=[]
    for device in ("cpu","cuda"):
        d=x.load(p+device+".json")
        assert d['bindings']['score']==x.pins[p+"result.json"]
        assert (d["cases"],d["warmup"],d["measured"])==(34,1,5)
        for mode,name in (("large","Larger"),("tied","Shared"),("separate","Separate")):
            a=d["timing"][mode]
            r=d["restore"][mode]
            total=sum(r["parameters"])
            assert total==r["total"] and r["tensor_bytes"]==4*total
            assert (a["first_ink"],a["first_action"],a["identical_repeats"])==(34,34,5)
            clock=[a["timing"][k] for k in ("total","step")]
            for v in clock:
                assert isclose(v["ms_per_case"],median(v["panel_ms"])/34)
            rows.append(textrow(device.upper(),name,f"{total:,}",*(f"{v['ms_per_case']:.2f}" for v in clock),a["outputs"]["cells"],a["prior"]["exact"]))
    for method in ("tied","separate"):
        data=x.load(p+method+"/generation/separation.json")
        training=data["training"]
        assert training["changed_draws"]==0 and training["draws"]==80
        assert data["freeze"]==x.pins[p+method+"/generation/freeze.json"]
        summaries[method]=data["free"]
        if method=="tied":
            assert training["adjacent"]["max_duality_error"]<3e-14
            b=data["free"]["representations"]["bfloat16"]
            assert b["linear"]["values"]==255704 and not b["linear"]["ambiguous_values"]
            assert b["local"]["distinct_pairs"]==8
    return rows,summaries



def hidden_states(x):
    """Rebuild counts from the three individual runs and check the article intervals."""
    def get(f):
        return x.load("jepa/"+f+".json")
    r=get("result")
    c=get("costs")
    q=get("recount")
    runs=get("freeze")
    assert r["predictions"]==x.pins["jepa/freeze.json"]==get("verified")["predictions"]
    assert q["result"]==x.pins["jepa/result.json"] and q["interval_drift"]<1e-12
    assert r["seeds"]==[604107,604108,604109] and r["draws"]==10000
    assert c["steps"]==222450 and c["present"]==7086720 and len(c["runs"])==15
    assert c["jobs"]==x.pins["jepa/jobs.json"] and c["dimensions"]==dict(reader=381666,predictor=16704,training=780036)
    assert runs["counts"]["returns"]==101280==q["counts"]["responses"] and q["counts"]["intervals"]==229
    assert all(not r["decision"][k] for k in ("qualifies","attribution","transfer"))
    rows=[]
    tab={}
    for tag,key,expected,joined in [
        ("MLQA English","extra/same/en",498,False),
        ("MLQA Chinese","extra/same/zh",705,False),
        ("DRCD first","development/original/zh",606,False),
        ("DRCD second","development/alternate/zh",606,False),
        ("DRCD both","development/alternate/zh",606,True),
        ("Changed forms","altered/forms/zh",176,True),
    ]:
        p=r["paired" if joined else "single"][key]
        assert p["n"]==expected
        arms=("detached","whole","same","displaced","effect")
        sums=[sum(p["by_seed"][k]) for k in arms]
        effect=p["tests"]["effect-detached"]
        diff=100*(sums[-1]-sums[0])/(3*expected)
        assert abs(diff-100*effect["mean"])<1.e-12
        lo,hi=(100*v for v in effect["ci"])
        ci=f"{diff:+.2f}\\;[{lo:.2f}, {hi:.2f}]"
        rows.append(textrow(tag,expected,*(f"{n/3:.1f}" for n in sums),"$"+ci+"$"))
        tab[tag]=dict(zip(arms,sums),delta=diff,interval=[lo,hi])
    assert tab["MLQA Chinese"]["interval"][0]>0 and tab["DRCD both"]["interval"][0]<0
    return rows,dict(results=tab,complete=get("verified")["checks"],seconds=c["total"]["rank_seconds"],joules=c["total"]["board_joules"])



def reading_styles(x):
    """Two-coordinate visual localization and the assignment of letter pictures."""
    root="ilm/book/address/"
    web="style/set/portable/"
    def get(name):return x.load(root+name+".json")
    def pin(name):return x.pins[root+name+".json"]
    base=get("result")
    counts=get("jobs")
    assert get("recount")["grade"]==pin("result")
    assert counts["steps"]==29664 and counts["counts"]["fixed"]["reader"]==130530
    assert get("ceiling")["results"]["test"]["upper_at_budget"]==81
    individual=get("style/result")
    suite=get("style/set/result")
    assert suite["decision"] and individual["decision"]=="align"
    assert get("style/set/replay")["result"]==pin("style/set/result")
    assert get("style/fit")["bytes"]==13476
    mark=get("style/set/letters")["modes"]["align"]["26"]
    z=mark["total"]
    assert (mark["count"],z["all"],z["whole"],z["marks"],z["now"])==(309,42,229,6956,7599)
    assert z["now"]-z["marks"]==z["gains"]-z["losses"]
    assert get(web+"letters")["decisions"]==66744
    ribbons=get(web+"examples/pixels")
    assert ribbons["interface"]==pin(web+"interface")
    for run in get(web+"interface")["cases"][:2]:
        example=ribbons["examples"][run["key"]]
        reads=example["readings"]
        assert [reads[k] for k in ("isolated","word","set")]==[run["calibrated"]["localText"],run["plain"]["jointText"],run["calibrated"]["jointText"]]
        for file,spec in example["files"].items():
            assert spec["layout"][-1]==len(run["key"])
            x.image(root+web+"examples/"+file,spec["ribbon"])
    rows=[]
    report={}
    for split,n in (("dev",281),("test",292)):
        blocks=base["panels"][split+"/ordinary"]
        previous=blocks["methods"]
        assert blocks["n"]==n and previous["predict-blind"]["joint"]["hits"]==0
        assert previous["fixed-blind"]["joint"]["hits"]==0
        effects=suite["record"][split]["fixed"]
        report[split]=dict(gain=effects["gap"]["page"],raw=previous,faces={})
        for id_,label in [("ordinary","Original"),("serif","DejaVu Serif"),("italic","Lato Italic"),("mono","Ubuntu Mono")]:
            earlier=individual["panels"][split]["fixed"][id_]["score"]
            joint=effects[id_]["scores"]
            v=[earlier[key]["joint"]["hits"] for key in ("raw","nearest","align")]
            assert joint["align"]["joint"]==v[-1]
            assert joint["page"]["negative"]==n
            if id_ in ("ordinary","serif"):
                assert v[0]==base["panels"][split+"/"+id_]["methods"]["fixed"]["joint"]["hits"]
            report[split]["faces"][id_]=v+[joint["page"]["joint"],joint["page"]["both_cells"]]
            if split=="test":
                a,b,c=report["dev"]["faces"][id_][2:5]
                rows.append(textrow(label,a,b,*report["test"]["faces"][id_]))
    assert report["test"]["faces"]["mono"]==[120,167,167,279,251]
    return rows,dict(letters=mark,panels=report)



def language_prediction(x):
    root="jepa/semantics/"
    def load(k): return x.load(root+k+".json")
    def pin(k): return x.pins[root+k+".json"]
    grade,report,budget=map(load,("result","recount","account"))
    assert report["result"]==pin("result") and report["decision"]==grade["decision"]
    assert grade["predictions"]==pin("freeze") and grade["verified"]==pin("verified")
    assert not grade["decision"]["passed"] and not grade["decision"]["hiding"]
    assert all(grade["decision"]["retained"].values()) and all(grade["decision"]["erasure"].values())
    assert report["counts"]=={"responses":81024,"questions":6752,"intervals":181}
    for k,digest in budget["files"].items():assert pin(k)==digest
    names=load("jobs")["modes"]
    assert names==["hidden","moved","detached","visible"]
    starts,secs,measured=[],0,0
    for task in names:
        for seed in load("jobs")["seeds"]:
            s=load(f"fits/{task}-{seed}")
            assert s["steps"]==14830 and s["probe"]["invariant"]
            assert s["parameters"]["total"]==381666 and s["masks"]>0
            r,=s["runs"]
            a,=r["board_before"]["boards"]
            c,=r["board_after"]["boards"]
            assert a["uuid"]==c["uuid"]
            starts.append(s["initial"])
            secs+=s["train_seconds"]
            measured+=c["millijoules"]-a["millijoules"]
    assert len(starts)==12 and budget["registered_steps"]==177960
    assert abs(budget["students"]["seconds"]-secs)<1.e-6 and measured==budget["students"]["millijoules"]
    def ci(panel,other):
        return "["+", ".join(f"{v*100:+.2f}" for v in panel["tests"]["hidden-"+other]["ci"])+"]"
    rows=[]
    for key,title in [("extra/same/zh","Chinese"),("mixed/mixed/zh","Chinese, mixed"),("extra/same/en","English"),("mixed/mixed/en","English, mixed"),("development/original/zh","DRCD dev.")]:
        entry=grade["single"][key]
        counts=[f"{sum(entry['by_seed'][mode])/3:.1f}" for mode in names]
        rows.append(textrow(title,entry["n"],*counts,"$"+ci(entry,'moved')+"$","$"+ci(entry,'detached')+"$"))
    assert grade["both"]["zh"]["by_seed"]["hidden"]==[5]*3
    assert load("mentor")["marks"]==13620767
    assert load("verified")["checks"]["legal"]==2587537044
    return rows, dict(review=report["counts"],operating=budget["students"],probe=budget["check"])



def changing_ink(x):
    root=G+"swaps/"
    def report(rel,verified):
        path=root+rel
        info=x.load(path+"result.json")
        assert info["freeze"]==x.pins[path+"freeze.json"]
        assert info[verified]==x.pins[path+{"verified":"verification","audit":"audit","check":"verified"}[verified]+".json"]
        return info
    initial=report("", "verified")
    rotations=report("rotation/","audit")
    steps=[x.load(root+k+".json") for k in ("repeat","mean","worst")]
    assert len({r["initial"] for r in steps})==1
    assert all(r["registration"]==x.pins[root+"jobs.json"] and r["parameters"]==381666 and r["steps"]==8192 for r in steps)
    assert initial["eligible"]["n"]==93 and initial["all_cases"]["n"]==180
    r="rotation/external/"
    cases=report(r,"check")["by_language"]
    more=report(r+"drop/","check")["by_language"]["en"]
    check=x.load(root+r+"cpu/result.json")
    assert check["parity"] and sum(y["exact"] for y in check["readers"].values())==4608
    assert cases["en"]["pages"]==1 and not cases["en"]["qualified"]
    assert (cases["zh"]["pages"],cases["zh"]["clusters"],more["pages"])==(128,93,127)
    rows=[]
    for k,title in zip(("shift","repeat","mean","worst"),("Parent","Repeat","Mean","Largest")):
        def count(j):
            a=j["metrics"]["pictures"][k]
            return [a["exact"],j["metrics"]["erased"][k]["exact"],a["complete"]]
        mlqa=[rotations["by_language"][l+"/four/question"][k]["complete"] for l in ("en","zh")]
        rows.append(textrow(title,initial["eligible"]["arms"][k]["seen"], *mlqa,*count(cases["zh"]), *count(more)))
    assert not any(j["advantage"] for j in (more,cases["zh"]))
    return rows,dict(primary=[i["paired"]["worst-mean/complete"] for i in (cases["zh"],more)], restorable=check["parity"])



def whole_lines(x):
    root=W+"library/photographs/lines/"
    def row(key): return x.load(root+key+".json")
    arms=("flat","symbol","predict","exchange")
    scored=row("result")
    assert row("recount")["input"]==x.pins[root+"result.json"]
    assert scored["freeze"]==x.pins[root+"freeze.json"]
    assert scored["control"]==x.pins[root+"canonical.json"]
    assert row("press")["rows"]==184800 and len(row("press")["documents"])==6656
    fits=[row(m) for m in arms]
    assert all(s["steps"]==11550 for s in fits) and len({s["initial"] for s in fits})==1
    assert [v["parameters"]["total"] for v in fits]==[3004930,247220,247220,247220]
    assert row("symbols")["hamming_spectrum"]=={"0":1,"5":672,"6":2688,"7":10176,"8":15024}
    rows=[]
    for group,task,label,styles,n in [
        ("earlier","record","Illustrated entry",("sans","serif"),512),
        ("browser","title","Browser subject",("regular","ming"),256)]:
        for lang in ("en","zh"):
            for style in styles:
                short=("test_" if group=="browser" else "")+lang+"_"+style
                d=scored[group][short]["summary"]
                assert d["n"]==n
                scores=[d["methods"][m]["working"][task] for m in arms]
                rows.append(textrow(label,lang.upper()+" "+style.capitalize(),n,d.get("previous","---"),d["typed"],*scores))
    assert sum(g["summary"]["methods"]["predict"]["working"]["record"] for g in scored["earlier"].values())==1837
    assert sum(g["summary"]["previous"] for g in scored["earlier"].values())==584
    observed=row("alignment/result")["totals"]["browser/predict/test/en/ming/all"]["working"]
    assert [observed[k] for k in ("selected","visible","unique","missed_correct")]==[109,245,238,133]
    p=scored["paragraph"]["all"]
    assert (p["n"],p["visible_size"],p["size"])==(624,222208,253100)
    check=p["methods"]["predict"]["working"]
    assert (check["compact_errors"],check["errors"],check["exact"])==(1610,2856,74)
    host=row("host/result")
    variants=sum(host["comparisons"][a]["working_ink"] for a in ("earlier","browser","paragraph"))
    assert variants==134
    cached=row("index/result")
    assert cached["bytes"]==7533072
    assert [round(cached["median"][k],2) for k in ("rebuilt","registry")]==[10.24,2.24]
    return rows,dict(qualification=scored["decisions"],paragraph=check,alignment=observed,
        cpu_changes=variants,cold=cached["median"])




def occurrence_match(x):
    prefix=W+"library/photographs/lines/context/"
    def read(k):return x.load(prefix+k+".json")
    def pin(k):return x.pins[prefix+k+".json"]
    fits=[read(k) for k in ("repeat","fits/print","fits/context","fits/rotate")]
    assert all(s["steps"]==13200 and s["parameters"]["total"]==247220 for s in fits)
    assert len({s["initial"] for s in fits})==1
    for group in zip(*(v["history"] for v in fits),strict=True):
        assert all(len({z[k] for z in group})==1 for k in ("order","rng"))
    assert all(sum(a["stats"]["hidden"] for a in v["history"])==5772769 for v in fits)
    res=read("result")
    chk=read("recount")
    position=read("placement/result")
    assert res["freeze"]==pin("freeze") and chk["input"]==position["input"]==pin("result") and position["recount"]==pin("recount")
    assert res["decisions"]["eligible"]==None and res["decisions"]["effects"]==dict(breadth=True,occurrence=False,within_two=False)
    methods=("predict","flat","repeat","print","context","rotate")
    table=[]
    for name,setting,faces in [("browser","First",("regular","ming")),("second","Reworded",("ming","mono"))]:
        for lang in ("en","zh"):
            for face in faces:
                g=res[name]["test_"+lang+"_"+face]["summary"]
                assert g["n"]==256
                table.append(textrow(setting,dict(en="English",zh="Chinese")[lang],face.title(),
                          *(g["methods"][m]["working"]["title"] for m in methods)))
    t=position["table"]["second/test_zh_mono/context"]["counts"]
    assert [t[k] for k in ["visible","selected","missed_correct","overlap","multiple"]]==[253,116,136,131,135]
    rotations=[h['rotation'] for h in fits[-1]['history']]
    assert (len(rotations),sum(r["sites"] for r in rotations),sum(r["unchanged"] for r in rotations))==(16,46175072,101694)
    contrasts=[]
    outcomes={}
    for m in ("print-repeat","context-print","context-rotate","context-flat"):
        items=[res["second"]["test_"+lang]["paired"][m] for lang in ("en","zh")]
        assert all(d["units"]==256 and d["delta"]==(d["gain"]-d["loss"])/512 for d in items)
        outcomes[m]=items
        def cell(d):
            l,r=d["bounds"]
            return f'{100*d["delta"]:.2f} [{100*l:.2f}, {100*r:.2f}]'
        contrasts.append(textrow(m.replace("-"," minus ").capitalize(),*map(cell,items)))
    return table,contrasts,dict(contrasts=outcomes,located=t)



L=W+"glyph-law/"


def picture_law(x):
    plan=x.load(L+"inputs.json")
    source=W+"whole-ink/atlas.json"
    assert x.pins[source]==plan["bank"] and x.pins[L+"design.md"]==plan["design"]
    assert x.pins[L+"translations.json"]==plan["panel"]
    atlas=x.load(source)
    sizes=[1]*256+[256]*146+[97]
    n=sum(sizes)
    assert n==atlas["shapes"] and n*256==atlas["size"]
    assert atlas["collisions"]==214 and atlas["labels"]==37951
    arms=plan["variants"]
    rows=[]
    heads={"repeat":262912,"dense":n*256,"shared":256*len(sizes)+2*256*112+2*147*112}
    for arm,paint in heads.items():
        info=arms[arm]
        assert paint==info["paint"] and info["backbone"]==54489798
        assert paint+info["backbone"]==info["parameters"]
        rows.append(textrow(arm.title(),f"{paint:,}",f"{info['parameters']:,}",f"{100*paint/info['parameters']:.2f}"))
    ratio=heads["dense"]/heads["shared"]
    kept=arms["shared"]["parameters"]/arms["dense"]["parameters"]
    assert round(ratio,2)==49.93 and round(100*(1-kept),1)==14.8
    assert [plan["plan"][k] for k in ("updates","requests","actions")]==[45147,8396580,634132504]
    return rows,dict(readout=ratio,retained_fraction=kept,groups=len(sizes),full_rows=sizes.count(256),last=sizes[-1])



def interactions(x):
    stem="jepa/interactions/"
    reading=x.load(stem+"result.json")
    assert reading["draws"]==10000
    c,d,q=(reading["paired"][key] for key in ("external/zh","drop/en","external/en"))
    assert [(t["clusters"],t["articles"]) for t in (c,d,q)]==[(93,128),(127,127),(1,1)]
    rows=[]
    diags={}
    for name in ("detached","displaced","whole","interaction"):
        run=x.load(stem+name+".json")
        assert run["steps"]==8192 and run["parameters"]==381666
        g=run["diagnostics"]
        assert g["steps"]==128 and g["predicted"]["dimension"]==64
        rank=g["predicted"]["effective_rank"]
        cos=g["interaction_cos"]
        diags[name]=(cos,rank)
        def cells(t):
            z=t["totals"][name]
            p,b=z["pictures"],z["erased"]
            assert p["exact"]-b["exact"]==z["adjusted"]
            assert 8*p["complete"]<=p["exact"]<=8*t["articles"]
            return (p["exact"],b["exact"],p["complete"])
        rows.append(textrow(name.title(),f"{cos:.3f}",f"{rank:.2f}",*cells(c),*cells(d)))
    change={}
    for t,lang in ((c,"zh"),(d,"en")):
        paired=t["paired"]["detached"]
        change[lang]={}
        for key,z in (("pictures","exact"),("adjusted",None)):
            def count(arm):
                out=t["totals"][arm][key]
                return out if z is None else out[z]
            delta=count("interaction")-count("detached")
            h=paired[key]
            assert isclose(h["delta"],delta/(8*t["articles"]))
            assert h["lower"]<=0<=h["upper"]
            change[lang][key]=[delta,*[h[k] for k in ("delta","lower","upper")]]
    assert [q["totals"][a]["pictures"]["exact"] for a in diags]==[3,4,2,3]
    grid=x.load(stem+"grid/reuse/result.json")
    panels=list(grid["panels"].values())
    totals=[sum(t[k] for t in panels) for k in ("requests","legal","differing_scores","address","maxima","pixels")]
    assert totals==[6566,311110122,0,6566,6566,6566]
    factors={}
    for lang in ("en","zh"):
        p=grid["timed"][lang+"_train"]["summary_ms"]
        factors[lang]=[p["torch"]/p["project"],p["single"]/p["shared"],p["single"]/p["warm"]]
    return rows,dict(training=diags,difference=change,fields=factors,parity=totals)




def library_scores(x):
    path=W+"library/"
    second=path+"singles/refinement/reuse/"
    first=x.load(path+"result.json")
    r=x.load(second+"result.json")
    train=x.load(second+"fit.json")
    for k in (path,second):
        assert x.load(k+"recount.json")["result"]==x.pins[k+"result.json"]
    inputs=first["overall"]
    assert (inputs["requests"],inputs["families"])==(1024,256)
    earlier=[]
    for arm,name in [("address","Draft"),("selected","Pointer"),("exchanged","Exchanged"),("given","Supplied"),("assistant","Text assistant")]:
        t=inputs["totals"][arm]
        earlier.append(textrow(name,*[t[k]for k in ("entry","name","tone","pictures","main","full_statement")]))
    assert inputs["totals"]["selected"]["main"]==548
    assert r["policy"]=="full"
    assert train["trainable"]==2560 and train["updates"]==sum(p["updates"] for p in train["passes"])==4232
    assert train["passes"][-1]["stats"]["distilled"]["winner_equal"]==474635
    assert all(p["rows"]==129440 for p in train["passes"])
    assert train["approximation"]["correction"]["rank"]==4
    allarms=[("original","Draft",0),("full","Full",82305),("rank4","Truncate",2945),("shared","Reuse",385),("replacement","Replace",2945),("correction","Residual",2945),("distilled","Distil",2945)]
    later=[]
    m=r["metrics"]
    for k in ("dev_intact","test_intact","previous_selected"):
        z=m[k]
        assert z["n"]==1024 and z["families"]==256
        assert z["paired"]["distilled_strict_full"]["zero"]==z["n"]
    for arm,name,extra in allarms:
        a,b,c=[m[k]["totals"][arm]for k in ("dev_intact","test_intact","previous_selected")]
        later.append(textrow(name,f"{extra:,}",a["strict"],b["strict"],a["grounded"],b["grounded"],c["grounded"]))
    j=m["test_intact"]["paired"]["distilled_grounded_full"]
    assert j["positive"]==0 and j["negative"]==7 and j["interval"][0]<-0.01
    assert m["previous_selected"]["totals"]["original"]["grounded"]==inputs["totals"]["selected"]["full_statement"]
    return earlier,later,dict(quote=j,pointer=inputs["totals"]["selected"],training_seconds=train["measured"]["wall_seconds"])




def wider_adjustment(x):
    path=W+"library/singles/refinement/reuse/width/"
    fn=lambda name:x.load(path+name+".json")
    r=fn("result")
    model=fn("fit")
    host=fn("serving")
    assert fn("recount")["result"]==x.pins[path+"result.json"]
    assert r["policy"]=="distilled" and len(r["checks"]["distilled"])==22 and all(r["checks"]["distilled"].values())
    assert 12*(384+256)==model["trainable"]==7680
    assert all(p["rows"]==129440 for p in model["passes"]) and model["updates"]==4232
    assert round(model["cost"]["wall_seconds"],1)==193.2
    m=r["metrics"]
    rows=[]
    for arm,name in [("original","Draft"),("full","Full"),("narrow","Four"),("initial","Twelve, initial"),("distilled","Twelve, distilled")]:
        a,b,c=[m[k]["totals"][arm] for k in ("dev_intact","test_intact","previous_selected")]
        rows.append(textrow(name,a["strict"],b["strict"],a["grounded"],b["grounded"],c["strict"],c["grounded"]))
    gain={k:m[k]["paired"]["distilled_strict_full"]for k in ("dev_intact","test_intact")}
    assert all(t["positive"]==0 for t in gain.values()) and sum(t["negative"]for t in gain.values())==3
    o=host["counts"]["distilled"]
    assert [o[k]for k in ("lift","same_position","same_ink")]==[638,636,637]
    timings=[host["summary"][k]["median"] for k in ("full","distilled")]
    assert [round(t,2)for t in timings]==[64.21,63.45]
    return rows,dict(paired=gain,seconds=timings)




def endpoints(x):
    prefix=W+"library/photographs/lines/context/boundaries/"
    def read(k): return x.load(prefix+k+".json")
    fresh=read("fresh")
    stable=read("stability")["sums"]
    assert not any(fresh["tests"].values()) and fresh["draws"]==10000
    order=fresh["methods"]
    assert order==["parent","clean","guide","damage","transport"]
    rows=[]
    checks={}
    for eye in ("typed","predict","context"):
        totals=[0]*5
        for name,label in (("han","Han"),("compound","Han group"),("english","English")):
            c=fresh["counts"][eye][name]["both"]
            n=128 if eye=="typed" else 256
            vis=c["parent"]["visible"]
            scores=[]
            for j,m in enumerate(order):
                t=c[m]
                assert t["visible"]==vis and t["matched"]<=vis and t["calls"]==n
                scores.append(t["matched"])
                totals[j]+=scores[-1]
            rows.append(textrow(eye.title(),label,n,vis,*scores))
        z=fresh["intervals"][eye]["all"]["transport_parent"]
        assert isclose(z["delta"],(totals[-1]-totals[0])/(3*n))
        checks[eye]=dict(totals=totals,paired=z)
    assert checks["predict"]["totals"][::4]==[392,381]
    for m,expect in (("predict",[344,231,168,143,23]),("context",[554,463,376,340,32])):
        a=stable[m+"/all"]["transport"]
        assert [a[k]for k in ("n","agrees","certificate","both","certified_wrong_ink")]==expect
    assert stable["predict/long"]["transport"]["lost_new"]==3
    return rows,checks



def student_count(x):
    base=L+"student/"
    original=x.load(L+"inputs.json")["variants"]["shared"]
    trial=x.load(base+"transfer.json")
    new=trial["initial"]
    assert trial["protocol"]==x.pins[base+"protocol.md"]
    rare=x.load(base+"rare.json")
    assert (rare["probe"],rare["first"])==(x.pins[base+"rare-probe.md"],x.pins[base+"transfer.json"])
    assert trial["comparison"]["labels_in_groups"]==0
    assert len({t[-2] for t in rare["arms"]["rare"]["rows"]})==16
    assert all(1<=t[-1]<=8 for t in rare["arms"]["rare"]["rows"])
    loss=rare["arms"]["rare"]["authentic"]
    assert loss["smaller_variance"]==16
    numbers=[round(loss["mean_variance_estimate"],4),round(loss["mean_variance_one_teacher_symbol"],3),round(loss["mean_residual_mass"],3)]
    assert numbers==[0.0091,0.692,0.726]
    more=x.load(base+"additional.json")
    assert more["pairs"]==224 and more["counts"]=={"opus":112,"flores":112} and more["qualified"]
    a,b=tuple([w["backbone"],w["paint"],908352,460117]for w in(original,new))
    assert (sum(a),sum(b))==(56051707,5476147) and round(sum(a)/sum(b),2)==10.24
    names=["Body","Pen","Camera","Optional interpreter"]
    rows=[textrow(k,f"{u:,}",f"{v:,}")for k,u,v in zip(names,a,b)]
    return rows,dict(teacher=a,student=b,comparison=numbers,ratio=sum(a)/sum(b))



def writing_quality(x):
    parent="page-encoder/writing/glyph-law/"
    folder=parent+"translations/"
    result=x.load(folder+"result.json")
    closure=x.load(folder+"freeze.json")
    assert x.pins[folder+"result.json"]=="1b435b493a4219dd6c18bbe149ec660e5f5835e7491d3b786f735ff6cf879b54"
    assert x.pins[folder+"freeze.json"]==result["source"]=="f2bc07cb2505b108e18a146445b8f553c42e2e70a67f80793e746ae71c71a85d"
    costs=[]
    output=[]
    names=["address","repeat","dense","shared","assistant"]
    labels=["Address","Repeat","Dense","Shared","Text"]
    sections=["opus_en","opus_zh","flores_en","flores_zh"]
    measures={}
    for name,label in zip(names,labels):
        record=x.load(folder+name+".json")
        assert x.pins[folder+name+".json"]==closure["arms"][name] and record["arm"]==name
        assert record["outputs"]["translations"]["n"]==result["n"]==2048
        a=[result["groups"][group]["arms"][name]["scores"] for group in sections]
        b=[g["ended_chrf"] for g in a]
        exact=sum(g["exact"]for g in a)
        ends=sum(g["ended"]for g in a)
        assert isclose(sum(b)/4,result["estimates"]["macro"]["value"][name])
        elapsed=record["outputs"]["translations"]["seconds"]
        output.append(textrow(label,*[f"{d:.3f}"for d in b],f"{sum(b)/4:.4f}",f"{ends:,}",exact,f"{elapsed:.1f}"))
        measures[name]=[b,ends,exact,elapsed]
        if name in ("shared","repeat","dense"):
            doc=x.load(parent+name+"/fit.json")
            assert x.pins[parent+name+"/fit.json"]==record["release"] and doc["weights"]==record["model"]
            assert doc["updates"]==45147 and doc["active"]==634132504 and doc["draws"]==564935430
            s=doc["sessions"]
            costs.append([sum(v["cost"]["wall_seconds"] for v in s),max(v["cost"]["allocated"] for v in s)/2**30,sum(v["board_joules"]for v in s)/1e6])
    assert [[round(u[0],1),round(u[1],2),round(u[2],3)] for u in costs]==[[4833.4,6.9,1.426],[5829.8,7.72,1.724],[5084.4,6.89,1.497]]
    assert set(k for k,v in result["decision"]["shared"]["conditions"].items() if not v)=={"opus_en_ends","flores_en_ends"}
    diff=result["estimates"]["macro"]["differences"]
    compare=[[round(diff["shared_minus_"+a][c],4) for c in ("mean","lo","hi")] for a in ("address","repeat","dense","assistant")]
    assert compare==[[.0589,.0523,.0657],[.0436,.0378,.0493],[-.0069,-.0117,-.002],[-.0949,-.1019,-.0879]]
    return output,dict(quality=measures,comparisons=compare,seconds_gib_mj=costs)



def writing_transfer(x):
    folder="page-encoder/writing/glyph-law/retention/"
    f=folder+"result.json"
    r=x.load(f)
    assert x.pins[f]=="ed37e563cf65c57d9a26ffa85ea89b7ea5c6e20bf3df8267edf820562a0a85c1"
    assert r["freeze"]==x.pins[folder+"freeze.json"]=="4b1c8353db0fe44bd7d4720125c9a72879ded1b5ad9dd0eff044d5dd84321202"
    models=["address","repeat","dense","shared"]
    ordered=[]
    for prefix,name in (("numbers","Arithmetic"),("mgsm","MGSM"),("xquad","XQuAD"),("mlqa","MLQA")):
        for lang in ("en","zh"):
            ordered.append((prefix+"/"+lang+("/intact" if prefix=="mlqa" else ""),name+" "+lang.capitalize()))
    for layout,name in (("intact","Illustrated entry"),("reverse","Reversed order"),("substitute","Substituted entry"),("compact","Autonomous lookup")):
        ordered.append(("books/all/"+layout,name))
    ordered.extend(("transfer/all/"+k+"/intact/both","New image "+k.capitalize()) for k in ("en","zh"))
    assert set(r["decisions"]["shared"]["conditions"])==set(t for t,_ in ordered)
    table=[]
    checks={}
    for tag,name in ordered:
        a=r["statistics"][tag]
        n=a["n"]
        k=a["criterion"]
        values=[a["sums"][m][k]for m in models]
        assert all(int(v)==v and 0<=v<=n for v in values)
        for m,v in zip(models[1:],values[1:]):
            assert (50*(v-values[0])>=-n)==r["decisions"][m]["conditions"][tag]
        checks[tag]=[n]+values
        table.append(textrow(name,f"{n:,}",*[f"{int(v):,}" for v in values]))
    physical={}
    for m in models:
        p=folder+m+"-reading.json"
        a=x.load(p)
        assert x.pins[p]==r["readbacks"][m] and a["freeze"]==r["freeze"]
        for row in a["events"].values():
            assert row["generated"]+row["lifted"]==row["cells"]
        physical[m]={k:sum(v[k] for v in a["events"].values())for k in ["rows","cells","generated","lifted","unnamed"]}
        assert physical[m]["rows"]==15280
    return table,dict(retention=checks,physical=physical)



def spelling_map(x):
    folder="page-encoder/writing/glyph-law/spell/"
    def file(f):
        return folder+f+".json"
    a,b,c,d=[x.load(file(k))for k in ("compiled","verified","original","printable/result")]
    assert x.pins[file("compiled")]==b["compiled"]
    assert x.pins[file("verified")]==c["audit"]
    assert c["source"]==x.pins["page-encoder/writing/glyph-law/translations/result.json"]
    assert x.pins[file("original")]==d["reference"]=="9332b4335192b9c70f0d6b835fefa6993de328b96005f27a299bd8517f62c3fc"
    assert x.pins[file("printable/result")]=="167e78c5d734910ed8971df11cb4dadb0ddc8929bb0ea3d8b00f881321fd0fec"
    assert d["compiled"]==x.pins[file("printable/encoded")]
    t=a["counts"]
    assert t["unique"]+t["ambiguous"]==d["verified"]["drawings"]==37729
    assert t["different_unique"]+t["different_ambiguous"]==b["counts"]["ordinary_outside"]
    assert d["total"]==sum(d["assets"].values())==9813898
    assert b["counts"]["ordinary_changes"]==b["counts"]["compatible_changes"]==0
    assert c["latency"]["stamps"]==3396
    table=[]
    for name in ("shared","dense"):
        h=c["counts"][name]
        assert h["replies"]==2048 and h["different"]==0
        scores=c["stats"][name]["macro"]
        p=scores["scores"]
        assert p["learned"]==p["compiled"]
        ci=scores["effects"]["compatible_minus_learned"]
        assert abs(p["compatible"]-p["learned"]-ci["mean"])<1e-12
        table.append(textrow(name.title(),*[f"{h[k]:,}"for k in ("draws","ambiguous","restricted")],
          *[format(p[k],".6f") for k in ("unique","learned","compatible")]))
    return table,dict(inputs=t,checks=b["counts"],occurrences=c["counts"],
        macro={k:v["macro"] for k,v in c["stats"].items()},seconds=c["latency"]["medians"],assets=d["assets"])


def bilingual_modes(x):
    root="page-encoder/writing/glyph-law/"
    book=root+"agreement/"
    first=x.load(book+"diagnosis.json")
    check=x.load(book+"diagnosis_replay.json")
    assert first["retention"]==x.pins[root+"retention/result.json"]
    assert check["diagnosis"]==x.pins[book+"diagnosis.json"]
    assert (first["cases"],check["answers"],check["groups"])==(1280,5120,240)
    table=[]
    for model in ("address","repeat","dense","shared"):
        r=first["arms"][model]
        p=r["families"]["all"]
        assert p["families"]==640 and p["both"]+p["only_en"]+p["only_zh"]+p["neither"]==640
        for lang in ("en","zh"):
            cell=r["responses"]["all/"+lang]
            y=cell["outcomes"]
            assert sum(y.values())==cell["n"]==640 and p["both"]+p["only_"+lang]==y["exact"]
            assert cell["run_upper"]==y["exact"]+y["contains"]
            table.append(textrow(model.title() if lang=="en" else "",lang.upper(),
                    *(y[k] for k in ("exact","wrong_number","contains","other","bad_end")),
                    p["both"] if lang=="en" else ""))
    return table,dict(shared=first["arms"]["shared"],recount=check)




def edge_probability(x):
    r="page-encoder/writing/glyph-law/agreement/"
    material=x.load(r+"material.json")
    census=x.load(r+"bound.json")
    audit=x.load(r+"bound_check.json")
    assert census["material"]==x.pins[r+"material.json"] and audit["bound"]==x.pins[r+"bound.json"]
    assert audit["source"]==census["train"]==material["train"]
    assert audit["equations"]==material["counts"]["pairs"]==589824
    assert material["qualified"] and material["held"]["families"]==768
    assert max(audit["max_abs"],census["max_error"])<1e-10
    rows=[]
    for label,key,alias in (("None","all","plain"),("Operation","given_operation","operation"),
                         ("Operation and band","given_block","block")):
        values=census[key]
        a,b=values["first"],values["last"]
        delta=values["first_minus_last"]
        assert abs(delta-audit[alias])<1e-10 and abs(delta-a["plain"]+b["plain"])<1e-10
        assert abs(delta-a["occupied"]+b["occupied"])<1e-10 and abs(delta)<=values["budget"]
        assert abs(a["known"]-b["known"])<1e-10
        rows.append(textrow(label,"%.4f"%a["plain"],"%.4f"%b["plain"],"$%+.4f$"%delta,"%.4f"%a["known"],"%.4f"%values["budget"]))
    plus=[census["blocks"]["+/"+name]["first_minus_last"] for name in ["short","medium","long"]]
    assert min(plus)>.661 and max(plus)<.670 and census["operations"]["+"]["first_minus_last"]<-.1594
    return rows,dict(census=census["all"],addition=plus,checks=audit["checks"])



def shared_corrections(inputs):
    prior=inputs.load(W+"replay/result.json")
    replay=prior["analysis"]["permutations"]
    assert replay==dict(events=44,different=44,measured=0,action=0)
    x=inputs.load(W+"glyph-law/lessons/result.json")
    assert x["fit"]==inputs.pins[W+"glyph-law/shared/fit.json"]
    assert x["base"]==inputs.load(W+"glyph-law/shared/fit.json")["weights"]
    assert x["exact_replays"]==len(x["before"])==10
    assert x["options"]["horizon"]==1 and x["options"]["forecast"]==.5
    assert x["stops"]==["eos"]*9+["limit"]
    rows=[]
    worsened=[]
    for i,(a,b) in enumerate(zip(x["before"],x["after"],strict=True)):
        for key in ("locale","source","task","actions","directions","marks","intervals","origins"):
            assert a[key]==b[key]
        assert a["locale"]==("zh" if i<5 else "en") and a["task"]==["print","copy","draw","draw","intervention"][i%5]
        for obs in (a,b):
            assert obs["covered"] and obs["actions"]==obs["marks"]+obs["intervals"]+1
            assert abs(sum(obs[k+"_nats"] for k in ("verb","drawing","location"))-obs["nats"])<3e-5
        if a["nats"]<b["nats"]:
            worsened.append(i)
    assert worsened==[0,1,5]
    total={k:sum(a[k] for a in x["before"]) for k in ("actions","marks","intervals","directions")}
    assert tuple(total.values())==(115,99,6,105)
    assert all(r["actions"]==115 and r["forecast_sites"]==105 for r in x["steps"])
    for heading,start,stop in (("Passage",0,1),("Single picture",1,2),("Written answers",2,4),("After an edit",4,5)):
        cells=[]
        for offset in (0,5):
            sums=[sum(z["nats"] for z in x[k][start+offset:stop+offset]) for k in ("before","after")]
            cells.extend([sum(z["actions"] for z in x["before"][start+offset:stop+offset]),*("%.4f"%v for v in sums)])
        rows.append(textrow(heading,*cells))
    pooled=[sum(a["nats"] for a in x[k]) for k in ("before","after")]
    assert abs(pooled[0]-x["steps"][0]["nats"])<.0001 and [round(z,2) for z in pooled]==[539.91,162.11]
    return rows,dict(original_order=replay,events=total,losses=pooled,worsened=worsened,restarts=x["exact_replays"])


LAYOUTS=("opus_en","opus_zh","flores_en","flores_zh")


def _ink_translation(x,root,names,task="translations"):
    d=root+task+"/"
    record=x.load(d+"result.json")
    joint=x.load(d+"freeze.json")
    primary=task=="translations"
    n=512 if primary else 112
    assert x.pins[d+"freeze.json"]==record["source"]
    assert record["trials"]==10000 and record["seed"]==(8125902 if primary else 8126002)
    assert set(record["groups"])==set(LAYOUTS) and record["n"]==4*n
    if primary:
        old=x.load(L+"translations/result.json")
        assert x.pins[L+"translations/result.json"]==record.get("prior",record.get("reference"))
        assert joint["prior"]==old["source"]
        for key,block in old["estimates"].items():
            for arm,score in block["value"].items():
                assert abs(score-record["estimates"][key]["value"][arm])<1e-11
    else:
        assert record["reference"]==x.pins[root+"translations/freeze.json"]
    scores=record["estimates"]["macro"]
    out={}
    for arm in names:
        sections=[]
        for label in LAYOUTS:
            cell=record["groups"][label]
            grade=cell["arms"][arm]["scores"]
            assert cell["n"]==n and 0<=grade["ended"]<=n
            for kind,field in (("ended_chrf",arm),("ended_wrong",arm+"_mismatch")):
                assert 0<=grade[kind]<=1+1e-11
                assert abs(grade[kind]-record["estimates"][label]["value"][field])<1e-11
            sections.append(grade)
        macro=sum(g["ended_chrf"] for g in sections)/4
        assert abs(macro-scores["value"][arm])<1e-11
        out[arm]=dict(score=macro,groups=[g["ended_chrf"] for g in sections],
                        ended=[g["ended"]for g in sections],exact=sum(g["exact"]for g in sections),
                        minimum=min(g["ended"]for g in sections))
        if arm not in joint["arms"]:
            assert primary and arm in ("address","repeat","dense","shared","assistant")
            continue
        f=d+arm+".json"
        receipt=x.load(f)
        assert x.pins[f]==joint["arms"][arm] and receipt["arm"]==arm
        assert sum(v["n"] for v in receipt["outputs"].values())==4*n
        if arm in ("address","shared"):
            assert not primary
            prior=x.load(L+"translations/"+arm+".json")
            assert all(receipt[k]==prior[k] for k in ("model","release","parameters"))
        else:
            assert x.pins[root+arm+"/fit.json"]==receipt["release"]
            assert x.load(root+arm+"/fit.json")["weights"]==receipt["model"]
        out[arm]["seconds"]=sum(v["seconds"] for v in receipt["outputs"].values())
        assert out[arm]["seconds"]>0
    for name,band in record["estimates"].items():
        for pair,v in band["differences"].items():
            a,b=pair.split("_minus_")
            assert abs(v["mean"]-(band["value"][a]-band["value"][b]))<1e-11
            assert -1-1e-10<=v["lo"]<=v["hi"]<=1+1e-10
            assert v["wins"]+v["ties"]+v["losses"]==n*(2 if name=="macro" else 1)
    return record,out


def _ink_kept(x,root,arms):
    d=root+"retention/"
    r=x.load(d+"result.json")
    old=x.load(L+"retention/result.json")
    assert x.pins[d+"freeze.json"]==r["freeze"]
    assert x.pins[L+"retention/result.json"]==r["prior"] and x.load(d+"freeze.json")["prior"]==old["freeze"]
    tasks=list(old["decisions"]["shared"]["conditions"])
    assert len(tasks)==14
    checks={}
    for arm in arms:
        f=d+arm+"-reading.json"
        sheet=x.load(f)
        assert x.pins[f]==r["readbacks"][arm] and sheet["freeze"]==r["freeze"]
        assert sum(v["rows"] for v in sheet["events"].values())==15280
        for row in sheet["events"].values():
            assert row["generated"]+row["lifted"]==row["cells"]
        actual={}
        vector=[]
        for tag in tasks:
            cell=r["statistics"][tag]
            k,n=cell["criterion"],cell["n"]
            before=old["statistics"][tag]
            assert (before["criterion"],before["n"])==(k,n)
            item=cell["sums"][arm][k]
            assert int(item)==item and 0<=item<=n
            vector.append(int(item))
            for earlier in ("address","shared"):
                expected=before["sums"][earlier][k]
                assert expected==cell["sums"][earlier][k]
                actual[tag+"_vs_"+earlier]=50*(item-expected)>=-n
        assert r["decisions"][arm]==dict(conditions=actual,passed=all(actual.values()))
        checks[arm]=dict(hits=vector,passed=sum(actual.values()),missed=[k for k in actual if not actual[k]])
    return dict(tasks=tasks,arms=checks)


def _ink_line(label,b,extra=()):
    return textrow(label,*[f"{u:.3f}"for u in b["groups"]],f"{b['score']:.4f}",
                   f"{sum(b['ended']):,}",b["minimum"],*extra)


def _ink_band(row):
    return f"{row['mean']:+.4f}",f"[{row['lo']:+.4f}, {row['hi']:+.4f}]"


def future_answers(x):
    root=L+"future/"
    arms=("detached","displaced","ahead")
    larger=("address","shared","dense","assistant")
    r,v=_ink_translation(x,root,larger+arms)
    cost={}
    initial=set()
    for a in arms:
        doc=x.load(root+a+"/fit.json")
        assert doc["forecast"]==x.pins[root+"protocol.md"]
        assert doc["arm"]==a and doc["trial"]==x.pins[root+"trial.json"]
        assert doc["parent"]==x.pins[L+"shared/fit.json"] and doc["initial"]==x.load(L+"shared/fit.json")["weights"]
        assert (doc["updates"],doc["active"],doc["draws"],doc["eligible"])==(45147,634132504,564935430,577204136)
        assert doc["moved"]==(576098322 if a=="displaced" else 0)
        assert doc["horizon"]==8 and doc["predictor"]["parameters"]==296064
        assert not doc["predictor"]["retained_for_inference"] and doc["coefficient"]==.5
        initial.add((doc["initial_predictor"],doc["order"]))
        train=doc["sessions"]
        assert all(t["cost"]["swap"]==0 for t in train)
        cost[a]=dict(wall=sum(t["cost"]["wall_seconds"] for t in train),peak=max(t["cost"]["allocated"] for t in train)/2**30,
                     mj=sum(t["board_joules"]for t in train)/1e6)
    assert len(initial)==1
    macro=r["estimates"]["macro"]["differences"]
    deltas={}
    for a in ("shared","detached","displaced","dense","assistant","address"):
        deltas[a]=macro["ahead_minus_"+a]
    required={"positive_vs_"+a:deltas[a]["lo"]>0 for a in ("shared","detached","displaced")}
    text={}
    for group,k in zip(LAYOUTS,v["ahead"]["ended"],strict=True):
        bands=r["estimates"][group]["differences"]
        required[group+"_stop"]=k*10>=512*9
        required[group+"_mismatch"]=bands["ahead_minus_ahead_mismatch"]["lo"]>0
        for a in ("shared","detached"):
            required[group+"_vs_"+a]=bands["ahead_minus_"+a]["mean"]>=-.02
        text[group]=bands["ahead_minus_assistant"]["lo"]>-.02
    assert r["decision"]==dict(conditions=required,passed=all(required.values()),parity=text,
                                text_parity=all(text.values()) and all(required.values()))
    rows=[_ink_line(a.title(),v[a])for a in ("shared",*arms,"dense","assistant")]
    return rows,dict(scores=v,decision=r["decision"],cost=cost,ahead_minus=deltas,
                   detached_minus_shared=macro["detached_minus_shared"])


def forecast_transfer(x):
    root=L+"future/"
    names=("detached","displaced","ahead")
    q=_ink_kept(x,root,names)
    r=x.load(root+"retention/result.json")
    counts=q["arms"]
    rows=[]
    for name in names:
        tr=x.load(root+"translations/"+name+".json")
        ret=x.load(root+"retention/"+name+".json")
        assert all(tr[k]==ret[k] for k in ("release","model","parameters"))
        assert x.pins[root+"retention/"+name+".json"]==x.load(root+"retention/freeze.json")["arms"][name]
        values=counts[name]["hits"]
        assert r["decisions"][name]["passed"]==(counts[name]["passed"]==28)
        rows.append(textrow(name.title(),*(f"{u:,}"for u in values[:2]+values[4:8]+values[8:9]+values[11:12]+values[12:]),counts[name]["passed"]))
    assert q["tasks"]==["numbers/en","numbers/zh","mgsm/en","mgsm/zh","xquad/en","xquad/zh","mlqa/en/intact","mlqa/zh/intact","books/all/intact","books/all/reverse","books/all/substitute","books/all/compact","transfer/all/en/intact/both","transfer/all/zh/intact/both"]
    return rows,q


def direction_check(x):
    f=L+"future/"
    d=f+"direction/"
    v=x.load(d+"result.json")
    check=x.load(d+"recount.json")
    assert v["protocol"]==x.pins[d+"protocol.md"]
    assert check["result"]==x.pins[d+"result.json"] and check["replay"]["max_abs"]<1e-12
    assert v["teacher"]==x.pins[L+"shared/fit.json"]
    assert v["forecast"]==x.pins[f+"translations/result.json"] and v["seal"]==x.pins[f+"translations/freeze.json"]
    assert v["original"]==x.pins[L+"translations/result.json"]
    table=v["macro"]
    labels=["ahead","detached","displaced","ahead-detached","ahead-displaced"]
    accepted=[]
    for group in LAYOUTS:
        events=v["groups"][group]["tally"]
        assert sum(events.values())==256
        accepted.append(events["ok"])
    assert min(accepted)>0 and sum(accepted)*2==v["requests"]==check["cases"]
    for name,global_ in table.items():
        avg=sum(v["groups"][g]["measures"][name]["value"] for g in LAYOUTS)/4
        assert abs(avg-global_["value"])<1e-11
    for other in ("detached","displaced"):
        assert abs(table["ahead-"+other]["value"]-table["ahead"]["value"]+table[other]["value"])<1e-11
    assert v["passed"]==(min(accepted)>=128 and all(table[k]["bounds"][0]>0 for k in ("ahead","ahead-detached","ahead-displaced")))
    out=[]
    for name,label in zip(labels,("Ahead","Detached","Displaced","Ahead minus Detached","Ahead minus Displaced"),strict=True):
        number=table[name]
        out.append(textrow(label,*[f"{v['groups'][g]['measures'][name]['value']:+.4f}" for g in LAYOUTS],f"{number['value']:+.4f}",
            f"[{number['bounds'][0]:+.4f}, {number['bounds'][1]:+.4f}]"))
    return out,dict(macro=table,support=accepted,passed=v["passed"],error=check["largest_cell_error"])






def atlas_handoff(x):
    p="ilm/model/atlas/"
    legend=x.load(p+"map.json")
    freeze=x.load(p+"freeze.json")
    rec=x.load(p+"result.json")
    assert legend["bindings"]["evidence/stream-v1/"+p+"protocol.md"]==x.pins[p+"protocol.md"]
    assert freeze["relation"]==x.pins[p+"map.json"] and rec["freeze"]==x.pins[p+"freeze.json"]
    assert rec["earlier"]==x.pins["ancient/chronicle/reader/parity.json"]
    native=x.load("ancient/chronicle/reader/parity.json")
    assert native["responses"]==rec["delivery"] and native["page"]==legend["bindings"]["docs/forms.html"]
    keys=legend["enumeration"]["stats"]
    assert keys["left"]==keys["leftKeys"]==28535 and keys["common"]==keys["resolved"]==keys["ceiling"]==28032
    assert keys["ambiguous"]==0 and legend["common"]["raw_matches"]==1
    assert freeze["examples"]==dict(unchanged=6882,converted=6882) and rec["seed"]==8126131 and rec["trials"]==10000
    assert all(d["cost"]["swap_bytes"]==0 for d in (rec,freeze))
    for key in ("n","pixels","decisions","full"):
        assert sum(v[key] for v in rec["groups"].values())==rec["overall"][key]
    for a in ("portable","unchanged","converted"):
        for k in ("position","heading","order","delivery","whole","stop","drawings"):
            assert sum(v[a][k] for v in rec["groups"].values())==rec["overall"][a][k]
    out=[]
    accepted=True
    for k,label in (("en","English"),("zh","Chinese"),("bare","Heading only")):
        v=rec["groups"]["page/"+k]
        assert v["n"]==(256 if k=="bare" else 1280) and v["subjects"]==256
        fields=[v[a]["whole"] for a in ("portable","unchanged","converted")]
        assert v["against_raw"]["gained"]-v["against_raw"]["lost"]==fields[2]-fields[1]
        if k!="bare":
            assert fields[0]==(1241 if k=="en" else 1170)
            d=rec["delta"][k]
            for j,k2 in enumerate(("portable","unchanged")):
                assert abs(d[k2]["delta"]-(fields[2]-fields[j])/v["n"])<1e-12
            lo,hi=d["unchanged"]["interval"]
            accepted=accepted and lo>0 and d["portable"]["delta"]>=-.02
            interval=f"[{lo*100:+.1f}, {hi*100:+.1f}]"
        else:interval="---"
        out.append(textrow(label,str(v["n"]),*map(str,fields),interval))
    assert accepted==rec["passed"] and rec["overall"]["n"]==6882
    return out,dict(keys=keys,coverage=freeze["letters"],decision=accepted,overall=rec["overall"],delta=rec["delta"])





def writing_schedule(x):
    before=x.load(L+"account/base.json")
    after=x.load(L+"account/future.json")
    assert x.pins[L+"account/base.json"]==after["parent"]
    assert before["parent"] is None
    assert before["exposures"]==after["exposures"]
    assert before["protocol"]==after["protocol"]==x.pins[L+"account/protocol.md"]
    assert before["order"]!=after["order"] and before["counts"]==after["counts"]
    e=after["exposures"]
    assert sum(e[k]for k in ("draw","return","halt","lookup","field"))==634132504
    assert [e[k]for k in ("requests","draw","eligible","rotatable")]==[8396580,564935430,577204136,576098322]
    data={}
    rows=[]
    for folder,report in (("",before),("future/",after)):
        assert len(report["results"])==3
        for arm,u in report["results"].items():
            p=L+folder+arm+"/fit.json"
            actual=x.load(p)
            assert u["fit"]==x.pins[p] and u["weights"]==actual["weights"] and report["order"]==actual["order"]
            assert sum(t["updates"]for t in u["sessions"])==actual["updates"]==45147
            assert abs(u["seconds"]-sum(s["cost"]["wall_seconds"]for s in actual["sessions"]))<1e-9
            assert abs(u["joules"]-sum(s["board_joules"]for s in actual["sessions"]))<1e-6
            assert abs(u["rate"]*u["seconds"]-634132504)<1e-5
            peak=max(s["allocated"]for s in u["sessions"])/2**30
            data[arm]=[u["seconds"],u["joules"],peak,u["rate"]]
    for a in ("repeat","dense","shared","detached","displaced","ahead"):
        t,energy,gib,per=data[a]
        rows.append(textrow(a.title(),f"{t:,.1f}",f"{energy/1e6:.3f}",f"{gib:.2f}",f"{per:,.0f}"))
    return rows,dict(counts=e,performance=data)



def complete_handoff(x):
    p="ilm/model/atlas/"
    q=p+"complete/"
    m=x.load(q+"inventory.json")
    f=x.load(q+"freeze.json")
    r=x.load(q+"result.json")
    assert m["first"]==x.pins[p+"map.json"]
    assert m["bindings"]["evidence/stream-v1/"+q+"protocol.md"]==x.pins[q+"protocol.md"]
    assert f["inventory"]==r["inventory"]==x.pins[q+"inventory.json"]
    assert r["freeze"]==x.pins[q+"freeze.json"] and r["primary"]==x.pins[p+"result.json"]
    assert m["audit"]["common"]==28032 and m["audit"]["extra"]==567 and m["audit"]["flips"]==29102
    assert m["stats"]["sourceKeys"]==29102 and m["stats"]["ambiguous"]==0
    assert r["marks"]["previous_mismatch"]==r["marks"]["previous_mismatch_fallback"]==175
    assert sum(r["letters"].values())==r["marks"]["total"]==264852
    assert all(a["cost"]["swap_bytes"]==0 for a in (r,m,f))
    assert m["full_median_ms"]==median(m["fullTimes"])
    table=[]
    for k,desc in (("compileMs","Construct"),("ms","Read common marks")):
        a,b=(median(row[k] for trial in m["visits"] for row in trial if row["type"]==v) for v in ("initial","indexed"))
        assert len(m["visits"])==5 and m["median"]["initial"][k]==a and m["median"]["indexed"][k]==b<=a
        table.append(textrow(desc,f"{a:.1f}",f"{b:.1f}",f"{a/b:.2f}"))
    for key,value in r["cases"].items():
        assert sum(a[key] for a in r["groups"].values())==value
    for key,v in r["groups"].items():
        prev=x.load(p+"result.json")["groups"][key]
        assert v["exact"]==prev["portable"]["whole"] and v["primary_exact"]==prev["converted"]["whole"]
        assert v["identical"]==v["same_delivery"]==v["same_scores"]==v["n"]
    assert r["cases"]["n"]==6882 and r["cases"]["recovered"]==169 and r["cases"]["lost"]==0
    assert r["panel"]["previous_page_changed"]==0 and r["panel"]["n"]==32 and r["passed"]
    return table,dict(totals=r["cases"],marks=r["marks"],coverage=m["stats"],clock=m["median"],panel=r["panel"])


def portable_pens(x):
    p="ilm/distribution/readers/documents/alphabet/relations/desk/pipeline/checkpoint/"
    root="page-encoder/writing/"
    law=root+"glyph-law/"
    base=x.load(p+"base.json")
    future=x.load(p+"future.json")
    assert base["inventory"]==future["inventory"] and base["cases"]==future["cases"]
    assert base["protocol"]==future["protocol"]==x.pins[p+"validation.md"]
    z=base["inventory"]
    assert z["builds"]==[z["digest"]]*2 and z["archive"]==28421235
    table=[]
    tests=0
    for r,names in [(base,["address","repeat","dense","shared"]),(future,["detached","displaced","ahead"])]:
        assert r["swap_peak"]==0 and r["projection_bytes"]==10899540
        parent=law+("future/" if r is future else "")
        assert r["seal"]==x.pins[parent+"translations/freeze.json"] and set(r["checks"])==set(names)
        for k in names:
            record=r["checks"][k]
            fit=(root if k=="address" else parent+k+"/")+"fit.json"
            assert record["release"]==x.pins[fit]
            assert record["checkpoint"] in json.dumps(x.load(fit),sort_keys=True)
            assert (record["unassisted"] is None)==(k in {"address","repeat"})
            m=record["matched"]
            replies=m["replies"]
            assert replies["ink"]==replies["tokens"]
            for field in ("visual","operation","source","stop"):assert replies["typed"][field]==replies["ink"][field]
            assert replies["typed"]["visual"]["decisions"]==64 and "illustrated" in replies
            assert ("edited" in replies)==(k=="shared")
            tests+=len(replies)
            fresh=record["fresh"]
            assert (fresh is not None)==(k in {"address","shared","dense"})
            if fresh:assert len(fresh["browser"]["report"])==64
            table.append(textrow(k.capitalize(),f'{record["entry"]["writer"]/1e6:.2f}',f'{record["bytes"]/1e6:.2f}',f'{record["installed_load"]:.3f}',f'{m["installed"]["typed"]:.3f}',f'{fresh["wall"]:.2f}' if fresh else "---"))
    assert tests==29
    return table,dict(comparisons=tests,wheel=z,seconds=[base["seconds"],future["seconds"]])


def answer_directions(x):
    p="answer-prediction/"
    r=x.load(p+"result.json")
    a=x.load(p+"freeze.json")
    proof=x.load(p+"verified.json")
    assert r["proof"]==x.pins[p+"verified.json"] and x.pins[p+"freeze.json"]==r["answers"]==proof["responses"]
    assert all(proof["totals"][k]==v for k,v in a["counts"].items())
    ledger=x.verify(p+"grades.jsonl.gz",r["ledger"])
    assert a["counts"]["returns"]==6*len(ledger)==40512
    order=("pages","more","direct","displaced","predict")
    panels=("extra/same/en","extra/same/zh","development/original/zh")
    panel={g:[z for z in ledger if g=="/".join([z[k] for k in ("section","view","language")])] for g in panels}
    assert [len(rows) for rows in panel.values()]==[498,705,606]
    history=None
    for m in order[2:]:
        fit=x.load(p+m+".json")
        assert a["bindings"]["terminals"][m]==x.pins[p+m+".json"]
        assert x.pins[p+"curves/"+m+".json"]==fit["history"]
        assert fit["job"]["trial"]==x.pins[p+"trial.json"]
        curve=x.load(p+"curves/"+m+".json")
        assert fit["step"]==curve[-1]["last"]==29660 and fit["parameters"]==386084
        assert sum(t["examples"] for t in curve)==944896
        signed=[(k["first"],k["last"],k["pairs"],k["covered"],k["sites"]) for k in curve]
        if history is not None:assert history==signed
        history=signed
    speed={}
    for mode in ("cpu","cuda"):
        record=x.load(p+"time/"+mode+".json")
        assert record["scores"]==x.pins[p+"result.json"]
        measured=x.verify(p+"time/"+mode+".jsonl.gz",record["ledger"])
        speed[mode]=t={}
        for m in order:
            z=[v for v in measured if v["model"]==m]
            v=record["times"][m]
            assert len(z)==144 and v["same"]==sum(k["parity"] for k in z)
            assert isclose(v["median_ms"],median(k["ns"] for k in z)/1e6)
            assert isclose(v["total"],sum(k["ns"] for k in z)/1e9)
            t[m]=v
    rows=[]
    for m in order:
        raw=[sum(z["arms"][m]["exact"] for z in panel[g]) for g in panels]
        assert raw==[r["panels"][g]["scores"][m]["correct"] for g in panels]
        macro=sum(k/n for k,n in zip(raw,(498,705,606),strict=True))/3
        assert isclose(macro,r["macro"][m])
        rows.append(textrow(m.title(),*raw,f"{100*macro:.2f}",*(f"{speed[d][m]['median_ms']:.2f}" for d in ("cpu","cuda"))))
    return rows,dict(decision=r["decision"],timing=speed,effects=r["contrasts"],contribution=proof["contribution"])



def limits(x):
    f=x.load("answer-prediction/capacity/result.json")
    assert f["grades"]==x.pins["answer-prediction/result.json"]
    assert f["legal_intervals"]==56584064
    a=f["panels"]
    fields=["correct","ideal_recovers","numerical_solution","excluded","unresolved"]
    from collections import Counter
    total=Counter()
    for v in a.values():
        assert sum(v[n] for n in fields)==v["cases"]
        assert v["single"]+v["mixture_only"]==v["excluded"]
        assert v["correct"]-v["correct_without_ideal"]+v["ideal_recovers"]==v["ideal"]
        total.update(v)
    assert [total[k] for k in fields]==[583,253,469,500,4]
    assert total["mixture_only"]==87 and a["extra/same/zh"]["excluded"]==316
    return [], dict(total)


def printed_transfer(x):
    f="answer-prediction/transfer/"
    p="answer-prediction/anchors/"
    r=x.load(f+"result.json")
    a=x.load(p+"result.json")
    t=x.load(p+"cost.json")
    proof=x.load(f+"coordinates.json")
    assert proof["tested"]==10240 and proof["answers"]==r["answers"]==x.pins[f+"freeze.json"]
    assert r["geometry"]==x.pins[f+"coordinates.json"]
    assert x.pins[p+"result.json"]==t["quality"] and a["previous"]==x.pins[f+"result.json"]
    stamp=x.load(p+"freeze.json")
    assert a["answers"]==x.pins[p+"freeze.json"] and stamp["returns"]==2048
    assert stamp["bindings"]["fit"]==x.pins[p+"fit.json"]
    assert x.pins[p+"camera.safetensors"]==x.load(p+"fit.json")["weights"]
    assert x.load(p+"fit.json")["steps"]==11550
    out=[]
    for k in ("pages","more","direct","displaced","predict"):
        tabs={v:[s["arms"][k] for s in r["views"][v]["groups"].values()] for v in ("glyph","image")}
        assert all(sum(z["n"] for z in tab)==512 for tab in tabs.values())
        out.append(textrow(k.title(),sum(g["exact"] for g in tabs["glyph"]),*[sum(g[field] for g in tabs["image"]) for field in ("exact","all_positions","both","erased")]))
    for k,full in (("linked",29),("swapped",18),("raw",2),("erased",3),("pages",140),("predict",88)):
        stats=[row["arms"][k] for row in a["collections"].values()]
        assert sum(row["exact"] for row in stats)==full
        if k=="linked":
            assert sum(row["reachable"] for row in stats)==475
    sample=t["seconds_and_latency"]
    assert sum(v["common_returns"] for v in sample.values())==576
    assert isclose(sample["pages"]["total_seconds"]/sample["linked"]["total_seconds"],t["speed_ratio"])
    assert not t["speed_100x"] and not a["comparable"] and a["useful_links"]
    return out,dict(links=a["macro_contrasts"],time=t["speed_ratio"],transfer=r["views"]["image"]["contrasts"])



def compact_answers(x):
    base=L+"student/"
    names=("solo","guided")
    panels=[]
    rows=[]
    for task,count,arms in [("translations",512,("address","shared","solo","guided","assistant")),
                            ("additional",112,("address","shared","solo","guided"))]:
        r,v=_ink_translation(x,base,arms,task)
        main=task=="translations"
        verdict=r["decision"]
        other=r["estimates"]
        help_=[other["macro"]["differences"]["guided_minus_solo"]["lo"]>0]
        for arm in names:
            limits=[]
            parity=[]
            for group,stopped in zip(LAYOUTS,v[arm]["ended"],strict=True):
                delta=other[group]["differences"]
                enough=10*stopped>=9*count
                if arm=="guided":
                    help_.extend((enough,delta["guided_minus_solo"]["mean"]>=-.02))
                limits.extend((enough,delta[arm+"_minus_"+arm+"_mismatch"]["lo"]>0))
                for comp in ("address","shared"):
                    limits.append(delta[arm+"_minus_"+comp]["lo"]>-.02)
                if main:
                    parity.append(delta[arm+"_minus_assistant"]["lo"]>-.02)
            assert len(limits)==16 and verdict["preservation"][arm]["passed"]==all(limits)
            if main:
                assert len(parity)==4 and verdict["text"][arm]["passed"]==all(parity)
        assert len(help_)==9 and verdict["transfer"]["passed"]==all(help_)
        for a in arms:
            rows.append(_ink_line(a.title(),v[a]))
        panels.append(dict(scores=v,outcomes=verdict,differences={key:val for key,val in other["macro"]["differences"].items()
            if key in ["guided_minus_solo","solo_minus_shared","guided_minus_shared","solo_minus_address","guided_minus_address","guided_minus_assistant"]}))
    return rows,panels


def compact_account(x):
    base=L+"student/"
    goal=x.load(base+"decision.json")
    trial=x.load(base+"trial.json")
    arms=("solo","guided")
    kept=_ink_kept(x,base,arms)
    assert trial["admitted"] and trial["reset"] and goal["protocol"]==trial["registered"]==x.pins[base+"protocol.md"]
    for task in ("translations","additional","retention"):
        assert goal[task]==x.pins[base+task+"/result.json"]
        n={"translations":2048,"additional":448,"retention":15280}[task]
        for name,m in goal["inference"][task].items():
            assert name in (*arms,"shared") and m["requests"]==n and m["weights"]==goal["training"][name]["source"]
            assert m["release"]==goal["training"][name]["sha256"]
    footprint=goal["footprint"]
    summaries=footprint["totals"]
    assert footprint["interpreter"]==460117
    assert sum(f["bytes"]for f in footprint["files"].values())==footprint["ink_bytes"]+footprint["additional_text_bytes"]
    times={}
    rows=[]
    for a in ("shared",*arms):
        f=(L if a=="shared" else base)+a+"/fit.json"
        fit=x.load(f)
        logged=goal["training"][a]
        totals=summaries[a]
        is_small=a in arms
        assert x.pins[f]==logged["sha256"] and fit["weights"]==logged["source"]==totals["weight"]["sha256"]
        assert totals["writer"]==(4107678 if is_small else 54683238)
        assert totals["learned_ink"]==totals["writer"]+908352 and totals["learned_with_spelling"]==totals["learned_ink"]+460117
        assert totals["visual_files"]==totals["weight"]["bytes"]+footprint["ink_bytes"]
        assert totals["with_text_files"]==totals["visual_files"]+footprint["additional_text_bytes"]
        assert fit["sessions"]==logged["sessions"]
        assert not logged["inference_teacher"] and logged["online_teacher"]==(a=="guided")
        runs=logged["sessions"]
        times[a]=dict(wall=sum(k["cost"]["wall_seconds"]for k in runs),
             peak=max(k["cost"]["allocated"]for k in runs)/2**30,mj=sum(k["board_joules"]for k in runs)/1e6)
        if is_small:
            assert fit["parent"]==x.pins[L+"shared/fit.json"] and fit["inherited"]==x.load(L+"shared/fit.json")["weights"]
            assert fit["updates"]==165707 and fit["schedule"]["requests"]==34164584 and fit["active"]==2004016578
            assert fit["checked_pixels"]==fit["draws"] and fit["order"]==trial["design"]["ordered"]
            assert fit["trial"]==x.pins[base+"trial.json"] and trial["initial"]["state"]==fit["initial"]
            assert not fit["deployment_teacher"] and fit["guided"]==logged["online_teacher"]
            for k,ratio in footprint["ratio"][a].items():
                assert abs(ratio-summaries["shared"][k]/totals[k])<1e-9
            q=goal["decision"]["arms"][a]
            outcomes=dict(tenfold=footprint["ratio"][a]["learned_with_spelling"]>=10,
                 original=x.load(base+"translations/result.json")["decision"]["preservation"][a]["passed"],
                 confirmation=x.load(base+"additional/result.json")["decision"]["preservation"][a]["passed"],
                 retention=kept["arms"][a]["passed"]==28)
            assert q["checks"]==outcomes and q["qualified"]==all(outcomes.values())
        rows.append(textrow(a.title(),f"{totals['learned_ink']:,}",f"{totals['learned_with_spelling']:,}",
                  f"{totals['visual_files']/1e6:.2f}",f"{totals['with_text_files']/1e6:.2f}",
                  f"{times[a]['wall']/3600:.2f}",f"{times[a]['peak']:.2f}",f"{times[a]['mj']:.2f}"))
    both=all(x.load(base+t+"/result.json")["decision"]["transfer"]["passed"]for t in ("translations","additional"))
    assert goal["decision"]["guidance_advantage"]==both and goal["decision"]["replacement_requires_visual_replay"]
    return rows,dict(retention=kept,fit=times,footprint=summaries,ratio=footprint["ratio"],decision=goal["decision"],timing=goal["inference"])


def larger_and_smaller(x):
    f=L+"future/"
    s=L+"student/"
    cases=("address","shared","detached","displaced","ahead","solo","guided")
    tags=[("numbers/en","Arithmetic, English"),("numbers/zh","Arithmetic, Chinese"),("mgsm/en","MGSM, English"),
          ("mgsm/zh","MGSM, Chinese"),("xquad/en","XQuAD, English"),("xquad/zh","XQuAD, Chinese"),
          ("mlqa/en/intact","MLQA, English"),("mlqa/zh/intact","MLQA, Chinese"),
          ("books/all/intact","Illustrated entry"),("books/all/reverse","Reversed order"),
          ("books/all/substitute","Substitution"),("books/all/compact","Autonomous lookup"),
          ("transfer/all/en/intact/both","Unlabelled, English"),("transfer/all/zh/intact/both","Unlabelled, Chinese")]
    folders=[L,L,f,f,f,s,s]
    table=[]
    details={}
    for tag,caption in tags:
        before=x.load(L+"retention/result.json")["statistics"][tag]
        n=before["n"]
        k=before["criterion"]
        assert tag in x.load(L+"retention/result.json")["decisions"]["shared"]["conditions"]
        counts=[]
        for arm,folder in zip(cases,folders,strict=True):
            field=x.load(folder+"retention/result.json")["statistics"][tag]
            assert k==field["criterion"] and n==field["n"]
            counts.append(field["sums"][arm][k])
        table.append(textrow(caption,f"{n:,}",*[f"{int(v):,}" for v in counts]))
        details[tag]=dict(n=n,criterion=k,counts=dict(zip(cases,counts,strict=True)))
    return table,details







def reading_at_two_scales(x,series,names,first):
    folder=series+"/"
    result=x.load(folder+"result.json")
    restored=x.load(folder+"drawing.json")
    primary=["extra/same/en","extra/same/zh","development/original/zh"]
    control=x.load(folder+"transfer/result.json")
    output=x.load(folder+"transfer/cost.json")
    exposure=x.verify(folder+"grades.jsonl.gz",result["ledger"])
    assert len(exposure)==6752
    assert x.pins[folder+"freeze.json"]==result["answers"]
    assert result["drawing"]==x.pins[folder+"drawing.json"]
    assert x.pins[folder+"transfer/freeze.json"]==control["answers"]
    assert output["quality"]==x.pins[folder+"transfer/result.json"]
    assert x.load(folder+"verified.json")["totals"]["returns"]==4*6752
    assert x.load(folder+"transfer/freeze.json")["calls"]=={"pooled-reader":12288,"glyph-context":10240}[series]
    for k,pin in restored["fits"].items():
        assert x.pins[folder+k+".json"]==pin
        fit=x.load(folder+k+".json")
        assert fit["step"]==fit["job"]["total"]
        if k!="pretrain":
            assert fit["job"]["parent"]==restored["fits"]["pretrain"]
    tables={}
    rows=[]
    for k,name in names:
        acc=[]
        for main,total in zip(primary,(498,705,606),strict=True):
            raw=[y["arms"][k]["exact"] for y in exposure if main=="/".join(y[j] for j in ("section","view","language"))]
            assert total==len(raw)
            assert sum(raw)==result["panels"][main]["scores"][k]["correct"]
            acc.append(sum(raw))
        mean=sum(h/n for h,n in zip(acc,(498,705,606),strict=True))/3
        assert isclose(mean,result["macro"][k])
        t=[]
        for track in ("glyph","image"):
            corpus=[g["arms"][k] for g in control[track]["collections"].values()]
            assert len(corpus)==4 and all(a["n"]==128 for a in corpus)
            t.append(sum(g["exact"] for g in corpus))
        assert control["image"]["macro"][k]==t[1]/512
        both=sum(g["both"] for g in corpus)
        rows.append(textrow(name,*acc,f"{mean*100:.2f}",*t,both))
        tables[k]=dict(correct=acc,mean=mean,other=t,both=both)
    timing={}
    for device in ("cpu","cuda"):
        receipt=x.load(folder+"time/"+device+".json")
        data=x.verify(folder+"time/"+device+".jsonl.gz",receipt["ledger"])
        for k,m in receipt["times"].items():
            calls=[o for o in data if o["model"]==k]
            assert len(calls)==144 and sum(o["parity"] for o in calls)==m["same"]
            assert isclose(m["total"],sum(o["ns"] for o in calls)/1e9)
        timing[device]=dict(ratio=receipt["times"][first]["speed_vs_pages"],calls=len(data),verified=receipt["all_outputs_verified"])
    details=dict(counts=tables,comparisons=result["contrasts"],timing=timing,reading=result["decision"],restored={
        k:v["scores"] for k,v in restored["methods"].items()},
        image_results=control["image"]["decision"] if series=="pooled-reader" else control["decision"],time=output["speed_ratio"])
    return rows,details


def shared_reading_weights(x):
    rows,detail=reading_at_two_scales(x,"pooled-reader",
        [("blocked","Blocked"),("aligned","Aligned"),("offset","Offset"),("fixed","Fixed"),
        ("predict","Predict"),("pages","Pages")],"aligned")
    diag={}
    for k in ("blocked","aligned","offset","fixed"):
        fit=x.load("pooled-reader/"+k+".json")
        v=fit["forecast"]
        assert fit["step"]==44490 and fit["cells"]==814449060 and v["masked"]==47051750
        assert isclose(v["geometry"]+v["excess"]+v["mean_cosine"],1,abs_tol=1e-5)
        diag[k]=v
    detail["predictor"]=diag
    return rows,detail




def comparative_reading_prices(x):
    s="printed-questions/"
    a=x.load(s+"result.json")
    b=x.load(s+"recount.json")
    c=x.load(s+"freeze.json")
    r=x.load("pooled-reader/transfer/cost.json")
    assert a["inputs"]==b["inputs"]==dict(generator=x.pins[s+"freeze.json"],
        pooled=x.pins["pooled-reader/transfer/result.json"],clock=x.pins["pooled-reader/transfer/cost.json"])
    assert b["result"]==x.pins[s+"result.json"] and not a["quality"]
    assert (b["generations"],b["physical"],b["paired_and_marginal_intervals"])==(1536,3584,94)
    assert a["comparator"] and not any(a["limits"].values())
    assert c["measures"]==a["price"]["latency"]["image"]
    rows=[]
    for k,name in [("aligned","Aligned"),("predict","Predict"),("pages","Pages"),
        ("image","Generator with image"),("unique","Single occurrence"),("text","Generator with text"),
        ("question","Question alone")]:
        scores=[a["collections"][key]["scores"][k] for key in ("en-news","en-reviews","zh-news","zh-reviews")]
        assert all(v["n"]==128 and 2*v["both"]+v["one"]==v["exact"] for v in scores)
        assert sum(v["exact"] for v in scores)==b["totals"][k]==512*a["average"][k]
        rows.append(textrow(name,*(v["exact"] for v in scores),b["totals"][k],sum(v["both"] for v in scores)))
    p=a["price"]
    for k,ref in (("image","image"),("aligned","linked"),("pages","pages")):
        t=b["clock"][k]
        clock=c["measures"] if k=="image" else r["seconds_and_latency"][ref]
        assert t["calls"]==clock["calls"]==192 and clock["total_seconds"]==t["seconds"]
        assert isclose(t["ms_per_correct"]*3*t["correct_in_64"],1000*t["seconds"])
    counts=Counter()
    for page in a["collections"].values():
        counts.update(page["scores"]["image"]["counts"])
    assert p["verified"] and not p["parameters_at_quality"] and not p["speed_at_quality"]
    return rows,dict(clock=b["clock"],image=counts,reader_parameters=r["load"],comparison=p,
                     paired=a["effects"],per_language=b["by_language"])



def glyph_agreement(x):
    path="glyph-context/"
    rows,details=reading_at_two_scales(x,"glyph-context",
        [("direct","Direct"),("shared","Shared"),("shifted","Shifted"),("text","Text"),
        ("predict","Predict"),("pages","Pages")],"shared")
    full=x.load(path+"trial.json")
    trace=x.load(path+"schedule-audit.json")
    pre=x.load(path+"pretrain.json")
    assert trace['bindings']['trial']==x.pins[path+"trial.json"]==pre['job']['trial']
    assert trace['bindings']['pretrain']==x.pins[path+"pretrain.json"]
    assert pre['history']==trace['bindings']['history'] and pre['step']==trace['updates']==32768
    assert trace['windows']==4194304 and trace['positions']==pre['visual_positions']==3221225472
    assert trace['order']==pre['job']['windows']['bytes_sha256']
    assert sum(trace["library_by_collection"].values())==trace['sources']['library']['records']==1029608
    assert trace['book_records']==19093 and len(trace['book_labels'])==9
    for name in ['library','early-books']:
        z=trace['sources'][name]
        assert z['chunks_present']==trace['chunks']==256 and z['available']==z['scheduled']
    for k in ['direct','shared','shifted','text']:
        r=x.load(path+k+'.json')
        assert r['step']==14830 and r['examples']==472448 and r['job']['initial_model']==pre['final']
    proj=x.load(path+"agreement.json")
    check=x.load(path+"same-page.json")
    eye=x.load(path+"vision.json")
    assert check["projection"]==full['bindings']['teacher']==x.pins[path+'agreement.json']
    assert eye['positions']==proj['positions']==53646087
    assert check["fixed"]["n"]==check["counts"]["fixed"]==29
    for name in ["excluded","control"]:
        v=proj[name]
        assert len(v["each"])==32 and isclose(sum(v["each"])/32,v["mean"])
    details.update(training=trace,projection=[proj[k]["mean"] for k in ("excluded","control")],fixed=check["fixed"])
    u=x.load(path+"transfer/cost.json")
    result=x.load(path+"transfer/result.json")
    assert u["load"]["learned"]==result["decision"]["reader"]==16_624_555
    external=x.load("printed-questions/result.json")
    assert u["generator"]==external["price"] and u["comparison"]==x.pins["printed-questions/result.json"]
    assert result["decision"]["reference"]==2_127_532_032
    assert isclose(u["speed_ratio"],u["generator"]["latency"]["image"]["total_seconds"]/u["seconds_and_latency"]["total_seconds"])
    assert sum(g["arms"]["shared"]["timed_correct"] for g in result["image"]["collections"].values())==u["seconds_and_latency"]["timed_correct"]
    return rows,details


def locating_marks(x):
    p="visual-features/"
    final=x.load(p+"result.json")
    release=x.load(p+"freeze.json")
    assert final["answers"]==x.pins[p+"freeze.json"]
    assert not any(final["decision"].values())
    groups=list(final["all"]["collections"].values())
    rows=[]
    ret={}
    for k,name in [("local","Original"),("joint","Joint"),("blocked","Blocked"),("rotated","Rotated")]:
        if k!="local":
            fit=x.load(p+k+".json")
            assert fit["weights"]==release["bindings"]["cameras"][k]
            assert fit["weights"]==final["models"][k]["inventory"]["camera_file"]
        key=k+"-clean"
        exact=[g["scores"][key]["hits"] for g in groups]
        eligible=sum(g["scores"][key]["reachable"] for g in groups)
        spelled=sum(g["scores"][key+"-joint-hit"]["hits"] for g in groups)
        marked=sum(g["camera"][key]["ink"] for g in groups)
        edits=sum(g["camera"][key]["visible_edits"] for g in groups)
        assert marked==88517 and sum(exact)<=eligible<=512
        assert sum(exact)/512==final["all"]["macro"][key]["rate"]
        rows.append([name,*exact,sum(exact),spelled,edits])
        ret[k]=dict(marks=marked,reachable=eligible,erased=sum(g["scores"][key+"-erased"]["hits"] for g in groups))
    assert ret["joint"]["reachable"]==511 and ret["blocked"]["reachable"]==512
    assert rows[1][-3:]==[135,134,201] and rows[2][-3:]==[142,141,184]
    return [textrow(*v) for v in rows],dict(per_camera=ret,paired=final["all"]["comparisons"])


def drawing_after_reading(x):
    p="drawing-again/"
    d=x.load(p+"result.json")
    earlier=x.load("glyph-context/drawing.json")
    assert d["bindings"]["draw"]==x.pins["glyph-context/drawing.json"]
    assert d["decision"]==dict(eligible=dict(canvas=False,recall=False),
                                improvement_over_canvas=True,preferred="pretrain")
    schedule=None
    parts=[]
    for k,label in [("pretrain","Pretraining"),("shared","Shared"),("canvas","Canvas"),("recall","Recall")]:
        if k in d["methods"]:
            v=d["methods"][k]
            doc=x.load(p+k+".json")
            if schedule is None:schedule=doc["curriculum"]
            assert schedule==doc["curriculum"] and schedule["positions"]==402653184
            assert d["fits"][k]==x.pins[p+k+".json"]
            assert doc["step"]==4096 and doc["parameters"]==16377335+(9472 if k=="recall" else 0)
            assert d["reading"]["answers"][k]==d["reading"]["with_probabilities"][k]==256
        else:v=earlier["methods"][k]
        row=[label]
        for group,stage in (("all","hidden"),("ideographs","hidden"),("all","visible")):
            record=v["scores" if group=="all" else "ideographs"][stage]
            result=d["comparisons"][group+"/"+stage]
            assert result["success"][k]==record["correct"] and result["n"]==record["n"]
            row.extend([record["correct"],record["nearest"]])
        parts.append(row)
    for panel in d["comparisons"].values():
        for choice,v in panel["paired"].items():
            a,b=choice.split("-")
            assert v["gains"]-v["losses"]==panel["success"][a]-panel["success"][b]
    return [textrow(*v) for v in parts],d["comparisons"]


def books_with_titles(x):
    data=[]
    for folder in ("asking-with-ink/","visual-subjects/"):
        fit,titles,boundary,visual,network,answer=[x.load(folder+s+".json") for s in ["fit","titles","intervals","illustrations","reading","result"]]
        assert answer["titles"]==x.pins[folder+"titles.json"]
        assert answer["reading"]==x.pins[folder+"reading.json"]
        assert answer["freeze"]==network["freeze"]==x.pins[folder+"illustrations.json"]
        assert visual["bindings"]["fit"]==boundary["fit"]==x.pins[folder+"fit.json"]
        assert titles["answers"]==x.pins[folder+"intervals.json"]
        assert visual["issued"]+visual["counts"]["absent"]==1024 and not visual["reused"]
        assert titles["exact"]["all"]["n"]==102634
        data.append((fit,titles,visual,answer))
    a,b=data
    assert a[0]["learned"]==128 and b[0]["learned"]==8688
    assert a[1]["source"]==b[1]["source"]
    assert a[1]["exact"]["all"]["query"]==b[1]["exact"]["all"]["prompt"]==38650
    assert b[1]["exact"]["all"]["subject"]==97933
    assert x.load("visual-subjects/verification.json")["pin"]==x.pins["visual-subjects/result.json"]
    for code in ("en","zh","all"):
        assert b[3]["results"][code]["outcomes"]["prompt"]==a[3]["results"][code]["outcomes"]["query"]
    rows=[]
    result=b[3]["results"]
    for k,label in [("guided","Guided alone"),("prompt","One query"),("query","Boundaries"),("given","Given page"),("pointer","Larger writer")]:
        overall=result["all"]["outcomes"][k]
        en,zh=[result[lang]["outcomes"][k] for lang in ("en","zh")]
        for f in ["main","entry"]:assert en[f]+zh[f]==overall[f]
        rows.append([label,en["entry"],zh["entry"],en["main"],zh["main"],overall["main"],overall["families_all"]])
    return [textrow(*v) for v in rows],dict(contrasts=result,decision=b[3]["decision"])



def page_comparison(x):
    p="visual-reading/"
    final=x.load(p+"result.json")
    errors=x.load(p+"errors.json")
    generator=x.load(p+"generator.json")
    release=x.load(p+"freeze.json")
    assert x.load(p+"spacing-release.json")["native"]==x.pins[p+"freeze.json"]==final["answers"]
    assert x.pins[p+"generator.json"]==final["control"]
    assert x.pins[p+"result.json"]==errors["assessment"] and final["ledger"]==errors["grades"]
    assert generator["parameters"]["learned"]==2127532032
    groups=final["all"]["collections"]
    assert final["counts"]==512 and len(groups)==4 and all(z["n"]==128 for z in groups.values())
    res={}
    rows=[]
    for view,medium in [("clean","PNG"),("jpeg","JPEG")]:
        for k,model in [("local","Local"),("joint","Joint"),("qwen","Qwen")]:
            tag=k+"-"+view
            clock=final["timing"][tag]
            scores=[d["scores"][tag] for d in groups.values()]
            hits=[t["hits"] for t in scores]
            both=sum(t["both"] for t in scores)
            assert sum(hits)==1024*final["all"]["macro"][tag]["rate"]
            assert both==512*final["all"]["macro"][tag]["both"]
            assert len(clock["full"]["seconds"])==3 and clock["questions"]==128 and clock["calls"]==384
            seconds=sorted(clock["full"]["seconds"])[1]
            assert seconds==clock["full"]["median_seconds"]
            extra={}
            if k!="qwen":
                tests=errors["views"][tag]["pooled"]
                assert tests["hit"]["questions"]==sum(hits)
                assert sum(d["questions"] for d in tests.values())==1024
                assert 1024-sum(t["reachable"] for t in scores)==tests["no_interval"]["questions"]
                extra["questions"]=tests
                extra["learned"]=release["models"][k]["inventory"]["total"]
                extra["edits"]=sum(g["camera"][tag]["visible_edits"] for g in groups.values())
            prev=final["timing"]["qwen-"+view]["full"]["median_seconds"]/seconds
            rows.append([medium,model,*hits,sum(hits),both,f"{seconds:.3f}",f"{prev:.2f}"])
            res[tag]=dict(**extra, unchanged=clock["unchanged"],correct=clock["original"])
    return [textrow(*v) for v in rows],dict(conditions=res,decision=final["decision"],paired=final["all"]["comparisons"])


def repeat_pictures(x):
    p="visual-language/"
    reference=x.load("visual-reading/result.json")
    original=x.load(p+"optical.json")
    study=x.load(p+"reuse.json")
    native=x.load(p+"freeze.json")
    assert study["baseline"]==x.pins["visual-reading/result.json"]
    assert study["freeze"]==x.pins[p+"freeze.json"]
    assert study["all"]==reference["all"] and study["same_hardware"]
    assert original["bytes"]==32+512*original["glyphs"]==14609440
    assert original["glyphs"]==original["unique_bitmaps"]==28534
    assert native["calls"]==10240 and native["timed"]==1536
    rows=[]
    for camera in ("local","joint"):
        d=study["compared"][camera]
        assert d["n"]==native["models"][camera]["calls"]
        assert d["changed"]==d["unmatched_timed"]==0
        assert study["delivery"]["reuse"][camera] and study["speed"][camera]["accepted"]
        assert native["models"][camera]["inventory"]["optical_table"]==original["table"]
        for view in ("clean","jpeg"):
            key=camera+"-"+view
            v=study["timing"][key]
            assert v["calls"]==v["unchanged"]==384
            uncached=reference["timing"][key]["full"]["median_seconds"]
            other=reference["timing"]["qwen-"+view]["full"]["median_seconds"]
            med=sorted(v["full"]["seconds"])[1]
            assert uncached/med==study["speed"][camera]["measured"][view]["full"]
            rows.append(textrow(camera.title(),"PNG" if view=="clean" else "JPEG",f"{uncached:.3f}",f"{med:.3f}",f"{v['full']['median_ms']:.2f}",f"{v['full']['p95_ms']:.2f}",f"{uncached/med:.2f}",f"{other/med:.2f}"))
    assert sum(d["score_change"] for d in study["compared"].values())==9437
    return rows,dict(comparison=study["compared"],deployment=study["delivery"])


def reading_uncertainty(x):
    s="visual-uncertainty/"
    out=x.load(s+"result.json")
    release=x.load(s+"freeze.json")
    assert out["history"]==x.pins["visual-reading/result.json"]
    assert out["answers"]==x.pins[s+"freeze.json"]
    assert release["practice"]["equal"]==release["practice"]["tested"]==32
    assert release["calls"]==12288 and out["counts"]==512
    assert not out["decision"]["primary"] and not out["decision"]["deploy"]
    parts=out["all"]["collections"]
    assert sum(q["n"] for q in out["without_pretraining_matches"]["collections"].values())==508
    checks={}
    rows=[]
    seen=0
    for tag,view in [("clean","PNG"),("jpeg","JPEG")]:
        for name in ("point","mean","runs"):
            condition=name+"-"+tag
            clock=out["timing"][condition]
            assert clock["questions"]==128 and len(clock["full"]["seconds"])==3
            assert clock["calls"]==clock["unchanged"]==384
            seen+=clock["unchanged"]
            med=sorted(clock["full"]["seconds"])[1]
            ratio=out["timing"]["qwen-"+tag]["full"]["median_seconds"]/med
            gate=out["decision"]["comparisons"][name]
            assert med==clock["full"]["median_seconds"] and ratio==gate["views"][tag]["full_ratio"]
            assert gate["total"]==release["models"][name]["inventory"]["total"]==21156826
            exact,both,spelled,blank=(sum(c["scores"][condition+post][kind] for c in parts.values())
                for post,kind in (("","hits"),("","both"),("-spelling","hits"),("-erased","hits")))
            assert exact==out["all"]["macro"][condition]["rate"]*1024
            assert both==out["all"]["macro"][condition]["both"]*512
            rows.append(textrow(view,name.title(),exact,both,spelled,blank,f"{med:.3f}",
                f"{clock['full']['median_ms']:.2f}",f"{ratio:.2f}"))
            checks[condition]=dict(eligibility=gate["views"][tag], measured=clock["full"])
    assert seen==release["timed"]==2304
    return rows,dict(timings=checks,paired=out["all"]["comparisons"],decision=out["decision"])


def continuation_questions(x):
    prefix="reading-transfer/"
    bank=x.load(prefix+"population.json")["cohort"]
    trial=x.load(prefix+"trial.json")
    freeze=x.load(prefix+"freeze.json")
    r=x.load(prefix+"result.json")
    assert r["answers"]==x.pins[prefix+"freeze.json"] and trial["reset"]
    assert trial["measure"]["active"]==1596130 and trial["traversals"]==2
    assert bank["rows"]==335002 and bank["pairs"]==45842
    fits={}
    for tag in ("ordinary","interaction"):
        v=x.load(prefix+tag+".json")
        assert v["job"]["trial"]==x.pins[prefix+"trial.json"]
        assert len(v["runs"])==1 and v["step"]==trial["total"]==20954
        assert v["queries"]==2*bank["rows"] and v["pairs"]==2*bank["pairs"]
        assert freeze["models"][tag]["inventory"]["reader_weights"]==v["weights"]
        s=v["runs"][0]
        fits[tag]={"seconds":s["cost"]["wall_seconds"],"kJ":(s["after"]["boards"][0]["millijoules"]-s["before"]["boards"][0]["millijoules"])/1e6}
    primary=r["primary"]
    assert r["decision"]["preferred"]=="original"
    assert all(not c["paired"] for c in r["decision"]["comparisons"].values())
    rows=[]
    for v,name in (("clean","PNG"),("jpeg","JPEG")):
        for key in ("original","ordinary","interaction"):
            g=primary["macro"]["rates"][key]
            out=[]
            for metric in (v,v+"-both",v+"-spelling",v+"-erased"):
                scale=512 if metric==v+"-both" else 1024
                exact=round(scale*g[metric]["value"])
                assert exact==scale*g[metric]["value"]
                assert exact==sum(round((scale//4)*p["rates"][key][metric]["value"]) for p in primary["collections"].values())
                out.append(exact)
            chinese=[round(256*primary["collections"]["zh-"+t]["rates"][key][v]["value"]) for t in ("news","reviews")]
            rows.append(textrow(name,key.title(),*out,*chinese))
    return rows,dict(fits=fits,primary=primary["macro"]["continuations"],decision=r["decision"],temper=r["efficiency"])


def open_alphabet(x):
    s="alphabet-attention/"
    r=x.load(s+"result.json")
    shots=x.load(s+"freeze.json")
    p=x.load("open-page/result.json")
    assert p["bindings"]["single"]==x.pins[s+"freeze.json"]==r["answers"]
    assert p["rank"]["rank_at_least"]==p["rank"]["rank_at_most"]==256
    assert shots["calls"]==8192 and shots["timed"]==1536
    assert shots["practice"]["checks"]["winners"]==shots["practice"]["total_centers"]==40374
    assert shots["practice"]["classes"]==28534
    assert r["agreement"]["same_reply"]==4041 and r["agreement"]["calls"]==4096
    decision=r["decision"]
    assert decision["deploy"] and decision["total"]==21156826 and not decision["matched_100x_with_spelling"]
    assert decision["weight_ratio"]==2127532032/decision["total"]
    open_state=p["result"]
    assert open_state["opened"]==open_state["retained_states"]==1024 and open_state["qualified"]
    a=open_state["stored"]
    assert a["features"]["sum"]==1045*a["positions"]["sum"]
    assert a["alignment"]["sum"]==24*a["positions"]["sum"]
    for name,n in (("retained",4864),("separate",768)):
        z=open_state["tasks"][name]
        assert z["identical"]==z["checks"]==z["score_equal"]==n
    rows=[]
    for view,label in (("clean","PNG"),("jpeg","JPEG")):
        ref=r["timing"]["qwen-"+view]["full"]
        for arm in ("dense","streamed","qwen"):
            key=arm+"-"+view
            metric=key if arm=="qwen" else key+"-spelling"
            clock=r["timing"][key]
            if arm!="qwen":
                assert clock["calls"]==clock["unchanged"]==384
            full=clock["full"]
            assert sorted(full["seconds"])[1]==full["median_seconds"]
            score=r["primary"]["macro"]
            loc="--" if arm=="qwen" else int(1024*score[key]["rate"])
            spelling=int(1024*score[metric]["rate"])
            assert spelling==sum(d["scores"][metric]["hits"] for d in r["primary"]["collections"].values())
            both=int(512*score[key]["both"])
            rows.append(textrow(label,arm.title() if arm!="qwen" else "Qwen",loc,both,spelling,
                f"{full['median_seconds']:.3f}",f"{full['median_ms']:.2f}",f"{ref['median_seconds']/full['median_seconds']:.2f}"))
    return rows,dict(control=r["agreement"],cost=r["decision"],profile=open_state,rank=p["rank"]["rank_at_least"])


def concealed_questions(x):
    root="missing-evidence/"
    r=x.load(root+"result.json")
    trial=x.load(root+"trial.json")
    freeze=x.load(root+"freeze.json")
    assert r["answers"]==x.pins[root+"freeze.json"]
    assert r["previous"]==x.pins["reading-transfer/result.json"]
    assert trial["reset"] and trial["admitted"]
    assert trial["total"]==20954 and trial["traversals"]==2
    assert r["seed"]==413099 and r["draws"]==10000
    assert not r["decision"]["latent"] and not r["decision"]["improves"]
    fits={}
    rows=[]
    for tag in ("early","missing"):
        f=x.load(root+tag+".json")
        assert f['queries']==670004 and f['pairs']==91684
        assert f['job']['active']==1598434 and f['job']['learning']==1598434+256**2
        assert f['job']['trial']==x.pins[root+"trial.json"]
        arm=freeze["models"][tag]
        assert f['step']==20954 and f["weights"]==arm["inventory"]["reader_weights"]
        assert arm["calls"]==6144 and arm["timed"]==768
        fits[tag]=dict(seconds=sum(t["cost"]["wall_seconds"] for t in f["runs"]),
             kJ=sum(t["after"]["boards"][0]["millijoules"]-t["before"]["boards"][0]["millijoules"] for t in f["runs"])/1e6)
    for v,label in (("clean","PNG"),("jpeg","JPEG")):
        for tag in ("early","missing"):
            def count(metric):
                den=512 if metric.endswith("-both") else 1024
                u=r["primary"]["macro"]["rates"][tag][metric]["value"]*den
                assert u==sum(round(c["rates"][tag][metric]["value"]*den/4) for c in r["primary"]["collections"].values())
                return int(u)
            outs=[count(v+suffix) for suffix in ("","-both","-erased","-spelling")]
            rows.append(textrow(label,tag.title(),*outs))
    c=r["primary"]["macro"]["continuations"]
    early=c["early/original"]
    extra=c["missing/early"]
    assert extra["print-both"]["value"]==-1/1024
    assert extra["print"]["value"]==1/1024
    assert early["print"]["interval"][0]>0 and early["print-both"]["interval"][0]<0
    return rows,dict(fits=fits,early=early,extra=extra,decision=r["decision"])


def working_in_groups(x):
    s="grouped-reading/"
    r=x.load(s+"result.json")
    archived=x.load(s+"freeze.json")
    reference=x.load("missing-evidence/result.json")
    assert r["answers"]==x.pins[s+"freeze.json"] and r["previous"]==x.pins["missing-evidence/result.json"]
    assert r["decision"]["matched"]=="early" and not r["decision"]["eligible"]
    rows=[]
    costs={}
    for key,size in (("deletion",819682),("grouped",1339874)):
        fit=x.load(s+key+".json")
        y=archived["models"][key]
        assert fit["weights"]==y["inventory"]["reader_weights"] and fit["job"]["trial"]==x.pins[s+"trial.json"]
        assert fit["pairs"]==91684 and fit["queries"]==670004 and fit["step"]==20954
        assert fit["job"]["active"]==fit["job"]["learning"]==size
        assert y["calls"]==6144 and y["timed"]==768 and y["inventory"]["total"]==19558392+size
        costs[key]=dict(seconds=sum(t["cost"]["wall_seconds"] for t in fit["runs"]),
             kJ=sum(t["after"]["boards"][0]["millijoules"]-t["before"]["boards"][0]["millijoules"] for t in fit["runs"])/1e6,
             inventory=y["inventory"])
    for v,label in (("clean","PNG"),("jpeg","JPEG")):
        for key in ("early","deletion","grouped"):
            stored=reference if key=="early" else r
            def count(suffix):
                u=v+suffix
                den=512 if suffix=="-both" else 1024
                k=stored["primary"]["macro"]["rates"][key][u]["value"]*den
                assert k==sum(y["rates"][key][u]["value"]*den/4 for y in r["primary"]["collections"].values())
                return int(k)
            clock=stored["timing"][key]["joint-"+v]["full"]
            rows.append(textrow(label,key.title(),*(count(u) for u in ("","-both","-erased","-spelling")),
                f"{clock['median_seconds']:.3f}"))
    tests=r["primary"]["macro"]["continuations"]
    assert tests["grouped/original"]["print"]["interval"][0]>0
    assert tests["grouped/original"]["print-both"]["interval"][0]<0
    assert tests["grouped/early"]["print-both"]["interval"][0]<0
    return rows,dict(fits=costs,tests=tests,decision=r["decision"])



def first_answers(x):
    r=x.load("page-flow/result.json")
    t=x.load("page-flow/training.json")
    a=x.load("alphabet-attention/result.json")
    assert r["bindings"]["training"]==x.pins["page-flow/training.json"] and t["admitted"]
    assert r["bindings"]["prior"]==x.pins["alphabet-attention/result.json"]
    assert r["result"]["identical"]==r["result"]["score_equal"]==r["result"]["calls"]==4096
    assert r["result"]["scans"]==1024 and r["decision"]["deploy"] and not r["decision"]["matched_100x"]
    assert r["decision"]["parameters"]==a["decision"]["total"]
    rows=[]
    for v,name in (("clean","PNG"),("jpeg","JPEG")):
        ref=a["timing"]["qwen-"+v]["full"]
        z=r["comparison"][v]
        assert t["result"][v]["max_error"]<2**-26
        for reader,label in (("streamed","Streamed"),("flow","Plane")):
            p=z[reader]
            assert p["score_equal"]==p["identical"]==384
            assert sorted(p["seconds"])[1]==p["pass_median"]
            energy=[(b["board"][1]["boards"][0]["millijoules"]-b["board"][0]["boards"][0]["millijoules"])/1000
                    for b in r["intervals"] if b["view"]==v and b["method"]==reader]
            assert len(energy)==3
            rows.append(textrow(name,label,f"{p['pass_median']:.3f}",f"{p['median_ms']:.2f}",f"{p['p95_ms']:.2f}",f"{sorted(energy)[1]:.1f}"))
        assert ref["median_seconds"]/z["flow"]["pass_median"]==z["generator_pass"]
        assert ref["median_ms"]/z["flow"]["median_ms"]==z["generator_single"]
    return rows,dict(accuracy=r["result"],setup=r["setup"],cost=r["cost"],comparisons=r["comparison"],decision=r["decision"])



def two_faces(x):
    p="reading-confirmation/"
    r=x.load(p+"result.json")
    assert sorted(r["inputs"])==sorted(x.pins[p+k+".json"] for k in ("generator","freeze"))
    assert r["articles"]==256 and r["decision"]["model_size"]==21156826
    rows=[]
    for view,label in [("sans","Sans"),("serif","Serif")]:
        for method,title in [("installed","Installed"),("reader","Interaction"),("qwen","Qwen")]:
            tag=method+"-"+view
            metric=tag+(":exact" if method=="qwen" else ":spelling")
            hits=[round(128*r["stats"]["collections"][key]["rates"][metric]["value"]) for key in ("en-news","en-reviews","zh-news","zh-reviews")]
            assert sum(hits)==512*r["stats"]["macro"][metric]["value"]
            both=round(256*r["stats"]["macro"][metric+":pair"]["value"])
            local=round(512*r["stats"]["macro"][tag+":exact"]["value"]) if method!="qwen" else "--"
            t=r["timing"][tag]["full"]
            rows.append([label,title,*hits,sum(hits),local,both,f'{t["median_seconds"]:.3f}',f'{t["median_ms"]:.2f}'])
    return [textrow(*v) for v in rows],dict(decision=r["decision"],macro=r["stats"]["macro"])


def refusing(x):
    """One outcome for the entire set of marks under a no-answer question."""
    root="visual-evidence/"
    a=x.load(root+"result.json")
    assert a["freeze"]==x.pins[root+"freeze.json"] and not a["decision"]["retention"]
    rows=[]
    summary=a["summary"]
    contrast={}
    for language,title in [("en","English"),("zh","Chinese")]:
        s=summary[language]
        contrast[language]=dict(families=s["families"],pairs=s["pairs"],unexposed=s["no_measured_overlap"]["count"])
        for view,label in [("clean","PNG"),("jpeg","JPEG")]:
            paired=s["paired"][view]
            for arm,name in [("positive/cut","Positive"),("evidence/cut","Evidence")]:
                z=s["overall"][view][arm]
                yes,no=z["positive"],z["negative"]
                assert yes["rows"]+no["rows"]==s["rows"] and not (yes["failed"]+no["failed"])
                assert abs(z["balanced_site"]-(yes["exact"]/yes["rows"]+no["declined"]/no["rows"])/2)<1e-10
                rows.append(textrow(title,label,name,yes["exact"],yes["declined"],no["declined"],
                     paired["pair_successes"][arm],f'{z["balanced_site"]*100:.2f}'))
            contrast[language][view]=paired["gains"]["positive/cut"]["balanced_site"]
    retained=summary["retention"]
    comp=x.load("reading-program/training.json")
    trim=x.load("ribbon/training.json")
    assert not comp["admitted"] and not trim["admitted"]
    timings={}
    for v in ("clean","jpeg"):
        u=comp["summary"]["views"][v]
        w=trim["measurements"][v]
        assert u["matched"]==w["matched"]==32
        timings[v]=dict(program=1-1/u["ratio"],packed=1-1/w["ratio"],unchanged=w["exact_fields"])
    return rows,dict(answers=contrast,timing=timings,
            retention={v:{k:w["positive"]["exact"] for k,w in d.items()} for v,d in retained.items()})


def paired_transfer(x):
    root="context-words/"
    dev=x.load(root+"result.json")
    prev=x.load("question-change/result.json")
    first=x.load("grouped-reading/result.json")
    assert dev["answers"]==x.pins[root+"freeze.json"] and dev["drawing"]==x.pins[root+"drawing.json"]
    assert prev["answers"]==x.pins["question-change/freeze.json"]
    assert dev["previous"]==prev["previous"]==x.pins["grouped-reading/result.json"]
    findings={}
    for arm in ("interaction","grouped"):
        for k in dev["primary"]["collections"]:
            for a in (dev,prev):
                assert a["primary"]["collections"][k]["counts"][arm]==first["primary"]["collections"][k]["counts"][arm]
    rows=[]
    for name in ("interaction","grouped","full","conditional","change","direct","next","aligned"):
        sample=prev if name in ("full","conditional","change") else dev
        macro=sample["primary"]["macro"]
        assert all(v["n"]==128 for v in sample["primary"]["collections"].values())
        hits=[]
        for field,n in (("glyph",1024),("clean",1024),("jpeg",1024),("clean-both",512),("jpeg-both",512),("clean-spelling",1024),("jpeg-spelling",1024),("clean-erased",1024),("jpeg-erased",1024)):
            count=n*macro["rates"][name][field]["value"]
            assert count==int(count)
            hits.append(int(count))
        rows.append(textrow(name.title(),*hits))
    for report,keys in ((prev,("change/conditional","change/grouped")),(dev,("aligned/next","aligned/direct",dev["decision"]["nominee"]+"/grouped"))):
        for key in keys:
            findings[key]=report["primary"]["macro"]["continuations"][key]["print-both"]
    return rows,dict(contrasts=findings,nomination=dev["decision"],teacher=prev["decision"])



def matching_phrases(x):
    first="context-words/"
    second="visual-phrases/"
    a=x.load(first+"fresh-result.json")
    b=x.load(second+"result.json")
    generator=x.load(first+"generator.json")
    release=x.load(first+"fresh-freeze.json")
    learned=x.load(second+"freeze.json")
    assert a["inputs"]==[x.pins[first+"fresh-freeze.json"],x.pins[first+"generator.json"]]
    assert b["inputs"]==[x.pins[second+"freeze.json"],a["inputs"][1],x.pins[first+"fresh-result.json"]]
    assert x.pins[first+"selection.json"]==release["bindings"]["decision"]
    assert learned["bindings"]["reference"]==a["inputs"][0]
    assert a["model"]==x.load(first+"selection.json")["bindings"]["methods"]["nominee"]["reader"]=="direct"
    assert a["articles"]==b["articles"]==385 and a["stats"]["repeats"]==b["stats"]["repeats"]==10000
    assert a["decision"]["comparison_size"]==b["decision"]["comparison_size"]==generator["parameters"]["learned"]==2127532032
    rows=[]
    interval={}
    for view in ("sans","serif"):
        for key,name in [("interaction","Interaction"),("nominee","Direct"),("permuted","Permuted"),("bound","Bound"),("qwen","Qwen")]:
            z=b if key in {"permuted","bound"} else a
            tag=key+"-"+view
            times=z["timing"][tag]
            if key in {"interaction","qwen"}:
                assert times==b["timing"][tag]
            sections=z["stats"]["collections"]
            assert [v["n"] for v in sections.values()]==[192,149,24,20]
            def count(k):
                n=0
                sums=[]
                for cell in sections.values():
                    delta=cell["rates"][k]["value"]
                    sums.append(delta)
                    value=(1 if k.endswith(":pair") else 2)*cell["n"]*delta
                    assert abs(round(value)-value)<1e-8
                    n+=round(value)
                assert abs(sum(sums)/4-z["stats"]["macro"][k]["value"])<1e-8
                return n
            spelling=tag+(":exact" if key=="qwen" else ":spelling")
            text=count(spelling)
            both_text=count(spelling+":pair")
            if key=="qwen":
                found=paired="--"
                cue=count("qwen-question:exact")
            else:
                found=count(tag+":exact")
                paired=count(tag+":exact:pair")
                cue=count(tag+"-erased:exact")
            average=z["stats"]["macro"][spelling]["value"]*100
            clock=times["full"]
            assert times["questions"]==128 and times["calls"]==384
            assert sorted(clock["seconds"])[1]==clock["median_seconds"]
            rows.append(textrow(view.title(),name,found,paired,text,both_text,cue,f"{average:.1f}",f'{clock["median_seconds"]:.3f}',f'{clock["median_ms"]:.2f}'))
        for z,u,v in [(a,"nominee","interaction"),(b,"bound","interaction"),(b,"bound","permuted")]:
            label="vs-"+v+"-"+u+"-"+view+":exact:pair"
            interval[label]=z["stats"]["macro"][label]
    return rows,dict(limits=interval,tests=[{k:t["decision"][k] for k in ("weight_ratio","matched_100x_size","views")} for t in (a,b)])


def reading_work(x):
    stem="visual-phrases/"
    gpu=x.load(stem+"focused-result.json")
    earlier=x.load(stem+"result.json")
    cpu=x.load(stem+"cpu/result.json")
    browser=x.load(stem+"study/browser.json")
    sample=x.load(stem+"study/streams/examples.json")
    kit=x.load("reading-kit/result.json")
    assert kit["repeat_inventory"] and kit["source_checks"] == dict(streams=58,packets=11,unspelled=3,calls=14)
    assert kit["package"]["total_bytes"]==108_298_470
    assert gpu["freeze"]==x.pins[stem+"focused-freeze.json"] and gpu["grades"]==x.pins[stem+"result.json"]
    assert cpu["bindings"]["model"]==browser["model"]["digest"] and browser["model"]["point"]
    assert sample["browser"]==x.pins[stem+"study/browser.json"]
    paths=sample["streams"]
    for name,row in paths.items():
        if "png" not in row:
            continue
        if row["trace"] is not None:
            i,label=row["trace"]
            z=browser["checks"]["calls"][i]["streams"][label]
            assert z["packet"]==row["sha256"] and z["fingerprint"]==row["fingerprint"] and z["count"]==row["marks"]
        folder=stem+"study/streams/"
        assert digest(x.pool/(folder+name+".eqg"))==row["sha256"]
        if name in ("selection","answer","source_cut"):
            x.image(folder+name+".png",row["png"])
    assert paths["before"]==paths["after"]==dict(interval=[0,9],stop="interval")
    assert pathseq(paths,"marked","selection")==[2] and pathseq(paths,"working","answer")==[]
    assert paths["selection"]["text"] is None and paths["selection"]["opaque"]==1
    assert paths["evidence"]["png"]==paths["source_cut"]["png"]
    assert paths["answer"]["fingerprint"]==kit["sample"]["returned"][0]["visual"]
    assert browser["model"]["base_parameters"]==20_519_132 and browser["model"]["parameters"]==20_527_820
    assert all(gpu["identity"]["total"][k]==3080 for k in ("rows","same","replies","scans"))
    rows=[]
    speed={}
    transfer=gpu["transfer"]
    assert transfer["same_machine"] and not transfer["clears_ten_percent"] and not transfer["recommend"]
    for v in ("sans","serif"):
        data=[src["timing"][method+"-"+v] for src,method in ((earlier,"bound"),(transfer,"bound"),(transfer,"qwen"))]
        assert all(val["calls"]==384 and val["questions"]==128 for val in data)
        a,b,c=[t["full"] for t in data]
        left,right,ref=[median(t["seconds"]) for t in (a,b,c)]
        frac=1-right/left
        assert isclose(transfer["comparison"][v]["saved"],frac)
        factor=ref/right
        request=c["median_ms"]/b["median_ms"]
        assert isclose(factor,transfer["clock"]["views"][v]["ratio"])
        assert isclose(request,transfer["clock"]["views"][v]["individual_ratio"])
        rows.append(textrow("GPU",v.title(),128,f"{left:.3f}",f"{right:.3f}",f"{100*frac:.1f}",f"{factor:.2f}",f"{request:.2f}"))
        speed[v]=dict(pass_ratio=factor,request_ratio=request)
    assert cpu["summary"]["passed"] and cpu["summary"]["identical"] and len(cpu["calls"])==30
    assert all(v["match"] for v in cpu["calls"])
    data=cpu["summary"]["groups"]["development"]["seconds"]
    for label,col in [("Open","open"),("Open and read","total")]:
        a,b=[median(p[col] for p in data[v]["passes"]) for v in ("ordinary","point")]
        rows.append(textrow("CPU",label,8,f"{a:.3f}",f"{b:.3f}",f"{100*(1-b/a):.1f}","--","--"))
        speed[col]=a/b
    return rows,dict(speed=speed,agreement=gpu["identity"]["total"],kit=kit["source_checks"],case=sample["browser"])


def pathseq(paths,page,part):
    assert paths[page]["ordered"][:9]==paths[part]["ordered"]
    return [i for i,(a,b) in enumerate(zip(paths["answer"]["ordered"],paths[part]["ordered"],strict=True)) if a!=b]


def answer_reach(x):
    root="mark-transport/"
    runs=x.load(root+"course.json")
    check=x.load(root+"validation.json")
    record=x.load(root+"support.json")
    for k in ["theory","course","validation"]:
        assert x.pins[root+k+".json"]==record[k]
    assert check["course"]==record["course"] and record["band"]==96
    totals=record["counts"]
    verify=check["checks"]
    assert verify["rows"]==2*totals["pairs"]==91_684
    assert verify["gold"]-verify["coalesced"]==totals["gold_supported"]==120_188
    assert verify["coalesced"]==5 and runs["counts"]["targets_shared_after"]==0
    assert (runs["counts"]["distractors"],runs["counts"]["without_key"])==(91684,91737)
    groups=record["by_source"]
    assert all(sum(v.get(k,0) for v in groups.values())==n for k,n in totals.items() if k in next(iter(groups.values())))
    assert len(record["exhaustive"])==2*len(groups)==16 and record["tiny"]["map_width_combinations"]==2048
    chinese={"CMRC","DRCD","DuReader"}
    assert chinese<set(groups) and all(v["gold_lost_with_first"]==0 for v in groups.values())
    rows=[]
    for title,names in (("Chinese",chinese),("English",set(groups)-chinese),("All",set(groups))):
        keys=["pairs","old_band","supported","new_band","added","lost_with_first"]
        n,b,a,c,f,l=[sum(groups[v][k] for v in names) for k in keys]
        assert b>=c==a+f
        rows.append(textrow(title,f"{n:,}",*(f"{v/1e6:,.2f}" for v in (b,a,c,f)),f"{100*f/c:.2f}",f"{l:,}"))
    verified={}
    for k,n in ((root+"theory",14),("evidence-geometry/theory",11)):
        algebra=x.load(k+".json")
        assert algebra["count"]==n and algebra["version"].startswith("Lean (version 4.12.0")
        for f,t in algebra["modules"].items():
            assert digest(x.pool.parent.parent/f)==t["source"] and len(t["axioms"])==t["count"]
            assert all(set(v)<={"Classical.choice","Quot.sound","propext"} for v in t["axioms"].values())
            verified[f]=t["count"]
    assert sum(verified.values())==25 and totals["affected"]==45799 and totals["largest_difference"]==94
    return rows,dict(addresses=totals, proofs=verified, course=runs["counts"], repeated=verify)


def smaller_readers(x):
    base="evidence-geometry/"
    selected=x.load(base+"selection.json")
    score=x.load(base+"development.json")
    specs=x.load(base+"release.json")
    old=x.load("visual-phrases/release.json")
    assert specs["bindings"]["reference"]==x.pins["visual-phrases/release.json"]
    assert score["release"]==selected["release"]==x.pins[base+"release.json"]
    assert selected["development"]==x.pins[base+"development.json"]
    assert score["articles"]==385 and selected["short"]=="posterior" and selected["for_cost"]=="bound"
    groups=score["stats"]["collections"]
    assert sum(v["n"] for v in groups.values())==385
    rows=[]
    cost={}
    for model in ("deep","bound","posterior","forecast","shifted"):
        spec=(old if model=="bound" else specs)["models"][model]
        invent=spec["inventory"]
        total=invent["floating"]+invent["assignments"]
        assert total==invent["total"] and invent["assignments"]==3145728
        cost[model]=dict(total=total)
        secs="--"
        if model!="bound":
            tag=base+model+".json"
            state=x.load(tag)
            pointer=specs["bindings"]["training"][model]
            assert x.pins[tag]==pointer["fit"] and pointer["weights"]==state["weights"] and pointer["signature"]==state["final"]
            summary=state["traversals"]
            assert state["steps"]==32388 and len(summary)==3
            assert all(u["questions"]==335002 and u["pairs"]==45842 and u["double_weight"]==44331 for u in summary)
            if model!="deep":
                assert sum(u["covered_marks"] for u in summary)==65990918
                assert sum(u["covered_runs"] for u in summary)==19520485
            run,=state["runs"]
            a,b=[run[k]["boards"][0] for k in ("before","after")]
            assert a["uuid"]==b["uuid"] and not run["cost"]["swap"]
            joules=(b["millijoules"]-a["millijoules"])/1e3
            seconds=run["cost"]["wall_seconds"]
            cost[model].update(seconds=seconds,joules=joules)
            secs=f"{seconds:.1f}"
        count=[]
        for f in ("sans","serif"):
            for k in ("exact","spelling","exact:pair"):
                scale=1 if k.endswith("pair") else 2
                count.append(sum(round(s["rates"][model+"-"+f+":"+k]["value"]*s["n"]*scale) for s in groups.values()))
        rows.append(textrow(model.title(),f"{total/1e6:.2f}",secs,*map(str,count)))
    floors=score["selection"]["geometry_floors"]
    assert not selected["geometry_advantage"] and max(floors.values())<=0
    assert rows[2:] and not score["selection"]["meets_development"]
    return rows,dict(learning=cost,decision=score["selection"])


def keeping_depth(x):
    base="normalized-reading/"
    decision,score,spec,project,mean,red=(x.load(base+k+".json") for k in ("decision","fresh","release","project","mean","reduction"))
    assert decision["fresh"]==x.pins[base+"fresh.json"] and decision["release"]==x.pins[base+"release.json"]
    assert not decision["qualifies"] and not decision["bilingual_retention"] and not decision["correction_supported"]
    assert red["active"]==917841
    transfer=red["validation"]
    assert transfer["questions"]==3985 and len(transfer["local"])==24
    assert all(c["project"]["squared_error"]<c["mean"]["squared_error"] for c in transfer["local"].values())
    assert [transfer["models"][k]["locations"] for k in ["deep","mean","project"]]==[2850,1536,2328]
    notes={}
    for name,item in (("project",project),("mean",mean)):
        total=spec["models"][name]["inventory"]["total"]
        assert total==21124316
        assert item["steps"]==32388 and len(item["traversals"])==3
        assert all(t["questions"]==335002 and t["pairs"]==45842 for t in item["traversals"])
        notes[name]=dict(size=total,updates=item["steps"])
    groups=score["stats"]["collections"]
    checks=score["stats"]["macro"]["bilingual"]
    assert checks["vs-bound-project-serif:exact:pair"]["interval"]==[-0.05078125,0.03515625]
    rows=[]
    for name in ("posterior","bound","mean","project","deep"):
        counts=[]
        for print_ in ("sans","serif"):
            tag=name+"-"+print_
            numbers=[groups[k] for k in ("en-reddit","zh-writing")]
            assert all(g["n"]==128 for g in numbers)
            counts += [round(256*g["rates"][tag+":spelling"]["value"]) for g in numbers]
            counts += [sum(round(128*g["rates"][tag+":exact:pair"]["value"]) for g in numbers)]
            cost=score["timing"]["bilingual"][tag]
            assert cost["calls"]==192 and cost["questions"]==64
            counts += [format(cost["full"]["median_ms"],".2f")]
        rows.append(textrow(name.title(),*map(str,counts)))
    return rows,notes


def choosing_the_picture(x):
    old=x.load("inline-reading/result.json")
    change=x.load("mark-transport/result.json")
    stem="visual-boundaries/"
    fit=x.load(stem+"fit.json")
    freeze=x.load(stem+"freeze.json")
    cx=x.load(stem+"result.json")
    assert cx["freeze"]==x.pins[stem+"freeze.json"] and freeze["bindings"]["detector"]==x.pins[stem+"fit.json"]
    assert freeze["detector"]==fit["parameters"]==406339 and fit["steps"]==16384 and freeze["total"]==17376543
    assert not cx["decision"]["eligible"] and not change["decision"]["predictive_benefit"]
    assert change["decision"]["choice"]=="initial"
    groups=[(a,b) for a in ("en","zh") for b in ("sans","serif")]
    rows=[]
    totals={}
    for name in ("bound","initial","repeat","contract","predict"):
        a=old["conditions"] if name=="bound" else change["pictures"]
        panels=[a[k][s]["models"][name] for k,s in groups]
        assert all(p["asked"]["marked"]==256 for p in panels)
        item=[sum(p[m][v] for p in panels) for m,v in (("asked","location"),("asked","exact"),("erased","exact"),("asked","joint"),("asked","intact_location"))]
        totals[name]=item
        rows.append(textrow("Two",name.title(),*map(str,item)))
    assert totals["bound"][1]==29
    for task,count in (("reused","Two"),("additional","Four")):
        for camera in ("unchanged","single","pooled"):
            c=[cx[task][a][b] for a,b in groups]
            assert all(p["marked"]==256 and p["pages"]==64 for p in c)
            v=[p["results"][camera] for p in c]
            obs=[sum(m["asked"][k] for m in v) for k in ("located","exact")]
            obs.extend([sum(m["erased"]["exact"] for m in v),sum(m["asked"]["four"] for m in v)])
            if camera=="unchanged" and task=="reused":
                assert obs==totals["contract"][:4]
            available=sum(m["possible"] for m in v)
            if camera=="pooled":
                assert last==(obs,available)
                if task=="additional":
                    assert sum(m["asked"]["partner"] for m in v)==193
                    assert sum(m["asked"]["distractor"] for m in v)==81
                    assert sum(m["erased"]["four"] for m in v)==0
                    assert sum(m["all_possible"] for m in v)==255
                assert min(m["contrasts"]["pooled"]["asked_vs_unchanged"]["interval"][0] for m in c)>0
            if camera=="single": last=obs,available
            if camera=="pooled" or (task=="additional" and camera=="unchanged"):
                rows.append(textrow(count,"New cuts" if camera=="pooled" else "Contract",*map(str,obs),"--"))
            totals[task+camera]=[available]+obs
    return rows,totals


def late_answers(x):
    base="article-scale/"
    result,freeze,fit,source,replay,web,pages=(x.load(base+k+".json") for k in ("result","freeze","fit","sources","replay","physical-browser","pages"))
    assert result["bindings"]["freeze"]==x.pins[base+"freeze.json"] and freeze["bindings"]["fit"]==x.pins[base+"fit.json"]
    assert result["bindings"]["audit"]==x.pins[base+"replay.json"]
    assert replay["counts"]["long_decisions"]==replay["counts"]["paired_glyph_frames"]==25344
    assert fit["admitted"] and fit["entries"]==2310 and fit["windows"]==255704 and fit["questions"]==60564
    assert result["decision"]["use"] and not result["decision"]["improvement_over_overlap"]
    assert pages["counts"]["kept"]==224 and pages["totals"]["records"]==9258002
    assert web["physical"] and not web["ordinal"] and web["result"]==x.pins[base+"result.json"]
    assert web["details"]["sans"]["offset"]==1
    rows=[]
    intervals={}
    for name,title in (("glyph","Glyphs"),("sans","Sans"),("serif","Serif")):
        v=result["views"][name]
        prim=v["primary"]
        assert prim["questions"]==448 and prim["documents"]==224
        m=prim["methods"]
        r=m["learned"]
        counts=[m[k]["exact"] for k in ("first","raw","local","overlap","zero","learned","learned_erased")]+[r["both"],r["spelling"]]
        rows.append(textrow(title,*map(str,counts)))
        for mode in ("first","overlap"):
            key="learned-"+mode
            pair=prim["changes"][key]
            assert r["exact"]-m[mode]["exact"]==pair["gains"]-pair["losses"]
            intervals[name+mode]=v["comparisons"][key]
        assert intervals[name+"first"]["interval"][0]>0
        assert intervals[name+"overlap"]["interval"][0]<0<intervals[name+"overlap"]["interval"][1]
    return rows,intervals


def second_question(x):
    interval,run,first,transfer,packed,check,stops=(x.load(name) for name in ["reading-schedule/result.json","reading-schedule/frozen.json","page-inquiries/result.json","reader-storage/result.json","reader-storage/pack.json","reading-schedule/ordered.json","page-inquiries/stops.json"])
    assert check["admitted"] and check["comparisons"]["retained"]["answers"]==128
    assert interval["bindings"]["prior"]==x.pins["page-inquiries/result.json"]
    assert interval["bindings"]["observed"]==x.pins["reading-schedule/frozen.json"]
    assert run["bindings"]["trial"]==x.pins["reading-schedule/ordered.json"]
    assert transfer["bindings"]["pack"]==x.pins["reader-storage/pack.json"]
    assert packed["complete"]==41308649 and packed["profiles"][-1]["expanded_bytes"]==108563000
    assert not transfer["decision"]["reader"]
    assert transfer["tests"]["cuda"]["agreements"]["joint"]==2813
    assert transfer["tests"]["cpu"]["agreements"]["joint"]==2839
    assert transfer["tests"]["cpu"]["pen"]["agreements"]["joint"]==31
    assert run["repeat"]==384 and run["comparisons"]["raw"]==1428
    dec=interval["decision"]
    assert not dec["saving"] and dec["quality"] and dec["same_device"]
    assert dec["entries"]==20519132 and dec["comparator_entries"]==2127532032
    times={}
    rows=[]
    for key in ("sans","serif"):
        old=first["first_and_second"]["bilingual"]
        col=[old[key+"-"+str(j)] for j in (0,1)]
        candidate=interval["timing"]["bilingual"][key]
        other=first["timing"]["qwen"]["bilingual"][key]
        end=interval["sensitivity"][key]["ended"]
        assert end["n"]==stops["views"][key]["ended"]["n"]
        assert candidate["sessions"]==other["sessions"]==32
        speed=dec["views"][key]["speed"]["qwen"]["total"]
        assert abs(speed["ms"]-other["total"]["ms"]/candidate["total"]["ms"])<1e-10
        assert abs(speed["median_pass_seconds"]-other["total"]["median_pass_seconds"]/candidate["total"]["median_pass_seconds"])<1e-10
        for desc,field,metric in (("Reader",candidate,"spelling"),("Qwen",other,"cached")):
            ok=[row[metric] for row in col]
            assert all(row["n"]==256 for row in col)
            rows.append(textrow(key.title(),desc,*map(str,ok),*(f'{field[l]["ms"]:.2f}' for l in ("first","second","total")),f'{field["total"]["p95_ms"]:.2f}',f'{field["total"]["median_pass_seconds"]:.3f}'))
        times[key]=dict(ordinary=speed,natural=end,vs_open=dec["views"][key]["saving"]["open"])
    return rows,times


def anticipate_pairs(x):
    study,visible,data,course,old,price,learn,proof=(x.load(name) for name in ["drawing-order/decision.json","drawing-order/readings.json","drawing-order/freeze.json","drawing-order/course.json","glyph-composition/result.json","glyph-composition/reply-time.json","drawing-order/plan.json","drawing-order/axioms.json"])
    assert study["readings"]==x.pins["drawing-order/readings.json"]
    assert visible["bindings"]["freeze"]==x.pins["drawing-order/freeze.json"]
    assert data["bindings"]["models"]["plan"]==x.pins["drawing-order/plan.json"]
    assert study["ledger"]==visible["ledger"] and data["answers"]==26624
    assert course["training"]["target_drawings"]*8==learn["pictures"]==1227664
    assert learn["job"]["auxiliary"]==74304 and learn["updates"]==26976
    assert course["questions"]["questions"]==512 and course["questions"]["training"]==0
    assert price["weights"]["roles"]["writer"]==1516966 and price["weights"]["standalone"]==2566486
    assert price["comparison"]["changed"]==0
    assert study["dictionary"]["totals"]["combined"]==old["questions"]["success"]["combined"]==1906
    pages=study["pictures"]
    new=pages["rewritten"]
    full=new["intact"]["test"]
    a=pages["original"]["intact"]["test"]
    assert full["n"]==364 and all(b["primary"]["n"]==128 for b in new.values())
    names=("combined","rehearse","plan","optical","bag","full")
    rows=[]
    for k in names:
        c=full["counts"][k]
        f=c["fields"]
        assert f["strict"]==full["totals"][k]
        if k in ("combined","full"):
            first=old["illustrations"]["test"]["intact"]
            assert a["counts"][k]["fields"]["reversed"]==first["attributes"][k]["reversed"]
            assert a["totals"][k]==first["success"][k]
        label={"combined":"Initial","full":"Larger"}.get(k,k.title())
        counts=[a["totals"][k],f["strict"],f["two"],f["ordered"],f["reversed"],
                c["languages"]["en"]["both"],c["languages"]["zh"]["both"],
                *(new[q]["primary"]["totals"][k] for q in ("intact","substitute"))]
        rows.append(textrow(label,*map(str,counts)))
    return rows,dict(paired={key:z["primary"] for key,z in new.items()},decision=study["decision"],
                     cps=price["execution"]["ratio_pass"])


def folded_language(x):
    fit,freeze,wmt,reading,first,extra,fresh,partition,control,initial,arm,retention,decision = (x.load(name) for name in ["folded-writing/fit.json","folded-writing/outputs/freeze.json","folded-writing/translation/wmt19.json","folded-writing/reading.json","folded-writing/translation/translations.json","folded-writing/translation/additional.json","folded-writing/translation/fresh.json","folded-writing/endings.json","context-writing/free/result.json","context-writing/endings.json","folded-writing/outputs/folded.json","folded-writing/retention.json","folded-writing/decision.json"])
    assert freeze["binding"]["weights"]==fit["weights"]==arm["model"]
    assert decision["fit"]==x.pins["folded-writing/fit.json"]
    assert decision["freeze"]==x.pins["folded-writing/outputs/freeze.json"]
    assert fit["steps"]==165707 and fit["totals"]["active"]==2004016578
    assert decision["inventory"]["total"]==arm["inventory"]["total"]==21256994
    assert decision["responses"]==freeze["count"]==35394
    assert reading["previous"]==x.pins["context-writing/free/result.json"]
    assert reading["documents"]==512 and len(retention["required"])==14
    for d in [reading,wmt,first,extra,fresh,retention]:
        assert d["freeze"]==decision["freeze"]
    for task,u in ((wmt,"wmt19"),(first,"translations"),(extra,"additional"),(fresh,"fresh")):
        assert decision["assessments"][u]==partition["cohorts"][u]["summary"]==x.pins[f"folded-writing/translation/{u}.json"]
        assert task["ledger"]==partition["cohorts"][u]["ledger"]
    assert initial["cohorts"]["translations"]["scores"]["all"]["shared"]["patterns"]["both"]["count"]==1640
    assert first["n"]==2048 and extra["n"]==448 and fresh["n"]==512
    rows=[]
    counts={}
    for k in ("guided","shape","context","folded","shared"):
        qa=[]
        if k!="shared":
            for view in ("glyph","clean","jpeg","erased"):
                label=k+"-"+view
                scores=[g["scores"][label] for g in reading["all"]["collections"].values()]
                assert sum(s["n"] for s in scores)==1024
                hits=sum(s["exact"] for s in scores)
                assert reading["all"]["macro"][label]["rate"]==hits/1024
                if k!="folded":
                    assert control["all"]["macro"][label]["rate"]==hits/1024
                qa.append(str(hits))
        else:
            qa=["--"]*4
        en,zh=(wmt["groups"]["wmt19_"+s] for s in ("en","zh"))
        assert (en["n"],en["units"],zh["n"],zh["units"])==(971,157,1631,123)
        assert abs((en["value"][k]+zh["value"][k])/2-wmt["macro"]["value"][k])<1.e-15
        tr=[f'{wmt["macro"]["value"][k]:.4f}',f'{wmt["macro"]["value"][k+"_mismatch"]:.4f}',
            str(en["arms"][k]["scores"]["ended"]),str(zh["arms"][k]["scores"]["ended"])]
        rows.append(textrow(k.title(),*qa,*tr))
        counts[k]=[retention["statistics"][tag]["sums"][k][retention["statistics"][tag]["criterion"]] for tag in retention["required"]]
    terms=partition["cohorts"]["wmt19"]["scores"]
    both=sum(terms[d]["shared"]["patterns"]["both"]["contribution"] for d in ("en","zh"))/2
    gap=wmt["macro"]["difference"]["shared"]["mean"]
    assert round(both/gap*100)==58 and terms["all"]["shared"]["patterns"]["both"]["count"]==2031
    assert counts["folded"]==[2,2,3,2,644,362,249,74,477,474,456,103,168,10]
    assert decision["decision"]["improvement"]["reading"] and not decision["decision"]["passes"]
    return rows,dict(scores=wmt["macro"],cost={k:d["tasks"]["wmt19"] for k,d in decision["run_costs"].items()},other=counts,completion=both,intervals=reading["all"]["comparisons"],decision=decision["decision"])


def answer_roles(x):
    panel,course,trial,b,m,c,r,f,out,orig,proof = (x.load(name) for name in ["role-exchange/panel.json","role-exchange/course.json","role-exchange/trial.json","role-exchange/balanced.json","role-exchange/mapped.json","role-exchange/coupled.json","role-exchange/release.json","role-exchange/freeze.json","role-exchange/result.json","visual-roles/result.json","role-exchange/objectives.json"])
    def pin(k):
        return x.pins["role-exchange/"+k+".json"]
    assert panel["bindings"]["earlier"]==x.pins["visual-roles/result.json"]
    assert course["bindings"]["panel"]==pin("panel")
    assert trial["admitted"] and trial["bindings"]["course"]==pin("course")==proof["course"]
    assert course["summary"]["counts"]["requests"]==proof["items"]["pairs"]*2==366736
    assert r["bindings"]["training"]==[pin(k) for k in ("trial","balanced","mapped","coupled")]
    assert f["bindings"]["release"]==pin("release") and out["freeze"]==pin("freeze")
    assert f["counts"]==dict(mixed=2048,earlier=1280,ordinary=770)
    assert out["grades"]==81960
    langs=("en","zh")
    earlier=[orig["mixed"][lang]["results"]["predict"]["asked"] for lang in langs]
    assert [sum(z["text"][k] for z in earlier) for k in ("n","hit","other_mark")]==[640,146,204]
    assert sum(z["sign"]["hit"] for z in earlier)==513
    arms=["base","predict","balanced","mapped","coupled"]
    cost={}
    for arm,fit in zip(arms[2:],(b,m,c),strict=True):
        assert fit["step"]==24168 and fit["job"]["arm"]==arm
        assert r["bindings"]["adapters"][arm]["sha256"]==fit["weights"]
        assert r["sizes"][arm]["entries"]==21220863
        assert [e["questions"] for e in fit["epochs"]]==[366736,366736]
        cost[arm]=sum(j["cost"]["wall_seconds"] for j in fit["runs"])
    rows=[]
    for a in arms:
        data=[]
        totals=[0,0]
        for lang in langs:
            z=out["mixed"][lang]["results"][a]["asked"]
            assert z["groups"]==256 and z["sign"]["n"]==z["text"]["n"]==512
            assert 2*z["four"]<=min(z["sign"]["hit"],z["text"]["hit"])
            data.extend([z["four"],z["sign"]["hit"],z["text"]["hit"]])
            totals[0]+=z["text"]["other_mark"]
            totals[1]+=z["all_conditions"]
        rows.append(textrow(a.title(),*map(str,data+totals)))
    return rows,dict(decision=out["decision"],cost=cost,contrasts={lang:out["mixed"][lang]["contrasts"] for lang in langs})



def grid_prediction(x):
    trial,proof,answer,predict,moved,release,d,f,dev,fresh,out = (x.load(name) for name in ["visible-language/trial.json","visible-language/axioms.json","visible-language/answer.json","visible-language/predict.json","visible-language/moved.json","visible-language/release.json","visible-language/development-freeze.json","visible-language/fresh-freeze.json","visible-language/development.json","visible-language/fresh.json","visible-language/decision.json"])
    def pin(k):
        return x.pins["visible-language/"+k+".json"]
    arms=["answer","predict","moved"]
    assert proof["count"]==9 and trial["admitted"]
    assert release["bindings"]["inputs"]==[pin(k) for k in ["trial",*arms]]
    assert d["bindings"]["models"]==f["bindings"]["models"]==out["release"]==pin("release")
    assert dev["models"]==pin("development-freeze") and fresh["models"]==pin("fresh-freeze")
    assert dev["articles"]==385 and fresh["articles"]==357
    assert out["fresh"]==pin("fresh") and out["development"]==pin("development")
    assert len(out["contrasts"])==4 and out["prediction_supported"]==all(t["interval"][0]>0 for t in out["contrasts"].values())
    def row(arm,view,metric="exact"):
        key=f"{arm}-{view}:{metric}"
        z=fresh["stats"]["macro"]["bilingual"][key]["value"]
        q=[fresh["stats"]["collections"][k] for k in ["en-reddit","zh-writing"]]
        assert all(i["n"]==128 for i in q) and abs(z-sum(i["rates"][key]["value"]/2 for i in q))<1e-10
        return round(z*(256 if metric=="exact:pair" else 512))
    rows=[]
    for k,fit in zip(arms,[answer,predict,moved],strict=True):
        assert fit["job"]["arm"]==k and fit["steps"]==32388 and fit["job"]["start"]==answer["job"]["start"]
        assert sum(t["covered_marks"] for t in fit["traversals"])==42484543 and fit["mask_state"]==answer["mask_state"]
        a=k+"_grid"
        inv=release["models"][a]["inventory"]
        assert inv["total"]==17533724 and inv["assignments"]==inv["lexical_keys"]==inv["stored_scores"]==0
        assert release["models"][k+"_lexical"]["inventory"]["total"]==20779676
        for view in ["sans","serif"]:
            counts=[row("bound",view),row(k+"_lexical",view),row(a,view),row(a,view+"-erased"),row(k+"_blind",view),row(a,view,"spelling"),row(a,view,"exact:pair")]
            rows.append(textrow(k.title(),view.title(),*map(str,counts)))
    return rows,dict(contrasts=out["contrasts"],tests=out["readers"],eligible=out["eligible_for_replay"])



def stored_page(inputs):
    def data(name):
        return inputs.load("page-first/"+name+".json")
    def pin(name):
        return inputs.pins["page-first/"+name+".json"]
    s=data("fresh")
    t=data("pairs")
    v=data("decision")
    assert s["models"]==pin("fresh-freeze") and v["release"]==pin("release")
    assert t["decision"]==pin("decision") and t["ledger"]==s["ledger"] and s["articles"]==357
    assert t["largest_absolute_error"]==0 and t["estimates_and_intervals"]==780
    stats=s["stats"]["macro"]["bilingual"]
    def item(name,face,k):
        addr=f"{name}-{face}:{k}"
        den=256 if k=="exact:pair" else 512
        y=stats[addr]["value"]*den
        assert y==sum(s["stats"]["collections"][role]["rates"][addr]["value"]*den/2
                      for role in ("en-reddit","zh-writing"))
        assert int(y)==y
        return int(y)
    faces=("sans","serif")
    tab=[]
    for arm,n in (("bound",6),("joint",5),("page",5),("predict",5)):
        if n==5:
            assert data("release")["models"][arm]["inventory"]["total"]==18744668
        tab.append(textrow(arm.title(),n,*(item(arm,f,k) for f in faces for k in ("exact","spelling","exact:pair"))))
    store=data("cached")
    tm=data("latency")
    assert tm["bindings"]["observed"]==pin("cached") and store["bindings"]["models"]==pin("release")
    assert not tm["decision"]["matched_hundredfold"] and not v["prediction_supported"]
    calls=store["comparisons"]
    assert calls["calls"]==calls["scans"]==1428 and calls["calls"]-calls["raw"]==17 and calls["equivalent"]==4
    test={}
    for f in faces:
        paired=t["tables"][f]["page"]["joint"]
        assert paired["gains"]-paired["losses"]==item("page",f,"exact")-item("joint",f,"exact")
        results=tm["decision"]["sensitivity"][f]
        for k in ("all","ended"):
            a=results[k]["times"]
            for field,value in results[k]["ratio"].items():
                assert a["qwen"][field]/a["retained"][field]==value
        test[f]=dict(locations=paired,spelling=stats["vs-joint-page-"+f+":spelling"],
                     both=stats["vs-page-predict-"+f+":exact:pair"],clock=results)
    return tab,dict(checks=test,calls=calls,totals=s["articles"])


def tied_language(x):
    def data(k):
        return x.load(f"tied-writing/{k}.json")
    def h(k):
        return x.pins[f"tied-writing/{k}.json"]
    manifest=data("news")
    fit=data("fit")
    verdict=data("decision")
    qa=data("reading")
    assert fit["history"]==h("curve") and fit["trial"]==h("trial")
    assert verdict["fit"]==h("fit") and verdict["freeze"]==h("outputs/freeze")
    assert verdict["news"]==h("news") and manifest["qualified"]
    assert verdict["inventory"]["total"]==21132480
    assert verdict["inventory"]["writer_weights"]==fit["weights"]
    assert fit["totals"]["updates"]==165707
    for k,file in {"answers":"reading","retention":"retention",**{t:"translation/"+t for t in ("fresh","translations","additional","wmt19","wmt20")}}.items():
        assert verdict["assessments"][k]==h(file)
        assert data(file)["freeze"]==h("outputs/freeze")
    primary=data("translation/wmt20")
    old=data("translation/wmt19")
    assert primary["n"]==manifest["count"]==1798 and old["n"]==2602
    assert primary["trials"]==10000 and primary["seed"]==602990
    assert qa["draws"]==10000 and qa["documents"]==512
    rows=[]
    for k in ("folded","tied","shared"):
        stops=[]
        for lang,(n,articles) in (("en",(996,150)),("zh",(802,130))):
            grp=primary["groups"]["wmt20_"+lang]
            assert (grp["n"],grp["units"])==(n,articles)
            stops.append(grp["arms"][k]["scores"]["ended"])
        for obj in (primary,old):
            for key in (k,k+"_mismatch"):
                assert abs(sum(group["value"][key] for group in obj["groups"].values())/2-obj["macro"]["value"][key])<1e-14
        rates=[]
        if k!="shared":
            for visual in ("glyph","clean","jpeg","erased"):
                name=k+"-"+visual
                v=[a["scores"][name] for a in qa["all"]["collections"].values()]
                assert sum(a["n"] for a in v)==1024
                good=sum(a["exact"] for a in v)
                assert qa["all"]["macro"][name]["rate"]==good/1024
                rates.append(str(good))
        else:rates=["--"]*4
        nums=[primary["macro"]["value"][k],primary["macro"]["value"][k+"_mismatch"],old["macro"]["value"][k]]
        rows.append(textrow(k.title(),*[f"{n:.4f}" for n in nums], *map(str,stops),*rates))
    assert primary["decision"]==verdict["news_verdict"] and qa["decision"]==verdict["answers"]
    ui=data("interface")
    direct=data("actions")
    assert ui["decision"] == h("decision") and ui["freeze"] == h("outputs/freeze")
    assert ui["weights"] == fit["weights"] and len(ui["cases"]) == 14
    assert direct["interface"] == h("interface") and direct["archive"] == h("outputs/tied")
    assert direct["counts"]["n"] == 137
    assert all(r["same_picture"] and r["same_stop"] for r in direct["rows"].values())
    assert not verdict["decision"]["passes"] and not verdict["decision"]["quality_for_replacement"]
    assert sum(verdict["skills"]["folded"]["conditions"].values()) == 8
    assert abs(fit["sessions"][0]["cost"]["wall_seconds"]-21303.06)<0.01
    return rows,dict(differences=primary["macro"]["difference"],costs={n:g["tasks"]["wmt20"] for n,g in verdict["run_costs"].items()},qa=qa["all"]["comparisons"],decision=verdict["decision"],parameters=verdict["inventory"]["total"])



def visual_exam(src):
    def info(k):
        return src.load("visual-dialogue/"+k+".json")
    def pin(k):
        return src.pins["visual-dialogue/"+k+".json"]
    arms=("untouched","answers","predict")
    panel,bank=info("panel"),info("training")
    assert bank["panel"]==pin("panel") and bank["examples"]==32768
    assert sum(bank["question_as_image"].values())==25764
    assert bank["tasks"]==dict(book=3072,charts=1536,dialogue=1536,formation=1024,reading=8192,science=1024,translate=16384)
    assert panel["tasks"]==dict(book=128,chart=48,reading=512,science=48,wmt22=429)
    pre=info("prefix")
    assert pre["trial"]==pin("trial")
    assert pre["parts"]==[pin(f"prefix/{i}") for i in range(8)]
    pieces=[info(f"prefix/{i}") for i in range(8)]
    assert sum(o["counts"]["labels"] for o in pieces)==pre["counts"]["labels"]==589192
    assert sum(o["counts"]["bytes"] for o in pieces)==58485439008
    assert round(sum(o["cost"]["wall_s"] for o in pieces))==1769
    assert round(sum(o["gpu"]["whole_board_j"] for o in pieces)/1000)==420
    for o in pieces:
        assert o["gpu"]["base"]["learned"]==2127532032
        assert o["counts"]["requests"]==4096 and o["trial"]==pre["trial"]
    a,b=[info(k) for k in arms[1:]]
    assert a["initial"]==b["initial"]==pre["initial"]
    assert a["prefix"]==b["prefix"]==pin("prefix")
    for k,h in zip(arms[1:],(a,b)):
        assert h["parameters"]==6225920 and h["trace"][-1]["last"]==2048
        assert h["ledger"]==src.pins["visual-dialogue/"+k+".jsonl.gz"]
        assert h["tasks"]==bank["tasks"]
    assert a["coefficient"]==0 and b["coefficient"]==.12
    lock=info("freeze")
    assert lock["panel"]==pin("panel")
    result=info("result")
    assert result["freeze"]==pin("freeze")
    checks=info("controls")
    assert checks["outputs"]==9813
    assert checks["bindings"]["evidence/stream-v1/visual-dialogue/result.json"]==pin("result")
    for k in arms:
        job=info("replies/"+k)
        assert lock["arms"][k]==pin("replies/"+k)
        assert job["requests"]==3271
    singleton=info("single")
    assert singleton["freeze"]==pin("freeze") and len(singleton["rows"])==52
    assert [singleton["arms"][arm]["total"]["equal"]["packet"] for arm in arms]==[29,50,48]
    assert [round(info("replies/"+k)["production_s"],1) for k in arms]==[739.1,313.6,309.9]
    assert [info("replies/"+k)["throughput"]["decisions"] for k in arms]==[169643,41207,42577]
    assert checks["intervals"]==372
    full=result["metrics"]
    assert full["reading"]["metrics"]["predict"]["typed"]["both"]==76
    assert [full["reading"]["metrics"][k]["photograph"]["exact"] for k in arms]==[7,250,250]
    assert [full["book"]["metrics"][k]["photograph"]["exact"] for k in arms]==[0,96,97]
    for task,contrast,bounds in [
        ("reading","predict-untouched",(.301,.246,.359)),
        ("reading","predict-answers",(.008,-.016,.031)),
        ("wmt22/zh-en","predict-untouched",(-.027,-.048,-.004))]:
        interval=full[task]["paired"][contrast+"/photograph"]
        assert tuple(round(interval[n],3) for n in ("mean","lower","upper"))==bounds

    rows=[]
    for k in arms:
        def metric(cohort,view="photograph"):
            return full[cohort]["metrics"][k][view]
        vals=[k.title()]
        for task in ("reading","book"):
            item=metric(task)
            control=checks["groups"][task]["pair_controls"][k]
            assert control["two_inputs"]<=item["both"]==control["both"]
            vals.extend(map(str,[item["both"],control["two_inputs"]]))
        for direction in ("en-zh","zh-en"):
            vals.append(f'{metric("wmt22/"+direction)["family_mean"]:.4f}')
        for task in ("chart/test","science/test"):
            vals.append(str(metric(task)["exact"]))
        rows.append(textrow(*vals))
    return rows,dict(singleton=singleton["arms"],decision=result["decision"],cost={k:info("replies/"+k)["cost"] for k in arms},
                     intervals={k:v["paired"] for k,v in full.items() if k in ("reading","book","wmt22/en-zh","wmt22/zh-en")})



def bound_marks(x):
    documents=[]
    for topic in ["visual-library","inline-glyphs","verified-heading"]:
        item=x.load(topic+"/result.json")
        assert x.pins[topic+"/freeze.json"]==item["freeze"]
        documents.append(item)
    study,mixed,located=documents
    tables=[]
    for key,leg in [("sign","Characters"),("word","English")]:
        trained=study["pools"][key]["counts"]
        assert trained["untouched"]["all"]["actual"]["paired"]==0
        fit=trained["adapted"]["all"]
        raw=mixed["by_domain"][key]
        assert raw["actual"]["split"]["pairs"]==raw["actual"]["flat"]["pairs"]==128
        fields=[leg,fit["paired"],*[fit[u]["paired"] for u in ("actual","clear","rotate","blind")],
                *[raw[k][a]["paired"] for k in ("actual","supplied") for a in ("split","flat")]]
        tables.append(textrow(*fields))
    assert located["accepted"] and not any(mixed["criteria"][k]["eligible"] for k in ("split","flat"))
    arms=located["panels"]["verification"]
    for key,want in [("sign",[290,389,434]),("word",[352,307,352])]:
        assert [arms[key]["both"]["arms"][k]["complete"] for k in ("generated","point","verified")]==want
    panel=x.load("open-inscription/mixed.json")
    first,missing,earth=[next(r for r in panel["rows"] if r["name"]==n) for n in ("water","earth-missing","earth")]
    assert first["fields"]==["oracle","typed","seal"]
    assert missing["fields"]==earth["fields"]==["bronze","typed","seal"]
    assert not missing["oracle_present"] and missing["request"]!=earth["request"] and missing["answer"]==earth["answer"]
    assert panel["files"]["earth-missing/answer.png"]==panel["files"]["earth/answer.png"]
    for k in ("water","earth-missing","earth"):
        for p in ("answer.png","question/image.png"):
            path=k+"/"+p
            x.image("open-inscription/mixed/"+path,panel["files"][path])
    return tables,dict(catalogue=study["better"],mixed=mixed["criteria"],verified=located["gates"])


def drawn_subject(x):
    base="visual-anchor/"
    b=x.load(base+"browser.json")
    report=x.load(base+"result.json")
    assert b["score"]==x.pins[base+"result.json"]
    assert report["freeze"]==x.pins[base+"freeze.json"]
    assert report["accepted"]
    rows=[]
    for key,label in [("clean","Inserted"),("damaged","Degraded"),("modern","Printed")]:
        v=report["metrics"][key]["both"]
        assert v["pairs"]==128 and v["questions"]==256
        stats=v["counts"]
        cells=[stats[method][k] for k in ("correct_title","complete","both") for method in ("local","global")]
        assert cells[3]-cells[2]==v["gains"] and v["losses"]==0
        rows.append(textrow(label,*cells,*[f"{n*100:.1f}" for n in v["interval"]]))
    assert [s["correct"] for s in b["examples"]]==[True,False,True,True]
    original,swap,rev,_=b["examples"]
    i,j,k=original["returned"]
    assert rev["returned"]==[j,i,k]
    assert swap["fields"]==["bronze","oracle","Mandarin"]
    assert all(s["reused"]==s["actual"]["answer"] for s in b["examples"])
    for s in b["examples"][:3]:
        for part in ("source","answer"):
            name=s["name"]+"/"+part+".png"
            x.image(base+"examples/"+name,b["files"][name])
    return rows,dict(conditions=report["gates"],cost=b["cost"],examples=[s["name"] for s in b["examples"]])


def paralleled(x):
    scores=x.load("visual-retention/result.json")
    forms=x.load("visual-retention/form.json")
    data=x.load("visual-input/result.json")
    timing=x.load("visual-replay/result.json")["models"]["predict"]
    io=x.load("visual-input/individual.json")
    assert scores["freeze"]==x.pins["visual-retention/freeze.json"]
    assert io["retention"]==forms["original"]==x.pins["visual-retention/result.json"]
    assert data["transport"] and not any(scores["retained"].values())
    rows=[]
    for name,title in [("untouched","Original"),("answers","Answers"),("predict","Prediction")]:
        a=[]
        for k in ("arc","mgsm","ifeval"):
            for v in ("typed","picture"):
                y=scores["cohorts"][k]["metrics"][name][v]
                assert y["hit"]==data["transferred"][name][k][v]["correct"]
                a.append(y["hit"])
        rows.append(textrow(title,*a))
    assert data["interventions"]["paired"]==2
    assert data["projection"]["picture"]["same_ink"]==1483
    assert data["projection"]["text"]["exact_prompt"]==1484
    assert timing["eligible"] and timing["matched"]
    inks=[]
    for row in io["edits"]:
        if row["pair"]<2: continue
        name="visual-input/examples/"+row["name"]+"/"
        assert x.pins[name+"reply.json"]==row["record"]
        receipt=x.load(name+"reply.json")
        for im in ("answer.png","question.png"):
            x.image(name+im,receipt["files"][im])
        inks.append(receipt["text"])
    assert inks==["周日","周日","杭州","苏州"]
    return rows,dict(answers=inks,forms=forms["task"],times=[timing[v]["median_s"] for v in ("ordinary","replay")],
                     sample=data["individual"],attribution=data["interventions"]["changed"])


def page_lettering(x):
    base="visual-typesetting/"
    r=x.load(base+"result.json")
    b=x.load(base+"browser.json")
    cap=x.load("paired-ink/result.json")
    assert r["freeze"]==x.pins[base+"freeze.json"]
    assert cap["freeze"]==x.pins["paired-ink/freeze.json"]
    assert not r["accepted"] and not cap["accepted"]
    assert x.load(base+"sources.json")["fit"]["groups"]==dict(sign=1536,word=1536)
    assert b["decision"]==x.pins[base+"result.json"]
    rows=[]
    for key,label in [("sign","Chinese"),("word","English")]:
        d=r["pools"][key]
        for arm,name in [("split","Split"),("repetition","Repeat"),("omission","Omit")]:
            sets=[d[field][arm] for field in ("actual","supplied","rotated")]
            assert all(k["pairs"]==128 for k in sets) and d["absent"][arm]["requests"]==256
            rows.append(textrow(label,name,*[k["paired"] for k in sets],sets[1]["false_stop"],d["absent"][arm]["stopped"]))
    assert [v["name"] for v in b["rows"][:3]]==["water","water-back","tree"]
    assert b["rows"][0]["marks"]==0
    assert b["rows"][1]["fields"]==["seal","typed","oracle"]
    for d in b["rows"][:3]:
        name=d["name"]
        for part in (["question/image.png","answer.png"] if d["marks"] else ["question/image.png"]):
            f=name+"/"+part
            x.image(base+"examples/"+f,b["files"][f])
    mixed=cap["current"]["mixed_pairs"]["all"]
    assert [mixed[k] for k in ("paired","shift","n")]==[326,21,512]
    return rows,dict(qualification=r["conditions"],captions=cap["paired"],raw=r["coverage"])


def answer_target(x):
    p="reading-ahead/"
    r=x.load(p+"result.json")
    assert x.load(p+"recount.json")["maximum"]<1e-12
    assert x.load(p+"teacher.json")["trial"]["forecast"]["causal"]["forecast_delta"]==0
    assert x.load(p+"forecast.json")["initial"]==x.load(p+"small.json")["initial"]
    assert x.load(p+"freeze.json")["replay"]["small"]["requests"]==3271
    log=x.verify(p+"forecast.jsonl.gz",x.pins[p+"forecast.jsonl.gz"])
    assert len(log)==2048 and sum(v["positive"] for v in log)==15624
    assert sum(v["above_quarter"] for v in log)==9737
    out=[]
    for key,label in [("answers","Writing, rank 32"),("predict","Prompt, rank 32"),("small","Writing, rank 8"),("forecast","Forecast, rank 8")]:
        def item(name):return r["metrics"][name]["metrics"][key]["photograph"]
        out.append(textrow(label,*(item(t)["both"] for t in ("reading/en","reading/zh","reading","book")),
                           *(f'{item("wmt22/"+k)["score"]:.4f}' for k in ("en-zh","zh-en"))))
    assert not r["decision"]["auxiliary"]["passed"] and not r["decision"]["forecast_retention"]["passed"]
    return out,dict(criteria=r["decision"],transition=r["metrics"]["reading"]["paired"]["forecast-small/photograph"])


def card_order(x):
    b="mixed-reading/"
    r=x.load(b+"result.json")
    sc=x.load(b+"recount.json")
    ui=x.load(b+"browser.json")
    assert r["n"]==x.load(b+"sources.json")["total"]["enrolled"]==487
    assert sc["outputs"]==4870 and sc["verified_intervals"]==16
    assert r["freeze"]==x.pins[b+"freeze.json"]
    rows=[]
    for k,label in zip(("compact","large","inline","front","donor"),
                   ("One small image","One large image","Pictures in place","Pictures first","Other pictures")):
        a,f=[r["results"][arm]["metrics"][k] for arm in ("predict","untouched")]
        t=r["results"]["predict"]["speed"][k]
        for arm,m in zip(("predict","untouched"),(a,f)):
            assert sc["scores"][arm+"/"+k]["exact"]==m["exact"]
        rows.append(textrow(label,a["format"],a["exact"],f["format"],f["exact"],
                    f'{t["positions"]:,}',f'{1000*t["elapsed"]["wall_s"]["median"]:.1f}'))
    for i in range(2):
        path=f"equisymbol/sight_ui/examples/train-page-{i}.png"
        x.image("../../"+path,ui["bindings"][path])
    for label,d in ui["examples"].items():
        assert d["same_api"] and d["view"]["route"]=="inline"
        if label.endswith("-notes"): assert d["same_packet"]
        if label!="zh-reversed":
            x.image(b+"examples/"+label+"-answer.png",ui["archive"]["public/"+label+"/answer.png"])
    assert ui["archive"]["public/zh-notes/answer.png"]==ui["archive"]["public/zh-reversed/answer.png"]
    assert ui["benchmark"]["queries"]==ui["benchmark"]["match"]==17
    return rows,dict(comparison=r["results"]["predict"]["paired"],checks=ui["comparison"])



def caption_orders(x):
    p="illustrated-order/"
    r=x.load(p+"result.json")
    assert r["freeze"]==x.pins[p+"freeze.json"]
    old=x.load("script-history/result.json")["groups"]["new"]["counts"]
    assert [old[key]["views"]["actual"]["paired"] for key in ("original","whole","remove")]==[0,4,2]
    m=r["panels"]["fresh"]["methods"]
    rows=[]
    for view,side in (("actual","Photograph"),("clear","Page")):
        records=[("previous","Earlier"),("reordered","Reorder"),("selected","Reselect")]
        if view=="actual":
            records.extend([("cpu","Automatic"),("explicit","Task given")])
        for k,name in records:
            a=m[k][view]
            en,zh=[a["language"][j] for j in ("en","zh")]
            assert en+zh==a["pair"]
            rows.append(textrow(side,name,a["bag"],a["ok"],en,zh,en+zh))
        assert m["previous"][view]["bag"]==m["reordered"][view]["bag"]
    assert m["selected"]["blind"]["pair"]==0 and m["selected"]["clear"]["bag"]==512
    assert not r["decision"]["passed"]
    assert [[r["panels"][j]["methods"][k]["actual"]["pair"] for k in ("book","automatic")] for j in ("word","sign")]==[[162,136],[134,125]]
    return rows,dict(decision=r["decision"],family_draws=r["draws"])


def book_fields(x):
    g=x.load("consultation/result.json")
    ch=x.load("consultation/recount.json")
    s="visual-evidence-selection/"
    r=x.load(s+"result.json")
    check=x.load(s+"recount.json")
    assert r["freeze"]==x.pins[s+"freeze.json"]
    assert check["source"]==x.pins[s+"result.json"]
    f,c=r["field"],r["count"]
    assert g["passed"] and not f["passes"] and not c["passes"]
    assert ch["individual"]["opened"]==f["arms"]["full"]["correct"]==356
    assert check["transitions"]["field"]["isolated"]["lost"]==43
    arms=("alone","opened","supplied","exchanged")
    for j in arms:
        for k,n in (("both","paired"),("correct","individual")):
            assert sum(d["counts"][j][k] for d in g["groups"].values())==ch[n][j]
    rows=[]
    for i,a in (("sign","Character"),("word","Word")):
        for v,b in (("typed","Typed"),("picture","Pictured")):
            d=g["groups"][i+"-"+v]
            assert d["entries"]==64
            rows.append(textrow(a,b,*[d["counts"][j]["both"] for j in arms]))
    for m in (c,f):
        d=m["comparisons"]["full"]["observations"]
        assert d["gains"]-d["losses"]==m["arms"]["focus"]["correct"]-m["arms"]["full"]["correct"]
    return rows,dict(full=ch["individual"],facts=f["comparisons"],counts=c["comparisons"])


def short_long(x):
    b="parallel-reading/"
    r=x.load(b+"result.json")
    v=x.load(b+"recount.json")
    assert r["freeze"]==x.pins[b+"freeze.json"] and v["score"]==x.pins[b+"result.json"]
    assert not r["decision"]["eligible"]
    items=[]
    for j,kind in (("book","Science"),("math","Arithmetic"),("original","Originals"),("noise","Variants")):
        d=r["primary"]["collections"][j]["all"]
        assert v["primary"][j]["n"]==d["n"]
        for name,arm in (("Initial","predict"),("Ordinary","regular"),("Penalty","fork")):
            g=d["joint"][arm]
            assert v["primary"][j]["exact"][arm]==g["exact"]
            assert r["primary"]["distraction"]["per_arm"][arm]["all_seven"]==0
            items.append(textrow(kind,name,d["n"],g["loose"],g["format"],g["exact"]))
    return items,dict(decision=r["decision"],checks=r["retention"]["checks"])


def surprises(x):
    p="predictable-marks/"
    r=x.load(p+"result.json")
    f=x.load(p+"fit.json")
    v=x.load(p+"recount.json")
    assert f["features"]==x.pins[p+"features.json"]
    assert r["freeze"]==x.pins[p+"freeze.json"] and v["result"]==x.pins[p+"result.json"]
    for key,d in r["panels"].items():
        assert v["panels"][key]["rows"]==d["n"]*6
        assert v["panels"][key]["groups"]==d["groups"]
        assert d["costs"]["grid"]["kept"]==d["costs"]["linear"]["kept"]==d["costs"]["predict"]["kept"]
        for a,cc in d["comparisons"]["exact"].items():
            for b,t in cc.items():
                assert t["gain"]-t["loss"]==d["grades"][a]["exact"]-d["grades"][b]["exact"]
    assert not r["decision"]["replay"]
    ca,mi=(r["panels"][q] for q in ("charts","mixed"))
    rows=[]
    for k,n in (("full","Full"),("grid","Grid"),("linear","Interpolation"),("predict","Learned"),("small","Resized"),("displaced","Exchanged")):
        def ms(d):
            return "%.2f"%(d["costs"][k]["times"]["model_s"]["median"]*1000)
        rows.append(textrow(n,ca["grades"][k]["exact"],ca["grades"][k]["relaxed"],mi["grades"][k]["exact"],ms(ca),ms(mi)))
    return rows,dict(decision=r["decision"],evaluation=f["evaluation"]["total"])


def destinations(x):
    p="linked-pages/"
    r=x.load(p+"result.json")
    m=x.load(p+"margins.json")
    s=x.load(p+"individual-score.json")
    archive=x.load(p+"records/freeze.json")
    one=x.load(p+"individual.json")
    assert r["freeze"]==archive["original_sha256"]==one["source"]
    assert m["bindings"]["evidence/stream-v1/"+p+"result.json"]==x.pins[p+"result.json"]
    assert s["weights"]==r["weights"]==one["weights"]
    assert s["candidate"]==one["selection"]==r["decision"]["scope_limited"]=="regular"
    assert all(all(k.values()) for k in s["browser"].values())
    assert s["eligible_for_two_pages"] and not r["decision"]["additional_prediction"]
    rows=[]
    for key,title in (("predict","Starting"),("regular","Answer"),("fork","Answer + contrast")):
        if key!="predict":
            a=x.load(p+"records/"+key+".json")
            assert a["weights"]==r["weights"][key] and a["parameters"]==6225920
            assert (a["totals"]["new"]["steps"],a["totals"]["rehearsal"]["steps"])==(1024,1024)
            assert a["coefficient"]==(.12 if key=="fork" else 0)
            assert min(r["retention"]["checks"][key]["delta"].values())>=-.02
        dev,test=[r["results"][t+"/pair"]["arms"][key] for t in ("validation","test")]
        for z,d in (("validation",dev),("test",test)):
            assert d["calls"]==400==sum(d["length"].values())==sum(d["stops"].values())
            assert d["exact"]==sum(d["presentations"])
            assert d["complete_groups"]==sum(r["results"][z+"/pair/"+u]["arms"][key]["complete_groups"] for u in ("en","zh"))
            if key!="fork":
                j=s["results"][z]["arms"][key]
                assert j["complete_groups"]==sum(j["languages"].values())
                assert s["results"][z]["paired"]["lower"]>0
            if key!="predict":
                assert r["results"][z+"/pair"]["primary"][key+"-predict"]["lower"]>0
        e=m["arms"]["test"][key]
        assert e["first_four"]==e["lost_later"]+e["complete"] and e["n"]==76
        rows.append(textrow(title,dev["complete_groups"],test["complete_groups"],test["all_in_family"],test["valid_lines"],test["exact"],e["first_four"],e["complete"]))
    return rows,dict(eligibility=r["decision"],one=s["results"],travel=s["browser"])


def relay(x):
    j=x.load("public-reader/result.json")
    assert j["complete"]==13 and j["answer_as_page"] and j["same_typed"] and j["fit_for_use"]
    h=j["browser"]["about"]
    assert (h["components"]["backbone"],h["components"]["line_reader"])==(2127532032,4044182)
    c=j["browser"]["cases"]
    assert c["again"]["text"]=="7:00"
    for f in ("answer.png","answer.eqg","decisions.eqg"):
        assert len({c[k]["files"][f] for k in ("typed","glyph","tokens")})==1
    z=x.load("continuous-ink/browser.json")
    a=x.load("continuous-ink/result.json")
    assert z["passed"] and a["passed"] and z["check"]["matched"]
    pairs=list(z["check"]["turns"].values())
    assert all(t["equal"]==t["total"] for t in pairs) and sum(t["total"] for t in pairs)==29
    assert sum(i["comparisons"] for i in a["arms"].values())==742359296
    rows=[]
    for key,title in (("untouched","Original"),("predict","Prediction")):
        q=a["arms"][key]
        assert q["identical"]==q["comparisons"] and q["equal_runs"]==416 and q["max_abs"]==0
        p,r=(q["summary"][k] for k in ("segmented","continuous"))
        assert p["decisions"]==r["decisions"] and p["passes"]==r["passes"]==4
        rows.append(textrow(title,int(p["decisions"]),*[f'{v:.3f}' for v in (p["median_s"],r["median_s"],p["whole_panel_j"]/1000,r["whole_panel_j"]/1000)],q["timing"]["panels_to_recover"]))
    return rows,dict(browser=z["check"],application=h,complete=j["complete"])


def visual_answers(x):
    replay=x.load("live-layer/result.json")
    from statistics import median
    assert replay["passed"] and replay["parity"]==dict(n=1260,decisions=9269,scalars=4829357,changed=[],equal_file=True,passed=True)
    timings=replay["timing"]["runs"]
    for key,seconds,kj in [("ordinary",20.40,4.33),("live",16.11,3.85)]:
        runs=timings[key]
        assert len(runs)==4 and all((r["n"],r["decisions"])==(128,811) for r in runs)
        assert round(median(r["seconds"] for r in runs),2)==seconds
        assert round(median(r["joules"] for r in runs)*.001,2)==kj
    assert len({r["sha256"] for items in timings.values() for r in items})==1
    b="follow-ink/"
    t=x.load(b+"browser.json")
    assert t["passed"] and t["edition"]=="write" and len(t["rows"])==11
    for k,v in t["files"].items():
        assert digest(x.pool/b/"examples"/k)==v
    assert [t["rows"]["printed-"+str(i)]["text"] for i in range(2)]==["54","71"]
    for key in ("tokens","glyphs"):
        assert t["rows"][key]["files"]["answer.eqg"]==t["rows"]["printed-1"]["files"]["answer.eqg"]
    r=x.load(b+"result.json")
    j=x.load(b+"individual-result.json")
    src=x.load(b+"individual.json")
    check=x.load(b+"verification.json")
    s=x.load(b+"sight.json")
    assert r["decision"]["eligible"]==j["released"]=="write" and not r["decision"]["predictive"]
    assert check["single"]["responses"]==2520 and check["batch"]["responses"]==8788
    assert j["passed"] and j["individual"]==x.pins[b+"individual.json"] and all(j["checks"].values())
    details=x.verify(b+"individual.jsonl.gz",j["rows"])
    assert len(details)==420
    table=[]
    for code,lang in (("en","English"),("zh","Chinese")):
        group=[d for d in details if d["lang"]==code]
        n=len(group)//2
        for tag,name in (("write","Write"),("follow","Follow")):
            m=r["languages"][code][tag]
            first=m["photo"]["attention"]["first"]
            assert s["by_language"][code]["photo"]["disjoint"][tag]["total"]["hits"]==first["hit"]
            assert first["n"]==2*n
            table.append(textrow(lang,name,n,first["hit"],m["photo"]["exact"],m["photo"]["both"],m["exchange"]["primary"]))
        for tag in ("public","write"):
            t=j["languages"][code][tag]
            hits={v:[int(d["answers"][tag][v]["exact"]) for d in group] for v in ("photo","typed","exchanged")}
            assert all(sum(hits[v])==t[v]["exact"] for v in hits)
            assert t["primary"]==sum(sum(hits["photo"][i:i+2])==2 and not sum(hits["exchanged"][i:i+2]) for i in range(0,len(group),2))
    assert [src["runs"][a]["decisions"] for a in ("public","write")]==[71468,9269]
    return table,dict(mean=j["mean"],photos=check["single"]["languages"],batched=r["contrasts"]["mean"],cost=src["runs"])



def copy_accuracy(x):
    b="asked-to-copy/"
    a=x.load(b+"result.json")
    verify=x.load(b+"verification.json")
    assert verify["result"]==x.pins[b+"result.json"] and verify["questions"]==202
    records=x.verify(b+"rows.jsonl.gz",a["rows"])
    assert len(records)==101 and len({r["key"] for r in records})==101
    f="visual-quote/"
    q=x.load(f+"further.json")
    assert q["decision"]["selected"]=="place" and a['quoted']==x.pins[f+"further.json"]
    windows={j["key"]:j for j in x.verify(f+"further.jsonl.gz",q["rows"]) if j["view"]=="photo"}
    for r in records:
        news=windows[r["key"]]
        correct=news["methods"]["place"]["ok"]
        assert r["lang"]==news["lang"] and r["quotation"]=="place" and r["region_pair"]==correct
        assert r["joint"]==(correct and r["conditions"]["write"]["ok"])
    section=a["by_language"]["en"]
    en=[r for r in records if r["lang"]=="en"]
    assert len(en)==section["n"]==86
    assert sum(r["joint"] for r in en)==section["joint"]==21
    table=[]
    for mode,title,how in (("base","Original","Ordinary"),("write","Write","Ordinary"),
                        ("base_short","Original","Short span"),("write_short","Write","Short span")):
        j=section["arms"][mode]
        cases=[r["conditions"][mode] for r in en]
        for s in ("photo","exchanged"):
            responses=[u for k in cases for u in k[s]]
            assert len(responses)==172
            assert all(j[s][t]==sum(z[t] for z in responses) for t in ("exact","contains","valid","literal","decisions"))
        for r in cases:
            assert r["both"]==all(z["exact"] for z in r["photo"])
            assert r["ok"]==(r["both"] and not any(z["exact"] for z in r["exchanged"]))
        assert j["ok"]==sum(z["ok"] for z in cases)
        p=j["photo"]
        table.append(textrow(title,how,p["exact"],p["contains"],p["valid"],j["both"],j["exchanged"]["exact"],j["ok"]))
    assert section["contrasts"]["matched_short"]["histogram"]=={"0":60,"1":26}
    assert q["by_language"]["en"]["photo"]["methods"]["place"]["success"]==section["quotation"]==39
    return table,dict(article=section["contrasts"],joint=section["joint"],visual=q["by_language"]["en"]["photo"])



def print_views(x):
    b="print-reading/"
    use=lambda k:x.load(b+k+".json")
    result=use("result")
    wording=use("wording")
    score=use("format")
    fit=use("fit")
    lock=use("freeze-held")
    assert fit["stored"]==1747 and fit["weight_bytes"]==17334
    assert use("decision")["fit"]==score["fit"]==x.pins[b+"fit.json"]
    assert score["scores"]==result["scores"] and score["primary"]==wording["main"]==x.pins[b+"result.json"]
    assert wording["freeze"]==result["freeze"]==x.pins[b+"freeze-held.json"]
    assert wording["images"]==1536 and result["decision"]["learning"]
    views=("photo","marks","together","choice","typed")
    rows=[]
    for field,title in (("hit","Strict"),("loose","Relaxed")):
        totals=Counter()
        for g,name in (("en","English"),("zh","Chinese"),("science","Science")):
            case=result["primary"][g]
            table=score["groups"][g][field]
            both={m:table["scores"][m]["both"] for m in views}
            q=table["contrast"]
            assert q["n"]==256 and q["gains"]-q["losses"]==both["choice"]-both["photo"]==256*q["mean"]
            if field=="hit":
                assert case["joint"]["exact"]==both==wording["groups"][g]["both"]
                assert q==case["joint"]["paired"]["choice-photo"]
            for m,a in table["scores"].items():
                assert 2*a["both"]+a["changes"]==a["plain"]+a["second"]
                assert a["both"]+a["changes"]+a["neither"]==q["n"]
                for v in ("plain","second"):
                    assert case[v]["metrics"][m][field]==a[v]
            totals.update(both)
            totals["by_collection_from_fit"]+=both[score["groups"][g]["by_collection_from_fit"]]
            rows.append(textrow(title,name,*(both[k] for k in views),q["gains"],q["losses"],interval(q["ci95"])))
        assert dict(totals)==score["totals"][field]
    timing={}
    for v in ("photo","marks","together","typed"):
        f="answers/held/"+v
        data=use(f)
        assert lock["outputs"][v]==x.pins[b+f+".json"]
        assert data["n"]==lock["checks"][v]["n"]==(2251 if v=="typed" else 3019)
        timing[v]=[data["sums"]["prefix"],data["sums"]["decisions"],data["wall_s"]]
    return rows,dict(totals=score["totals"],cost=timing,macro=result["choice_gain"])


def direction_choices(x):
    root="reading-intention/"
    get=lambda key:x.load(root+key+".json")
    r=get("result")
    b=get("browser")
    assert get("prepared")["overlap"]==dict(images=0,normalized=0)
    for name,k,field in [("browser","result","result"),("result","freeze","freeze"),("freeze","routing","routing"),("routing","fit","fit"),("fit","projection","projection"),("projection","prepared","prepared"),("recount","browser","browser"),("single","browser","browser")]:
        assert get(name)[field]==x.pins[root+k+".json"]
    assert get("single")["matched"] and b["approved"] and b["chosen"]=="explicit"
    a=r["positive"]["fresh"]
    rows=[]
    for k,label in (("convolution","Convolution"),("photo","Action"),("meaning","Action and prediction")):
        ops=a["readers"][k]["operations"]
        original=ops["explicit"]["clear"]
        assert all(ops["explicit"][v]["pairs"]==original["pairs"] for v in ("move","shorter"))
        assert ops["explicit"]["blind"]["total"]==0
        wrong=[r["negative"][s]["diverted"][k] for s in ("ordinary","sign")]
        rows.append(textrow(label,*[original["pairs"][l] for l in ("en","zh")],original["joint"],*wrong))
    assert [r["criteria"][q]["candidate"] for q in ("auto","explicit")]==[None,"photo"]
    inc=a["deltas"]["explicit"]["photo-convolution"]
    assert (inc["gains"],inc["losses"])==(49,25)
    assert inc["ci"][0]>0 and inc["wording"]["ci"][0]<0
    assert a["families"]==128 and b["operations"]["explicit"]["pairs"]==11
    return rows,dict(gain=inc["delta"],characters=inc["ci"],phrases=inc["wording"]["ci"],tests=get("recount")["intervals"])


def writing_positions(x):
    root="written-evidence/"
    result=x.load(root+"partitions.json")
    pages=x.verify(root+"partitions.jsonl.gz",result["rows"])
    assert len(pages)==3472 and x.load(root+"proof.json")["count"]==15
    assert [r["index"] for r in pages]==list(range(3472))
    graph=[]
    for key,desc in (("en","English"),("zh","Chinese"),("all","Together")):
        rows=[s for s in pages if key in ("all",s["lang"])]
        official=result["summary"][key]
        assert len(rows)==official["pages"]
        assert max(r["max_drift"] for r in rows)<1e-8
        assert max(r["correction"] for r in rows)<5e-6
        for f in ("content","unique","repeated","repeated_questions"):
            assert sum(r[f] for r in rows)==official[f]
        costs=[]
        for index in range(4):
            mean=[sum(r["costs"][index][j] for r in rows)/len(rows) for j in range(2)]
            assert all(abs(u-v)<1e-12 for u,v in zip(mean,official["costs"][index]))
            costs.append(sum(mean))
        drops=[(p-q)/costs[0] for p,q in zip(costs,costs[1:])]
        assert all(abs(u-v)<1e-12 for u,v in zip(drops,official["joint_share"]))
        graph.append(textrow(desc,len(rows),official["content"],*(f"{100*s:.2f}" for s in drops)))
    return graph,result["summary"]["all"]


def deskcounts(x):
    b="reader-access/"
    a=x.load(b+"page.json")
    p=x.load(b+"public.json")
    sparse=x.load(b+"checkout.json")
    package=x.load(b+"standalone.json")
    assert package["commit"]==sparse["commit"]
    assert sparse["files"]==len(package["files"])==362
    assert sparse["bytes"]==37008729 and package["installed"]["bytes"]==4266647442
    assert a["about"]["parameters"]==2134181270
    resolution=x.load(b+"resolution.json")
    assert resolution["passed"] and resolution["counts"]["source_marks"]==76906
    assert sum(r["n"] for r in resolution["by_role"].values())==168
    refs=["37","12","东门","南门"]
    rows=[]
    for edition,t in (("Public",p),("Page update",a)):
        alltests=[]
        for mode in ("typed","pictured"):
            trials=[t["library"][f"{i}-{mode}"] for i in range(4)]
            for r,target in zip(trials,refs,strict=True):
                assert r["exact"]==(r["complete"] and r["text"]==target)
                if r["complete"]:
                    assert target in r["text"]
            alltests.append(trials)
        n=[sum(r["exact"] for r in v) for v in alltests]
        done=sum(r["complete"] for v in alltests for r in v)
        assert (n,done)==(([0,0],7) if t is p else ([1,4],8))
        rows.append(textrow(edition,*n,done,sum(n)))
        assert len(t["browser"]["rows"])==5 and t["browser"]["actual_regions"]
        first=t["library"]["0-typed"]
        for kind in ("partner","native","marks"):
            r=t["library"][kind]
            assert (r["stop"],r["text"])==(first["stop"],first["text"])
    for i in range(4):
        for v,k in (("pictured","answer"),("typed","answer"),("typed","page")):
            f=f"{i}-{v}/{k}.png"
            if k=="page":
                assert a["samples"][f]==a["samples"][f"{i}-pictured/page.png"]
            x.image(b+"examples/page/"+f,a["samples"][f])
        q=f"{i}-pictured/question.png"
        assert a["samples"][q]==a["samples"][f"{(i//2)*2}-pictured/question.png"]
        if i%2==0:x.image(b+"examples/page/"+q,a["samples"][q])
    return rows,dict(about=a["about"],examples=8,source_crops=resolution["counts"]["source_marks"])


def branchcounts(x):
    b="independent-reading/"
    r=x.load(b+"result.json")
    data=x.verify(b+"comparisons.jsonl.gz",r["files"])
    assert r["application"]==x.pins["reader-access/page.json"]
    assert r["decision"]["recommend"]==dict(plane=True,split=False)
    assert len(data)==2520 and r["check"]["articles"]==dict(en=128,zh=82)
    checks={}
    table=[]
    for k,label in (("fresh","Fresh"),("plane","Prepared"),("split","Prefix")):
        n=v=w=1260
        if k!="fresh":
            group=[a for a in data if a["method"]==k]
            assert sorted(a["index"] for a in group)==list(range(1260))
            n=sum(not a["fields"] for a in group)
            v=sum("visible" not in a["fields"] for a in group)
            w=sum(a["same_map"] for a in group)
            z=r["check"][k]
            assert (n,v,w)==(z["identical"],1260-z["fields"].get("visible",0),z["same_map"])
            assert sum(a["different_best"] for a in group)==z["different_best"]
            assert max(a["max_drift"] for a in group)==z["max_drift"]
        runs=r["timing"]["runs"][k]
        assert len(runs)==4 and {a["n"] for a in runs}=={128}
        assert len({a["sha256"] for a in runs})==1
        values={f:median(a[f] for a in runs) for f in ("seconds","joules","through_first_s","remaining_s")}
        assert all(r["timing"]["summary"][k][t]==j for t,j in values.items())
        table.append(textrow(label,*(f"{values[t]:.2f}" for t in ("through_first_s","remaining_s","seconds")),
                   round(values["joules"]),n,v,w))
        checks[k]=dict(complete=n,visible=v,maps=w,**values)
    return table,checks


def xprint(x):
    b="print-transfer/"
    a=x.load(b+"answers.json")
    r=x.load(b+"result.json")
    v=x.load(b+"recount.json")
    assert r["source"]==x.pins[b+"answers.json"] and a["calls"]==1536
    for k in ("answers","result"):
        assert v["bindings"]["evidence/stream-v1/"+b+k+".json"]==x.pins[b+k+".json"]
    assert a["source"]==x.pins["print-reading/decision.json"]
    rows=[]
    counts={}
    for g,l in (("en","GSM8K"),("zh","Ape210K"),("science","ARC Easy")):
        t=v["groups"][g]
        for name in ("strict","relaxed"):
            w=t[name]
            early=w["batched"]
            d=w["single"]
            matrix=w["joint"]
            assert sum(map(sum,matrix))==w["n"]==128
            for state,m in ((early,matrix),(d,list(zip(*matrix)))):
                assert sum(m[2])==state["gained"] and sum(m[0])==state["lost"]
                assert (state["choice"]-state["photo"])==state["gained"]-state["lost"]==state["delta"]*128
            assert d["delta"]-early["delta"]==w["change"]
            z=r["groups"][g]
            if name=="strict":
                assert z["stable"]==z["repeat"]==t["repeated"]
                assert d["ci"]==z["interval"] and z["difference"]==d["delta"]
                assert all(z["modes"][k]["both"]==d[k] and z["modes"][k]["images"]==256 for k in ("choice","photo"))
            def pp(p):
                return ("$%.1f$"%(p*100))
            rows.append(textrow(l if name=="strict" else "",name.title(),early["photo"],early["choice"],d["photo"],d["choice"],d["gained"],d["lost"]," to ".join(map(pp,d["ci"]))))
        counts[g]=t
    return rows,counts


def cameradevice(x):
    b="reading-speed/"
    r=x.load(b+"result.json")
    assert r["trial"]==x.pins[b+"trial.json"] and r["source"]==x.pins["print-transfer/answers.json"]
    check=x.load(b+"audit.json")
    assert check["matching_independent_calls"]==dict(cpu=72,cuda=72)
    assert check["reference"]==r["source"] and check["source"]==x.pins[b+"result.json"]
    z=r["summary"]
    assert z["all"]["positions"]==dict(cpu=210768,cuda=210768)
    rows=[]
    for k,n,l in (("en",256,"GSM8K"),("zh",256,"Ape210K"),("science",256,"ARC Easy"),("scans",84,"Receipts"),("all",852,"All")):
        t=z[k]
        assert n==t["n"] and all(0<=m<=n for m in t["same"].values())
        s=t["seconds"]
        assert t["ratio"]==s["cpu"]/s["cuda"]
        a=t["same"]
        rows.append(textrow(l,n,a["cuts"],a["proposed"],a.get("choice_input","--"),
              f'{s["cpu"]:.2f}',f'{s["cuda"]:.2f}'))
    u=r["timing"]
    assert all(m["calls"]==72 and len(m["seconds"])==3 and median(m["seconds"])==m["median_s"] for m in u.values())
    ok=r["decision"]
    assert ok["faster"]==(z["all"]["ratio"]>1 and u["cpu"]["median_s"]>u["cuda"]["median_s"])
    assert ok["identical_answers"]==all(m["calls"]==m["reproduced"] for m in u.values())
    assert ok["cuts_and_readings"]==all(g["same"][k]>=.99*g["n"] for a,g in z.items() if a!="all" for k in ("cuts","proposed"))
    assert ok["photo"]==(ok["faster"] and ok["identical_answers"] and ok["cuts_and_readings"])
    assert ok["can_reuse_choice"]==(ok["photo"] and z["all"]["same"]["choice_input"]==768)
    return rows,dict(summary=z,timing=u,decision=ok)


def xquote(x):
    k="visible-answer/"
    f=x.load(k+"training.json")
    y=x.load(k+"answers.json")
    a=x.load(k+"result.json")
    r=x.load(k+"recount.json")
    e=x.load(k+"examples/replay.json")
    assert y["calls"]==1344 and y["training"]==x.pins[k+"training.json"]
    assert a["source"]==x.pins[k+"answers.json"] and r["score"]==x.pins[k+"result.json"]
    assert r["delivery"]==a["delivery"] and r["within_five_points"]==a["within_five_points"]
    assert len(e["cases"])==6 and e["cases"][4]["choice"]["text"]=="53" and e["cases"][5]["choice"]["text"]=="47"
    valid={}
    rows=[]
    for mode,tag in (("choice","Choice"),("photo","Photo")):
        for field,name in (("en","GSM8K"),("zh","Ape210K"),("science","ARC Easy")):
            g=r["evaluation"][mode][field]
            h=a["scores"][mode][field]
            b=g["both"]
            assert h["n"]==112 and b["visual"]<=b["occurs"]
            assert all(b[m]==v for m,v in h["both"].items())
            for m,d in g["paired"].items():
                assert d["wins"]-d["losses"]==b["visual"]-b[m]
            valid[mode+field]=dict(available=b["occurs"],selected=b["visual"],comparisons=g["paired"])
            p=" to ".join("$%.1f$"%(i*100) for i in g["paired"]["rule"]["ci"])
            rows.append(textrow(name,tag,*[b[m] for m in ("strict","position","rule","visual","serif","occurs")],p))
    return rows,dict(cases=valid,training=f["fit"],checks=r["audit"])


def xsigns(x):
    k="ink-in-context/"
    def digest(name):
        return x.pins[k+name+".json"]
    def get(name):
        return x.load(k+name+".json")
    a=get("result")
    b=get("distances")
    r=get("recount")
    ex=get("display")
    assert b["primary"]==r["main"]==digest("result")
    assert r["distance"]==digest("distances") and ex["recount"]==digest("recount")
    assert r["intervals"]==150 and r["calls"]==71280 and r["drift"]<1e-15
    assert a["gates"]==dict(reverse=True,transfer=False,place=False,appearance=False)
    assert not a["command"] and not any(b["gates"].values())
    assert get("detector")["parameters"]==122715 and get("fit")["parameters_each"]==262144
    assert get("geometry-proof")["count"]==12
    rows=[]
    out={}
    for s,l in (("two-en","2, English"),("two-zh","2, Chinese"),("four-en","4, English"),("four-zh","4, Chinese"),("four-es","4, Spanish"),("four-de","4, German")):
        v=a["groups"][s]
        z=b["groups"][s]
        assert v["cases"]==z["cases"] and v["units"]==z["articles"]
        h=v["arms"]
        assert h["predict"]["all"]==z["arms"]["predict"]["correct"][0]
        assert v["available"]>=max(j["all"] for j in h.values())
        assert v["plain_count"]==0 and h["predict"]["opaque"]==4*v["cases"]
        ctr=v["comparisons"]["predict-vs-transfer"]
        assert ctr["gain"]-ctr["loss"]==h["predict"]["all"]-h["transfer"]["all"]
        interval=" to ".join("$%.1f$"%(100*t) for t in ctr["bounds"])
        rows.append(textrow(l,v["cases"],v["available"],*[h[j]["all"] for j in ("transfer","place","appearance","predict")],h["predict"]["reverse"],interval))
        out[s]=dict(equal=z["comparisons"]["equi-vs-place"],matched=ctr,available=v["available"])
    return rows,dict(groups=out,figures=ex["index"],arms=b["gates"])


def xstyles(x):
    b="quotation-transfer/"
    def get(n):
        return x.load(b+n+".json")
    def pin(n):
        return x.pins[b+n+".json"]
    s=get("result")
    f=get("freeze")
    r=get("recount")
    a=get("deployment")
    assert s["fit"]==f["fit"]==pin("fit") and s["freeze"]==pin("freeze")
    assert r["result"]==pin("result") and r["paired"]==144 and r["verified"]==1344
    assert a["recount"]==pin("recount") and len(a["first"])==6
    assert all(v["missing"]==1 and v["preserved_unknown"]==7 for k,v in f["cells"].items() if k!="original")
    assert s["draws"]==10000 and s["decision"]["selected"]=="prints"
    assert s["decision"]["transfer"]=={"predict":True,"prints":True} and not s["decision"]["latent"]
    rows=[]
    out={}
    for arm,label in (("choice","Choice"),("photo","Photo")):
        ns=[0,0,0]
        for group,g in (("en","Maths EN"),("zh","Maths ZH"),("science","Science")):
            d=s["counts"][arm][group]["both"]
            v=d["views"]
            t=[v["all_new"][name] for name in ("original","prints","predict")]
            assert max(t)<=d["available"]<=112
            rows.append(textrow(label,g,*[v[view]["prints"] for view in ("original","serif","mono","slanted","mixed")],*t,d["rule"]))
            ns=[n+e for n,e in zip(ns,t)]
        ctr=s["paired"][arm]["all_new"]
        for i,j,name in ((1,0,"prints-original"),(2,1,"predict-prints")):
            c=ctr[name]["balanced"]
            assert ns[i]-ns[j]==c["wins"]-c["losses"] and abs(c["delta"]*336-(ns[i]-ns[j]))<1e-9
        out[arm]=dict(whole=ns,intervals=ctr)
    assert out["choice"]["whole"]==[120,184,170] and out["photo"]["whole"]==[111,138,129]
    get("fit")
    return rows,out


def xreask(x):
    t=x.load("sightline/desk.json")
    assert not t["errors"] and t["calls"]==t["fresh_equal"]==11 and t["calendar_matches"] and t["uploads_roundtrip"]
    assert t["model"]["parameters"]==sum(t["model"]["components"].values())==8771167878
    r=t["rows"]
    groups={"ice":"Ice","translate":"Follow-up in Chinese","reuse":"Open first reply","wood":"Character in print","alphabet":"Character by address","calendar":"Rescheduled event","eight":"Resistance","three":"Edited resistance","table":"Subtract two counts","signs":"Follow-up count","restored":"Reopened document"}
    assert r.keys()==groups.keys()
    rows=[]
    for j,label in groups.items():
        q=r[j]
        a=q["answer"]
        u=q["timing"]
        assert a==q["fresh"]["replay"] and a["valid"] and a["stop"]=="close" and q["fresh"]["exact"]
        assert len(a["boundaries"])==len(a["feedback"])==q["marks"]
        assert u["positions"]>=u["reused"]>=0
        rows.append(textrow(label,u["path"].capitalize(),u["positions"],u["reused"],a["size"],q["marks"],f'{u["seconds"]:.2f}',f'{q["fresh"]["seconds"]:.2f}'))
    assert r["eight"]["answer"]["text"]=="B" and r["three"]["answer"]["text"]=="A"
    assert r["wood"]["query"]==r["alphabet"]["query"] and r["eight"]["query"]==r["three"]["query"]
    assert r["signs"]["answer"]["text"]==r["restored"]["answer"]["text"]=="56"
    assert sum(t["marks"] for t in r.values())==320
    return rows,dict(reproduced=len(rows),decisions=320,peak_bytes=t["peak"],board_joules=t["joules"])


def xglance(x):
    def key(root,tag):
        return root+"/"+tag+".json"
    def sha(root,tag):
        return x.pins[key(root,tag)]
    def get(root,tag):
        return x.load(key(root,tag))
    b="reading-field"
    v="optimal-view"
    g="matched-gaze"
    f=get(b,"result")
    h=get(v,"result")
    j=get(g,"result")
    z=get(g,"recount")
    t=get(b,"stability")
    for o in (f,h,j):
        assert (o["questions"],o["images"],o["draws"])==(2801,500,10000)
    assert [o["seed"] for o in (f,h,j)]==[1200410,1200411,1200415]
    assert get(b,"recount")["result"]==sha(b,"result") and h["recount"]==sha(b,"recount")
    assert j["density"]==sha(v,"result")==z["density"]
    assert z["result"]==sha(g,"result") and z["intervals"]==30 and z["raw_scores"]==19607
    assert z["largest_interval_error"]<1e-11
    assert f["offer"]==all(f["passed"][m] for m in ["overview","whole","centre"])
    assert f["mechanism"]==(f["passed"]["after"] and f["passed"]["difference"])
    assert h["offer"]==all(h["variable_minus"][m]["improves"] for m in ["whole","field","full1280"])
    for size in ("2b","8b"):
        q=t["results"][size]
        assert q["verified"]==sha(b,"verified-"+size)==f["verified"][size]
        assert q["coarse"]<=q["overlap"]<=q["count"]==2801
        assert get(b,"verified-"+size)["emit"]==sha(b,"emit-"+size)
        assert get(b,"emit-"+size)["fit"]==sha(b,"fit-"+size)
        fit=get(b,"fit-"+size)
        assert fit["epochs"]==18 and fit["batch"]==64
    rows=[]
    for size in ("2b","8b"):
        for mode in ("overview","whole","centre","after","difference","field"):
            identifier=size+"-"+mode
            if size=="2b" and mode not in ("overview","whole","field"):
                continue
            m=f["arms"][identifier]
            rest=["--"]*4
            if mode!="field":
                s=f["field_minus"][size][mode]
                score=s["anls"]
                assert abs(score["change"]-(f["arms"][size+"-field"]["anls"]-m["anls"]))<1.e-11
                assert score["gain"]+score["loss"]+score["ties"]==2801
                assert s["exact"]["gain"]-s["exact"]["loss"]==f["arms"][size+"-field"]["exact"]-m["exact"]
                rest=[f'{100*score["change"]:+.2f}', "["+", ".join(f"{v*100:+.2f}" for v in score["bounds"])+"]", s["exact"]["gain"],s["exact"]["loss"]]
            rows.append(textrow(size.upper(),mode.capitalize(),f'{100*m["anls"]:.2f}',m["exact"],m["stop"],*rest))
    checks={}
    for name in ("field","variable"):
        info=j["modes"][name]
        assert info["supports_match"]==(info["anls"]["bounds"][0]>0)
        for field,score in info["own"].items():
            assert abs(score-h["arms"][name][field])<1.e-11
        assert abs(info["own"]["anls"]-info["swap"]["anls"]-info["anls"]["delta"])<1.e-11
        checks[name]=info
    for name in ("whole","field"):
        assert abs(h["arms"][name]["anls"]-f["arms"]["8b-"+name]["anls"])<1.e-11
    return rows,dict(assigned=checks,geometry=t["results"],intervals=f["field_minus"],
                     full=h["arms"],comparisons=h["variable_minus"],requests=z["raw_scores"])


def xsize(x):
    h=x.load("optimal-view/result.json")
    m=x.load("matched-gaze/result.json")
    e=x.load("optimal-view/emit.json")
    assert h["verified"]==x.pins["optimal-view/verified.json"]
    assert m["verified"]==x.pins["matched-gaze/verified.json"]
    def score(value):return f'{value*100:.2f}'
    def timing(v):return f'{v:.3f}'
    def ci(v):return "["+", ".join(f"{q*100:+.2f}" for q in v)+"]"
    lines=[]
    for name,label in [("whole","Whole"),("field","Field"),("variable","Variable"),("full1280","Full 1280"),("full2560","Full 2560")]:
        stats=h["arms"][name]
        d=h["variable_minus"].get(name)
        others=["--","--","--","--"]
        if d:
            assert d["exact"]["greater"]-d["exact"]["less"]==h["arms"]["variable"]["exact"]-stats["exact"]
            assert abs(d["anls"]["delta"]-h["arms"]["variable"]["anls"]+stats["anls"])<1.e-12
            others=[f'{100*d["anls"]["delta"]:+.2f}',ci(d["anls"]["bounds"]),d["exact"]["greater"],d["exact"]["less"]]
        if name in ("variable","full1280","full2560"):
            assert abs(stats["busy_s"]-stats["mean_s"]*h["questions"])<.000001
        lines.append(textrow(label,score(stats["anls"]),stats["exact"],stats["stop"],timing(stats["mean_s"]) if "mean_s" in stats else "--",*others))
    return lines,dict(coverage=h["coverage"],timed=h["timing"],uniform=h["uniform_minus_whole"],hardware=e["cost"],passes=h["offer"])


def xmatch(x):
    d=x.load("matched-gaze/result.json")
    assert d["questions"]==2801 and d["images"]==500
    assert sum(int(k)*v for k,v in d["per_image"].items())==2801
    lines=[]
    for name in ("field","variable"):
        r=d["modes"][name]
        for k,label in (("anls","ANLS"),("exact","Exact")):
            s=r[k]
            den=d["questions"] if k=="exact" else 1
            assert abs(s["delta"]-(r["own"][k]-r["swap"][k])/den)<1.e-10
            assert s["wins"]+s["losses"]+s["tied"]==d["questions"]
            assert abs(s["delta"])<=1 and 0<=s["rms_lower"]<=1
            ci="["+", ".join(f"{z*100:+.2f}" for z in s["bounds"])+"]"
            lines.append(textrow(name.capitalize(),label,*[f'{r[m][k]*100/den:.2f}' for m in ("own","swap")],s["wins"],s["losses"],f'{100*s["delta"]:+.2f}',ci,f'{s["rms_lower"]:.4f}'))
    return lines,dict(pages=d["per_image"],assigned=d["modes"])


def xillustrated(x):
    prefix="pictured-catalogue/"
    def get(k):return x.load(prefix+k+".json")
    def pin(k):return x.pins[prefix+k+".json"]
    def check(a,b):
        assert get(a)["bindings"]["evidence/stream-v1/"+prefix+b+".json"]==pin(b)
    for a,b in (("recount","result"),("result","verified"),("verified","answers"),("answers","sources"),("desk","recount")):
        check(a,b)
    source,run,checked,score,validation,desk=map(get,("sources","answers","verified","result","recount","desk"))
    panels=score["panels"]
    assert checked["signals"]==run["files"] and checked["exact_equal"]
    assert source["total"]==validation["matched"]==checked["total"]==run["total"]==4*validation["families"]
    assert validation["intervals"]==72
    assert validation["decision"]==score["decision"]
    rows=[]
    for cohort in ("previous","transfer"):
        a=panels[cohort]
        assert a["families"]==source["panels"][cohort]["families"]
        assert a["questions"]==4*a["families"]
        assert validation[cohort]==a["methods"]["both_clear"]["exact"]["all"]
        compare=a["comparisons"]
        others=[("greedy_clear","Free"),("pooled_clear","Pool"),("crossed_clear","Cross"),("both_clear","Both"),("both_blind","Hidden")]
        if cohort=="previous":
            others.insert(0,("earlier","Earlier"))
            assert a["methods"]["earlier"]["exact"]["all"]==56
        for i,(name,label) in enumerate(others):
            stats=a["methods"][name]
            exact=stats["exact"]
            d=["--"]*3
            if name!="both_clear":
                z=compare[name]["all"]
                q=z["families"]
                assert z["gains"]-z["losses"]==a["methods"]["both_clear"]["exact"]["all"]-exact["all"]
                assert abs(q["mean"]*a["families"]-z["gains"]+z["losses"])<1e-10
                assert a["passes"][name]==(q["interval"][0]>0)
                d=[z["gains"],z["losses"],interval(q["interval"])]
            field=("Reused" if cohort=="previous" else "New") if i==0 else ""
            rows.append(textrow(field,label,stats["name"]["response"],stats["direction"]["response"],exact["response"],exact["en"],exact["zh"],exact["all"],*d))
    return rows,dict(panels=panels,release=score["decision"],signals=checked["signals"],inventory=source["inventory"],desktop={k:v["api"] for k,v in desk["examples"].items()})


def xpredictink(x):
    root="ink-prediction/"
    def get(name):
        return x.load(root+name+".json")
    def pin(name):
        return x.pins[root+name+".json"]
    def check(a,b):
        assert get(a)["bindings"]["evidence/stream-v1/"+root+b+".json"]==pin(b)
    check("rivals","roundoff")
    rp=get("roundoff")["operands"]
    assert rp["stable"]<sum(rp["charge"])<rp["weak"]
    assert 1-rp["t"]<rp["off_target"]
    roster=get("sources")["transfer"]
    assert roster["clean"]==roster["rows"]==5000 and roster["images"]==3166
    assert not any(roster["overlap"].values())
    cache=get("prefix")
    assert cache["rows"]==32768 and cache["parameters"]==12124160 and cache["preflight"]==pin("preflight")
    assert cache["gpu"]["parameters"]==8767123696 and not cache["gpu"]["tied"]
    release=get("sealed")
    assert get("result")["sealed"]==pin("sealed") and get("recount")["result"]==pin("result")
    assert cache["bytes"]==121071476552
    assert len(get("proof")["modules"])==1 and next(iter(get("proof")["modules"].values()))["count"]==17
    names=("original","answer","shuffle","ink")
    labels=("Original","Answer","Shuffle","Ink")
    assert release["emissions"]==[pin("emit-"+k) for k in names]
    assert release["inputs"]==pin("sources")
    assert get("recount")["matched"]==release["cases"]==53084
    assert get("result")["clean"]==get("result")["transfer"]
    assert get("result")["draws"]==10000 and get("result")["seed"]==1200413
    for k,label in zip(names,labels):
        output=get("emit-"+k)
        assert output["arm"]==k and output["sources"]==pin("sources")
        check("sealed","emit-"+k)
        if k=="original":
            assert output["weight_sha256"] is None
            continue
        model=get("fit-"+k)
        assert output["weight_sha256"]==model["weights"]
        assert cache["initial"]==model["initial"] and cache["order"]==model["order"]
        assert model["trainable"]==12124160 and model["prefix"]==pin("prefix")
        assert model["totals"]["steps"]==2048 and model["totals"]["sites"]==589192
        assert sum(model["tasks"].values())==32768
        check("rivals","fit-"+k)
    run=get("result")
    check("result","mmf-order")
    before=get("mmf-order")
    assert before["decision"]==run["decision"] and before["files"]==run["files"]
    changes=run["correction"]["comparison_order"]
    assert sum(sum(x.values()) for x in changes.values())==46
    for k,d in changes.items():
        raw,now=[v["transfer"]["paired"][k] for v in (before,run)]
        assert now["ties"]==raw["ties"]+sum(d.values())
        assert all(abs(raw[a]-now[a])<1e-13 for a in ("mean","lower","upper"))
    scores=run["transfer"]
    assert scores["questions"]==5000 and scores["photos"]==3166
    rows=[]
    for v,label in (("photograph","Image"),("typed","Type")):
        for j,k in enumerate(names):
            item=scores["metrics"][k][v]
            assert sum(item["stops"].values())==5000
            delta=["--"]*4
            if k!="ink":
                q="ink-"+k+"/"+v
                pair=scores["paired"][q]
                assert abs(pair["mean"]-scores["metrics"]["ink"][v]["mean"]+item["mean"])<1.e-11
                assert pair["wins"]+pair["losses"]+pair["ties"]==5000
                if v=="photograph":
                    assert run["decision"]["main"][q]==(pair["lower"]>0)
                elif k!="shuffle":
                    assert run["decision"]["typed"][q]==(pair["lower"]>=-.01)
                delta=[f'{100*pair["mean"]:+.2f}',pair["wins"],pair["losses"],f'[{100*pair["lower"]:+.2f}, {100*pair["upper"]:+.2f}]']
            rows.append(textrow(label if j==0 else "",labels[j],f'{100*item["mean"]:.2f}',item["perfect"],item["usable"],*delta))
    extras={}
    old=x.load("visual-dialogue/result.json")["metrics"]
    check("result","sealed")
    assert get("result")["bindings"]["evidence/stream-v1/visual-dialogue/result.json"]==x.pins["visual-dialogue/result.json"]
    for title in ("reading","book","wmt22/en-zh","wmt22/zh-en","chart/test","science/test"):
        g=run["retention"][title]
        assert run["earlier"][title]==old[title]["metrics"]
        assert old[title]["families"]==g["families"] and old[title]["n"]==g["n"]
        extras[title]=[g["metrics"][k]["photograph"] for k in names]
        if title in ("reading","book","wmt22/en-zh","wmt22/zh-en"):
            delta=g["paired"]["ink-answer/photograph"]["mean"]
            assert run["decision"]["retained"][title]==(delta>=(-.02 if title in ("reading","book") else -.01))
    assert [v["whole"]["mode"] for v in [get("rivals")["arm"][k] for k in names]]==[296,592,602,598]
    assert get("rivals")["arm"]["ink"]["sites"]==36033
    audit=get("rivals")["arm"]
    for k in names:
        assert audit[k]["n"]==2048 and audit[k]["sites"]==audit["ink"]["sites"]
        for item in ("counts","whole"):
            a=audit[k][item]
            assert a["binary"]<=a["aggregate"]<=a["any"]<=a["mode"]
            assert a["last"]<=a["any"] and a["majority"]<=a["mode"]
            assert a["additional"]==a["aggregate"]-a["binary"]
            assert a["above_last"]==a["any"]-a["last"]
    return rows,dict(held=scores,retained=extras,decision=run["decision"],protocol=get("result")["seed"],correction=rp,proof=get("proof")["modules"],audit=audit,seconds={k:get("fit-"+k)["training_s"] for k in names[1:]})


def xfairink(x):
    from fractions import Fraction
    name="fair-ink/"
    def get(k):
        return x.load(name+k+".json")
    a=get("result")
    for tag in ("proof","ten-proof","stationary"):
        f=name+tag+".json"
        assert x.pins[f]==a["bindings"]["evidence/stream-v1/"+f]
    for k,g in (("prior_recount","recount"),("photographic_result","result")):
        assert a[k]==x.pins["ink-prediction/"+g+".json"]
    q=get("example")["affinity_optimum"]
    assert q["shift"] and round(q["q"][0],6)==.330326 and round(q["q"][1],6)==.334837
    check=a["vote_check"]
    assert a["n"]+a["omitted"]==a["input_cases"]==5000
    assert check["histories_over_three_groupings"]==3*a["branching"]
    assert Fraction(check["maximum_marginal_gap_upper"])<Fraction(1,10**10)
    assert check["sqrt_bits"]==80 and a["tolerance"]==1e-8
    rows=[]
    for k,t in [("physical","Physical"),("shuffle","Shuffled"),("flat","Complete")]:
        v=a["methods"][k]
        assert v["changed"]<=a["branching"] and v["split"]<=v["tie"]
        assert v["gap"]<1e-10 and v["power_gap"]<1e-12
        rows.append(textrow(t,v["changed"],v["tie"],v["split"],v["shift"],f'{100*v["weighted_branch_tv"]:.3f}',f'{100*v["max_tv"]:.3f}',f'{1000*v["mean_excess"]:.4f}'))
    return rows,dict(questions=a["n"],branching=a["branching"],votes=check,intervals=a["paired"],methods=a["methods"])


def xchecked(x):
    a=x.load("checked-answers/result.json")
    b=x.load("checked-answers/recount.json")
    assert b["result"]==x.pins["checked-answers/result.json"]
    assert b["questions"]==a["questions"]==5000 and a["photos"]==3166
    for tag,g in [("recount","recount"),("seal","sealed"),("grade","result")]:
        assert a["evidence"][tag]==x.pins["ink-prediction/"+g+".json"]
    assert a["draws"]==10000
    d=a["diagnostics"]
    m=a["metrics"]
    f=a["totals"]
    assert d["full_calls"]==6*5000 and d["calls"]<=d["full_calls"]
    assert d["six_wrong"]==f["unanimous"]["zero"]
    cut=d["removed"]
    assert f["pooled"]["issued"]-f["crossed"]["issued"]==cut["n"]
    assert abs((8*cut["n"]-cut["tenths"])/10000-m["crossed-pooled"]["value"]["mean"])<1e-9
    assert a["recommend"]==b["recommend"]==all(v for k,v in a["gates"].items() if k!="shuffle_crossed")
    assert a["grouping"]==all(a["gates"].values())
    rows=[]
    for k,t in [("photograph_ink","Ink, print"),("typed_original","Original, type"),("photograph","Print vote"),("typed","Type vote"),("pooled","Four anywhere"),("mean_flips","Mixed views"),("shuffle_crossed","Shuffle"),("unanimous","All six"),("crossed","Both views")]:
        met=m[k]
        if k in f:
            tot=f[k]
            assert tot["n"]==5000 and abs((tot["tenths"]/2-4*tot["issued"])/5000-met["value"]["mean"])<1e-10
        v=m.get("crossed-"+k,{}).get("value")
        ci="--" if not v else f'[{v["lower"]:+.3f}, {v["upper"]:+.3f}]'
        rows.append(textrow(t,*[f'{100*met[i]["mean"]:.2f}' for i in ("coverage","answered_credit","answered_zero","credit")],*[f'{met[i]["mean"]:+.3f}' for i in ("value","equal_cost")],ci))
    return rows,dict(recommend=a["recommend"],grouping=a["grouping"],d=d,intervals=m,gates=a["gates"])


def xreadreuse(x):
    a,b="optical-scale/","repeated-quotation/"
    def authenticated(root,n):
        receipt=x.load(root+"result.json")
        check=x.load(root+"recount.json")
        proof=x.load(root+"proof.json")
        assert receipt["bindings"]["proof"]==x.pins[root+"proof.json"] and proof["count"]==n
        assert check["ledger"]==receipt["ledger"] and check["result"]==x.pins[root+"result.json"]
        assert receipt["threads"]==1 and receipt["resource"]["swap_bytes"]==0
        return receipt,check
    f,s=authenticated(a,16)
    g,t=authenticated(b,9)
    demo=x.load(b+"examples.json")
    assert demo["recount"]==x.pins[b+"recount.json"]
    assert demo["questions"]==24 and demo["calls"]==8
    outputs=[ans for e in demo["examples"] for m in ("photo","stream") for ans in e[m]["answers"]]
    assert len(outputs)==24 and sum(aa["identical"] for aa in outputs)==demo["same"]
    assert g["bindings"]["control"]==x.pins[a+"result.json"] and g["bindings"]["recount"]==x.pins[a+"recount.json"]
    assert g["bindings"]["prior_ledger"]==s["ledger"]
    assert g["machine"]==f["machine"] and g["articles"]==s["articles"]==16 and g["images"]==s["images"]==32
    assert f["reader"]["entries"]==31165916 and f["reader"]["columns"]==[28534,128]
    assert s["decision"]==f["decision"] and f["decision"]["passed"]
    assert f["positions"]==23924 and all(v["differences"]==0 for v in f["drift"].values())
    assert set(f["matches"].values())=={64} and s["calls"]==128
    assert g["requests"]==f["timings"]["n"]==64
    assert t["calls"]==192 and t["passed"]==g["passed"] and t["agreement"]==g["agreement"]
    z=[]
    for k,label in (("contract","Average"),("selection","Through selection"),("export","Through export")):
        m=f["timings"][k]
        speed=m["reference"]["seconds"]/m["lift"]["seconds"]
        assert abs(m["ratio"]-speed)<1e-9
        lo,hi=f["intervals"][k]["ratio"]
        z.append(textrow(label,f'{m["reference"]["seconds"]:.2f}',f'{m["lift"]["seconds"]:.2f}',f'{speed:.2f}',f'[{lo:.2f}, {hi:.2f}]'))
    z.append(r"\midrule")
    z.append(textrow(r"Two questions per print","Control (s)","Reduced (s)","Ratio","95\\% limits"))
    for key,label in (("rescaled","Reopen"),("cached","Original cache")):
        for clock,part in (("pair","pair"),("later","second")):
            old=g["seconds"][key][clock]
            new=g["seconds"]["reduced"][clock]
            obs=g["comparisons"][key][clock]
            assert abs(old/new-obs["ratio"])<1e-10
            lo,hi=obs["interval"]
            z.append(textrow(label+", "+part,f"{old:.2f}",f"{new:.2f}",f'{old/new:.2f}',f'[{lo:.2f}, {hi:.2f}]'))
    return z,dict(totals=f["timings"],reader=f["reader"],reused=g["seconds"],ratios=g["comparisons"],scores=t["agreement"],decisions=[f["decision"],g["passed"]],cli=[demo["same"],demo["questions"]])



def xvariants(x):
    prefix="printed-variants/"
    a=x.load(prefix+"result.json")
    y=x.load(prefix+"recount.json")
    before=x.load("checked-answers/result.json")
    assert x.pins[prefix+"result.json"]==y["result"] and y["checked"]==a["n"]==5000
    assert y["groups"]==a["photos"]==3166 and y["intervals"]==15
    assert a["passed"]==y["passed"]==all(a["conditions"].values())
    assert y["max_drift"]<1e-12
    for c in ("result","recount"):
        f="checked-answers/"+c+".json"
        assert a["bindings"]["evidence/stream-v1/"+f]==x.pins[f]
    t=a["totals"]
    assert t["visible"]==before["totals"]["crossed"]
    assert t["typed"]==before["totals"]["typed_original"]
    assert not any(a["increment"][k]["n"] for k in ("text","nfc","edges","spaces"))
    assert a["increment"]["letters"]=={"full":2039,"n":2421,"tenths":22025,"zero":126}
    assert not any(a["conflict"].values())
    rows=[]
    for j,k in enumerate(("typed","visible","letters","original","answer","ink","shuffle","mixed")):
        u=t[k]
        m=a["metrics"][k]
        assert abs(u["tenths"]/(u["issued"]*10)-m["answered_credit"]["mean"])<1e-10
        assert abs(u["zero"]/u["issued"]-m["answered_zero"]["mean"])<1e-10
        assert abs((u["tenths"]/2-4*u["issued"])/5000-m["value"]["mean"])<1e-10
        label=["Typed","Strict","Six","Original twice","Answer twice","Ink twice","Shuffle twice","Mixed"][j]
        labelcost={"visible":"early","letters":"full"}.get(k,k)
        rows.append(textrow(label,a["calls"][labelcost],a["actions"][labelcost],u["issued"],u["zero"],
                            f'{100*m["answered_credit"]["mean"]:.2f}',f'{m["value"]["mean"]:.3f}',f'{m["equal_cost"]["mean"]:.3f}'))
    return rows,dict(increments=a["increment"],comparisons=a["metrics"],actions=a["actions"],decision=a["conditions"])



def xnamed(x):
    a="visible-subject/"
    b="local-illustrations/"
    def get(f):
        return x.load(f+".json")
    def bind(data,tag,f):
        assert data[tag]==x.pins[f+".json"]
    r=get(a+"result")
    s=get(b+"result")
    src=get(a+"sources")
    fit=get(a+"fit")
    assert src["qualified"] and src["pairs"]==r["pairs"]==s["pairs"]>=64
    n=r["pairs"]
    assert r["questions"]==s["total"]==n*8
    assert fit["epochs"]==12 and fit["images"]==12*16384*2 and fit["trainable"]==749355
    bind(get(a+"teaching"),"fit",a+"fit")
    assert [p["input"]["index"] for p in get(a+"teaching")["examples"]]==[0,1]
    for k in ("alphabet","source","companion"):
        bind(fit,k,a+k+("s" if k!="alphabet" else ""))
    bind(get(a+"answers"),"source",a+"sources")
    bind(get(a+"verified"),"answers",a+"answers")
    bind(r,"verification",a+"verified")
    bind(get(a+"recount"),"result",a+"result")
    bind(s,"verdict",a+"recount")
    bind(s,"verified",b+"verified")
    bind(get(b+"recount"),"result",b+"result")
    assert get(b+"recount")["total"]==8*n
    m=s["models"]
    assert m["params"]["joint"]/m["params"]["local"]==m["reduction"]
    assert r["recommendation"]==all(r["criteria"].values())
    assert s["decision"]["local_replacement"]==all(s["decision"]["checks"].values())
    assert r["draws"]==s["draws"]==10000
    rows=[]
    keys=["present_name","present_answers","missing_name","missing_named_decline","missing_illustrations","perfect"]
    k2=["present_names","available","missing_names","declines","false_illustrations","perfect"]
    counts={}
    for arm,title in [("closed","Closed"),("open","Open"),("point","Point"),("previous","Previous"),("joint","Joint"),("deferred","Deferred"),("local","Local")]:
        if arm in r["paired"]["arms"]:
            p=r["paired"]["arms"][arm]
            values=[round(p[k]["rate"]*n*(1 if k=="perfect" else 4)) for k in keys]
        if arm in s["performance"]:
            other=[s["performance"][arm]["all"][k]["count"] for k in k2]
            if arm=="joint":
                assert other==values
            values=other
        counts[arm]=values
        rows.append(textrow(title,*values))
    return rows,dict(scores=counts,alphabet=get(a+"alphabet")["letters"],pairs=n,training=fit["learning_s"],strata=r["strata"],pair_stats=r["paired"],wording=r["wording"],deletion=r["criteria"],recommendation=r["recommendation"],attribution=r["beats_previous"],models=m,performance=s["performance"],controls=s["checks"],criteria=s["decision"],overlap=s["overlap"],times=s["timing"])


def xregions(x):
    def get(n):
        return x.load("answer-region/"+n+".json")
    def bind(o,k,name=None):
        assert o[k]==x.pins["answer-region/"+(name or k)+".json"]
    p,t,f,d,m,r,z=map(get,["source","record","fit","emit","seal","result","recount"])
    for obj,k in ((p,"edition"),(t,"source"),(f,"record"),(d,"fit"),(m,"emit"),(r,"seal"),(z,"result")):
        bind(obj,k)
    assert r["questions"]==p["validation"]["rows"]==d["photos"]==z["photos"]==1131
    assert p["retained"]["rows"]==f["rows"]==t["train"]
    assert p["train"]["rows"]==6494
    assert f["parameters"]["paired"]==2309 and r["seed"]==1200425
    assert m["verified"]["answers"]==3*(1131+256)
    assert m["verified"]["regions"]==18*1131
    assert z["passed"] and z["decision"]==r["decision"]
    assert r["draws"]==10000 and z["interventions"]==256
    assert r["decision"]["passes"]==(all(r["decision"]["joint_test"].values()) and m["overhead_test"])
    minor,numerical=map(get,["questions","first"])
    bind(minor,"recount")
    bind(numerical,"recount")
    assert sum(v["questions"] for v in minor["scores"].values())==1131
    assert numerical["overall"]["totals"]["changed_input"]==m["verified"]["early_change"]==136
    assert numerical["strata"]["same_length"]["totals"]["changed_input"]==0
    late=numerical["overall"]["differences"]["iou_late"]["delta"]
    early=numerical["overall"]["differences"]["iou_early"]["delta"]
    assert abs(late+early-r["paired"]["iou_exchanged"]["delta"])<1e-12
    def pct(y):
        return f"{y*100:.2f}"
    rows=[]
    for name,tag,key in [
        ("Whole photograph","intact","whole"),("Coordinates","intact","position"),
        ("Before","intact","before"),("After","intact","after"),("Independent","intact","independent"),
        ("Interaction removed","intact","cut"),("Paired","intact","paired"),
        ("Paired, changed question","exchanged","paired"),("Paired, typed question","typed","paired")]:
        q=r["areas"][tag][key]
        score=r["answers"][tag]
        gap="---"
        if tag!="intact" or key!="paired":
            change=r["paired"]["iou_"+(tag if tag!="intact" else key)]
            diff=r["areas"]["intact"]["paired"]["iou"]-q["iou"]
            assert abs(diff-change["delta"])<1e-10
            gap=pct(diff)+" ["+pct(change["low"])+", "+pct(change["high"])+"]"
        rows.append(textrow(name,pct(score["mean"]),pct(q["iou"]),pct(q["product"]),q["both"],gap))
    return rows,dict(prompt=minor["scores"],drift=numerical["overall"],trained=f["rows"],weights=f["parameters"],fit=f["training_s"],examples=r["questions"],photos=r["images"],validation=p["validation"],dropped=p["dropped"],measurements=m["verified"],replies=r["answers"],regions=r["areas"],controls=r["paired"],removal=r["removal"],changes=r["changes"],decision=r["decision"],timing=m["timing"])


def xcycle(x):
    def data(n):
        return x.load("temporary-letters/"+n+".json")
    early,e,s,r,z=map(data,("sources.lock","emit","seal","result","recount"))
    for record,key in ((s,"emit"),(r,"seal"),(z,"result")):
        assert record[key]==x.pins["temporary-letters/"+key+".json"]
    assert z["grades"]==r["grades"] and z["totals"]==dict(returns=594*32,intervals=80)
    assert s["counts"]["requests"]+s["counts"].get("unrendered",0)==4752
    assert s["prints"]==e["prints"]==594
    keys="predict transfer single cycle all opposite".split()
    rows=[]
    for source in ("two","four"):
        for channel in ("typed","picture"):
            v=r["groups"][source+"_all"][channel]
            n=v["prints"]
            assert n==(338 if source=="four" else 256)
            correct=v["complete"]
            assert all(0<=correct[k]<=v["ceiling"]<=n for k in keys)
            assert all(abs(q["mean"]-(correct["cycle"]-correct[k])/n)<1e-12 for k,q in v["cycle_minus"].items())
            for record in v["arms"].values():
                assert sum(record[k] for k in ("cells","swapped","other","distractor","missing"))==4*n
            if source=="four":
                gap=v["cycle_minus"]
                test=dict(quote=10*correct["cycle"]>=7*n and min(gap[k]["low"] for k in ("predict","transfer","opposite"))>0,second_read=gap["single"]["low"]>0,comparable=gap["all"]["low"]>-.05)
                assert r["decisions"][channel]==test
            rows.append(textrow(source.capitalize(), "Typed" if channel=="typed" else "Printed", n,v["ceiling"],*[correct[k] for k in keys]))
    assert all(r["joint"][k]==all(v[k] for v in r["decisions"].values()) for k in r["joint"])
    return rows,dict(groups=r["groups"],tests=r["decisions"],joint=r["joint"],times=e["timings"],cost=e["costs"],counts=s["counts"],recount=z["totals"],verification=s["timing_replay"])


def xdesk(x):
    def data(name):
        return x.load("reading-desk/"+name+".json")
    d,v,b=map(data,("run","verification","browser"))
    assert d["pages"]==v["pages"]==32 and v["unique_packets"]==d["unique_packets"]
    counts,t,mem=v["counts"],v["timing"],v["memory"]
    assert counts["emissions"]==5*32+counts["follow_ups"]
    assert counts["checks"]==counts["emissions"]-2*32==mem["resident"]["n"]
    assert counts["checked_bytes"]>=mem["pages"]["min"]*counts["checks"]
    assert counts["shared_live_branches"]==mem["saved_when_active"]["n"]
    assert (counts["identical"]==counts["independent"]==96)==v["independent_parity"]
    assert b["measurements"]["port_closed"]
    ps=b["parcels"]
    totals={}
    for lang in ("en","zh"):
        sections=[ps["rows"][f"parcel-{lang}-{i}"] for i in (0,1)]
        for visual in (True,False):
            a=[[r for r in sec if r["visual"]==visual] for sec in sections]
            assert all(len(row)==2 for row in a)
            assert all(not r["exact"] or (r["complete"] and r["box"]==r["target"] and r["detected"]) for sec in a for r in sec)
            tag=lang+("-print" if visual else "-typed")
            old=ps["summary"][tag]
            totals[tag]=dict(
                exact=sum(r["exact"] for sec in a for r in sec),
                detected=sum(r["detected"] for sec in a for r in sec),
                correct_both_layouts=sum(l["exact"] and r["exact"] for l,r in zip(*a)))
            for k,val in totals[tag].items(): assert old[k]==val
    rows=[]
    for name,title in (("first","First question"),("why","Follow-up"),("last","Fresh last question"),("again","Fresh first question"),("first_control","Fixed page, first"),("last_control","Fixed page, last")):
        if name=="why" and name not in t:continue
        z=t[name]
        assert z["n"]==(counts["follow_ups"] if name=="why" else 32)
        rows.append(textrow(title,z["n"],*(f"{1000*z[col]:.1f}" for col in ("min","median","max"))))
    return rows,dict(counts=counts,cost=mem,times=t,parcels=totals,model=d["model"],peak=b["measurements"]["peak_allocated"],extra=b["independent_packet_parity"])


def xfield(x):
    def data(n):
        return x.load("regional-evidence/"+n+".json")
    f,d,s,r,z=map(data,("fit","emit","seal","result","recount"))
    for record,k in ((s,"emit"),(r,"seal"),(z,"result")): assert record[k]==x.pins["regional-evidence/"+k+".json"]
    assert r["previous"]==x.pins["answer-region/recount.json"] and f["record"]==x.pins["answer-region/record.json"]
    assert z["passed"] and z["masks"]==1131*3*9 and z["decision"]==r["decision"]
    assert f["rows"]==6468 and f["sites"]==3195194 and f["epochs"]==14
    assert len(f["models"])==4
    for key in ("initial","order","parameters","updates"):assert len({o[key] for o in f["models"].values()})==1
    m=r["groups"]["all"]
    assert m["n"]==1131 and m["unique"]==1128
    rows=[]
    groups=r["groups"]
    conf=r["intervals"]
    for name,title in {"paired":"Paired","after":"After","after_ratio":"After, ratio","pooled_area":"Pooled Area","pooled_ratio":"Pooled Area, ratio","pooled_cost":"Pooled Cost","relative_area":"Relative Area","relative_ratio":"Relative Area, ratio","relative_cost":"Relative Cost"}.items():
        first,new,repeat,wrong,typed=(groups[g]["views"][v]["models"][name] for g,v in (("all","intact"),("new","intact"),("repeated","intact"),("all","exchanged"),("all","typed")))
        assert abs(first["iou"]+first["gap"]-m["limit"])<1e-11
        assert abs(first["iou"]*1131-new["iou"]*514-repeat["iou"]*617)<1e-8
        assert first["empty"]<=first["miss"] and first["both"]<=1131-first["miss"]
        fields=(first["iou"],new["iou"],repeat["iou"],wrong["iou"],typed["iou"],first["product"])
        rows.append(textrow(title,*(f"{100*z:.2f}" for z in fields),first["both"],first["miss"]))
    a=conf["all"]
    c=["intact_iou_minus_"+n for n in ("after","relative_area","relative_ratio")]+["intact_product_minus_after","intact_relative_cost_minus_exchange"]
    assert r["decision"]["passed"]==(min([a[k]["low"] for k in c]+[conf["new"]["intact_iou_minus_after"]["low"]])>0)
    return rows,dict(decision=r["decision"],intervals=conf,groups=groups,verified=z["masks"],fitted=f["models"]["relative_cost"]["parameters"],timing={k:m["seconds"] for k,m in f["models"].items()})


def xplacement(x):
    root="printed-address/"
    def get(n):
        return x.load(root+n+".json")
    p,t,f,d,m,r,z,q=map(get,"source record fit emit seal result recount product".split())
    for obj,k in ((p,"edition"),(t,"source"),(f,"record"),(d,"fit"),(m,"emit"),(r,"seal"),(z,"result"),(q,"recount"),(q,"examples")):
        assert obj[k]==x.pins[root+k+".json"]
    assert m["passed"] and z["passed"] and z["decision"]==r["decision"]
    assert r["seed"]==1200436 and r["draws"]==10000
    a=r["groups"]["all"]
    assert d["requests"]==3168 and a["n"]==z["matched"]==1584
    assert a["photos"]==1349 and a["views"]["intact"]["spelled"]==1296
    assert f["rows"]==6468 and f["models"]["distribution"]["parameters"]==107845
    assert q["station_letters"]==dict(en=11,zh=10)
    rows=[]
    for name,k in (("Earlier detector","vizwiz"),("Patches","patch"),("Top site","peak"),("Median edges","distribution"),("Absolute loss, top site","absolute_peak"),("Absolute loss, median","absolute")):
        v=a["views"]["intact"]["scores"][k]
        n=r["pairs"]["n"]
        freq=r["pairs"]["statistics"][k+"_own"]["delta"]
        assert v["matched"]+v["spelling_only"]==1296 and n==159
        rows.append(textrow(name,v["found"],r["groups"]["below_one_row"]["views"]["intact"]["scores"][k]["found"],v["matched"],v["region_only"],v["spelling_only"],round(n*freq)))
    assert round(100*a["comparisons"]["joint_vs_patch"]["delta"],2)==20.01
    return rows,dict(contrasts=a["comparisons"],edges=a["views"]["intact"]["diagnostics"],examples=q["station_letters"],eligible=r["decision"],parameters=f["models"]["distribution"]["parameters"])


def xsubjectrole(x):
    d="visual-subject-role/"
    def get(k):
        return x.load(d+k+".json")
    def pin(k): return x.pins[d+k+".json"]
    q,t,o,a,r,z,u=map(get,["source","train","emit","seal","result","recount","product"])
    assert q["pictures"]==a["pictures"]==3214 and z["verified"] and z["intervals"]==26
    assert z["result"]==pin("result") and u["recount"]==pin("recount") and a["emit"]==pin("emit") and r["seal"]==pin("seal")
    assert t["source"]==pin("source") and t["images"]==49152
    assert o["observations"]==z["observations"]==16070 and z["max_score_error"]<1e-12
    assert o["fit"]=={k:pin(k) for k in ("local","global","group")}
    assert all(get(k)["steps"]==18432 for k in o["fit"])
    assert r["decision"]["claims"]=={"global_minus_local":True,"group_minus_global":False}
    assert not r["decision"]["promote"] and not z["promote"]
    assert r["seed"]==1200437 and r["draws"]==10000
    panels=r["panels"]
    data=[panels["natural"],r["descriptive"]["natural_nonfirst_True"],panels["cross_en"],panels["cross_zh"],panels["retain"]]
    assert [v["n"] for v in data]==[583,36,128,128,1024] and data[0]["success"]["first"]==547
    rows=[textrow(k.capitalize(),*[v["success"][k] for v in data]) for k in ("previous","point","local","global","group")]
    score=r["relationships"]["zh"]["group"]
    assert score["positive_b_but_wrong_order"]==77 and score["conditional"]["positive_role"]["n"]==120
    assert u["report"]["group"]["summary"]["text"]["complete"]==5
    return rows,dict(contrasts={k:v["comparisons"] for k,v in panels.items()},interaction=r["relationships"],decision=r["decision"],draws=r["draws"])


def xreceipt(x):
    one="amount-reader/"
    new="detector-transfer/"
    a=x.load(one+"grade.json")
    assert x.load(one+"recount.json")["verified"]
    assert x.load(one+"proof.json")["count"]==13
    assert a["seed"]==1200429 and a["bootstrap"]==10000
    r=x.load(new+"result.json")
    z=x.load(new+"recount.json")
    assert r["seed"]==1200438 and r["draws"]==10000
    assert z["verified"] and z["decision"]==r["decision"]
    assert r["seal"]==x.pins[new+"seal.json"]
    assert z["result"]==x.pins[new+"result.json"]
    assert all(y["fields"]==4500 and y["intervals"]==86 for y in z["checks"].values())
    assert x.load(new+"proof.json")["count"]==16
    h=x.load(new+"observations.json")["diagnostic"]["all"]
    assert [h[k] for k in ("n","seen_correct","fresh_correct","certified","certified_wrong")]==[8890,8890,8551,8550,0]
    assert not r["decision"]["eligible"] and not r["decision"]["transfer"]
    assert not any(a["decision"].values())
    rows=[]
    for name,k in (("Independent","independent"),("Joint","joint"),("Inside","inside"),
          ("Outside writer","new_pen"),("Outside selector","new_assign"),("Outside","outside"),
          ("8B form","form"),("8B five","questions")):
        raw=[]
        for split,den in (("validation",340),("test",326)):
            d=r["splits"][split]
            assert (d["fields"],d["printed"])==(500,den)
            old=a["splits"][split]
            y=d["stats"][k]
            if k in old["methods"]:
                assert all(y[key]==old["methods"][k][key] for key in ("exact","present_exact","all_five","absence_hit"))
            assert y["exact"]==y["present_exact"]+y["absence_hit"]
            raw.extend([y["present_exact"],y["all_five"]])
        rows.append(textrow(name,*raw,y.get("grounded","--"),y["exact"],format(y["seconds"]["wall"]["total"],".2f")))
    rr=r["splits"]["test"]
    assert rr["stats"]["outside"]["absence_hit"]-rr["stats"]["form"]["absence_hit"]==52
    assert rr["comparisons"]["outside_vs_inside"]["grounded"]["lo"]==0
    return rows,dict(test=rr["comparisons"],train=h,decision=r["decision"])


def xshared(x):
    root="coupled-reading/"
    a,b,c=[x.load(root+k+".json") for k in ("same","verify","browser")]
    assert b["same"]==x.pins[root+"same.json"]==c["model"]
    assert a["passed"] and b["verified"] and c["checked"]
    assert (a["model"]["parameters"],c["results"]["parameters"])==(8796608297,8802673934)
    assert b["passes"]==a["measurements"]["passes"] and b["times"]==a["measurements"]["total"]
    assert all(n==24 for n in b["counts"].values())
    trials=a["measurements"]["samples"]
    assert len(trials)==72 and a["warm"]["restoration"]["restored"]
    assert len(a["measurements"]["items"])==24
    assert all(r["first"]==("two" if (i//24+i%24)%2 else "shared") for i,r in enumerate(trials))
    assert c["parity"]==dict(marks=7,receipts=5,public=4,crop_as_page=True)
    d=c["results"]
    assert d["port_closed"] and d["disagreement"]["answer"]["text"]=="C"
    assert d["station"]["answer"]["text"]==d["again"]["text"]==d["mobile"]["answer"]["text"]=="K"
    assert d["stream"]["word"]==d["station"]["word"]
    z=b["passes"]+[b["times"]]
    rows=[textrow(str(i+1) if i<3 else "Total",v["n"],format(v["separate_s"],".3f"),
               format(v["shared_s"],".3f"),format(v["speed"],".2f")) for i,v in enumerate(z)]
    return rows,dict(total=z[-1],parity=c["parity"],checks=b["counts"],model=c["results"]["components"])


def xrefusal(x):
    f="quote-or-silence/"
    r=x.load(f+"grade.json")
    z=x.load(f+"recount.json")
    assert z["grade"]==x.pins[f+"grade.json"]
    assert r["seal"]==x.pins[f+"seal.json"] and x.load(f+"seal.json")["checks"]["reader"]["passed"]
    assert x.load(f+"proof.json")["count"]==10
    assert r["decision"]==dict(promote=False,repeatable=True,exposure=True,hundredfold=False)
    assert [z[k] for k in ("requests","timed","verified_decisions","intervals","largest_drift")]==[14769,256,175546,471,0]
    assert x.load(f+"calibration.json")["parameters"]==45807071
    a=x.load(f+"decisions.json")
    assert a["recount"]==x.pins[f+"recount.json"] and len(a["rows"])==72
    assert len(a["counts"])==6 and all((v["retained"],v["refused"])==(8,1) for v in a["counts"].values())
    rows=[]
    for k,v,p,n,label in (("en","clean",4058,4180,"SQuAD"),("en","jpeg",4058,4180,"SQuAD JPEG"),
                 ("zh","clean",460,587,"DuReader"),("zh","jpeg",460,587,"DuReader JPEG"),
                 ("transfer","clean",2676,1784,"M2QA")):
        t=r["tasks"][k]
        b=t["summary"]["views"][v]
        m=t["intervals"][v]
        c=m["methods"]["separated"]
        assert [b["separated"][i]["rows"] for i in ("positive","negative")]==[p,n]
        assert c["utility"]["value"]==(c["locations"]/p+c["refusals"]/n)*.5
        assert c["retention"]["value"]>=.9 and c["pairs"]<=t["pairs"]
        diff=m["minus"]["confidence"]["utility"]
        val=lambda y:f"{100*y:.2f}"
        rows.append(textrow(label,p,n,c["locations"],c["refusals"],val(c["utility"]["value"]),val(diff["value"]),f'[{val(diff["ci"][0])}, {val(diff["ci"][1])}]'))
    for lang,v in r["speed"].items():
        assert v["pages"]==64 and v["passes"]==(lang=="zh")
        s=v["full"]
        assert s["positive"]==s["negative"]==64
        assert s["ratio"]["value"]==s["general"]["seconds"]/s["reader"]["seconds"]
        assert (s["reader_minus_general"]["ci"][0]>=-.05)==(lang=="zh")
    return rows,dict(decisions=r["decision"],clock=r["speed"],threshold=x.load(f+"calibration.json")["rules"]["separated"])



def xissue(x):
    a="visual-calibration/"
    b="unbound-ink/"
    checks={}
    rows=[]
    for key,label,count,n in ((a,"Compact",11,793),(b,"Larger",16,1071)):
        g=x.load(key+"grade.json")
        v=x.load(key+"recount.json")
        assert v["grade"]==x.pins[key+"grade.json"] and g["seal"]==x.pins[key+"seal.json"]
        assert [v[k] for k in ("requests","timed","intervals","largest_drift")]==[14769,512,n,0]
        assert x.load(key+"proof.json")["count"]==count
        d=x.load(key+"decisions.json")
        assert len(d["rows"])==72 and d["recount"]==x.pins[key+"recount.json"]
        if key==a:
            assert g["decision"]["hundredfold"] and not g["decision"]["promote"]
            fit=x.load(key+"fit.json")
            assert fit["primary_trainable_and_fixed"]==45809541
            assert fit["cross"]==[[382,0],[2,274]] and sum(map(sum,fit["cross"]))==fit["questions"]==658
            assert fit["changed_on_actual_labels"]==0 and [q["count"] for q in fit["groups"]["product"]]==[89,33]
            assert x.load(key+"probability.json")["qualified"]
            assert x.load(key+"seal.json")["replay"]["transfers"]
            assert not g["speed"]["en"]["additional"]["passes"]
        else:
            assert g["compact_recount"]==x.pins[a+"recount.json"]
            assert not any(g["decision"][k] for k in ("hundredfold","benefit","quality"))
            assert x.load(key+"scale.json")["inventory"]["total"]==349502784
            assert all(t["refused"]==3 for t in d["counts"].values())
        checks[label]=dict(decision=g["decision"],speed=g["speed"])
        for kind in ("en","zh"):
            r=g["speed"][kind]["pooled"]
            clock=r["full"]
            assert r["pages"]==128 and clock["positive"]==clock["negative"]==128
            assert clock["ratio"]["value"]==clock["general"]["seconds"]/clock["reader"]["seconds"]
            assert clock["reader"]["balanced"]["value"]==(clock["reader"]["hits"]+clock["reader"]["refusals"])/256
            assert (clock["ratio"]["ci"][0]>100)==(key==a)
    for lang,collection in (("en","SQuAD"),("zh","M2QA")):
        s=checks["Compact"]["speed"][lang]["pooled"]["full"]
        l=checks["Larger"]["speed"][lang]["pooled"]["full"]
        assert s["general"]==l["general"]
        for name,entry,ratio in (("Compact",s["reader"],s["ratio"]),("Larger",l["reader"],l["ratio"]),("8B",l["general"],None)):
            scale="1" if not ratio else f'{ratio["value"]:.1f} [{ratio["ci"][0]:.1f}, {ratio["ci"][1]:.1f}]'
            rows.append(textrow(collection,name,entry["hits"],entry["refusals"],f'{100*entry["balanced"]["value"]:.2f}',f'{entry["seconds"]:.3f}',scale))
    for key,arm,values in ((a,"primary",[(2787,2586,1499),(2784,2739,1613),(100,427,0),(100,426,0),(760,742,185)]),
                    (b,"transport",[(2399,3917,2007),(2441,3926,2046),(104,269,0),(104,268,0),(1072,230,91)])):
        g=x.load(key+"grade.json")
        checked=[]
        for l in ("en","zh","transfer"):
            for view in (("clean",) if l=="transfer" else ("clean","jpeg")):
                met=g["tasks"][l]["intervals"][view]["methods"][arm]
                checked.append((met["locations"],met["refusals"],met["pairs"]))
        assert checked==values
    return rows,checks


def xfibre(x):
    p="interval-fibres/"
    r=x.load(p+"result.json")
    g=x.load(p+"recount.json")
    fit=x.load(p+"fit.json")
    assert r["ledger"]==g["ledger"] and g["checked"] and g["intervals"]==870 and not any(r["decision"].values())
    assert fit["complete"] and fit["repeatable"] and fit["questions"]==335002 and fit["steps"]==10796
    assert fit["trainable_per_law"]==6827078 and fit["fixed"]==336395266
    assert x.load(p+"emit.json")["calls"]==17136 and x.load(p+"proof.json")["count"]==19
    assert x.load(p+"product.json")["fit"]==x.pins[p+"fit.json"]
    s=r["stats"]
    assert s["pool"]==["en-reddit","zh-writing"] and all(s["strata"][a]["articles"]==128 for a in s["pool"])
    rows=[]
    controls={}
    for k,label in (("conserve","Conserve"),("flat","Flat"),("prior","Frozen prior"),("deep","Deep"),("bound","Bound"),("qwen","Qwen 2B"),("remove",None),("add",None)):
        totals=[]
        for v in ["sans","serif"]:
            def hits(key):
                return sum(s["strata"][corpus]["hits"][k+"-"+v+key] for corpus in s["pool"])
            if k!="qwen":
                totals.append([hits(t) for t in (":exact",":exact_pair",":spelling","-erased:exact")])
            else:
                totals.append(["--","--",hits(":spelling"),"--"])
        controls[k]=totals
        if label:
            rows.append(textrow(label,*[f"{a} / {b}" for a,b in zip(*totals)]))
    assert controls["conserve"]==[[308,100,285,46],[300,94,298,47]]
    assert [r[0] for r in controls["remove"]+controls["add"]]==[274,279,279,275]
    for i,v in enumerate(("sans","serif")):
        for arm in ("deep","prior","flat"):
            diff=s["primary"][v]["conserve-"+arm+":exact"]
            assert abs(512*diff[0]-(controls["conserve"][i][0]-controls[arm][i][0]))<1e-9
            assert (diff[1]>0)==(arm!="flat")
        assert r["times"]["measurements"]["conserve-"+v]["calls"]==192
    return rows,dict(controls=controls,differences=s["primary"],relative_time=r["times"]["ratio"])


def xgap(x):
    a="surprising-ink/"
    r=x.load(a+"result.json")
    v=x.load(a+"recount.json")
    u=x.load(a+"transfer-result.json")
    assert v["result"]==x.pins[a+"result.json"] and v["passed"] and r["verified"]==x.pins[a+"verified.json"]
    assert u["readings"]==x.pins[a+"readings.json"]
    assert x.load(a+"proof.json")["count"]==12
    assert r["decision"]["relative_to_markov"] and not r["decision"]["shape_claim"] and not r["decision"]["precision_and_safety"]
    assert u["decision"]["recommend"] and u["reports"]["fresh"]["pairs"]==122
    for fit in ["meaning","permutation"]:
        j=x.load(a+fit+".json")
        assert (j["parameters"],j["updates"],j["training_positions"])==(17914496,20480,83886080)
    lines=x.load(a+"lines-result.json")
    assert len(lines["conditions"])==5 and all(v["top"]==9 for v in lines["conditions"].values())
    rows=[]
    effects={}
    for face in ["sans","serif"]:
        rec=r["comparisons"][face]["all"]
        effects[face]=rec["paired"]["free"]
        assert effects[face]["markov"]["low"]>0 and effects[face]["permutation"]["low"]<0<effects[face]["permutation"]["high"]
        for arm,name in (("meaning","Assigned"),("permutation","Permuted"),("markov","Adjacent"),("unigram","Marginal")):
            m=rec["scores"]["free"][arm]
            assert m["total"]==22252 and m["dirty"]==11135 and abs(m["f1"]-2*m["true"]/(m["dirty"]+m["changed"]))<1e-10
            rows.append(textrow(face.title(),name,m["changed"],m["true"],m["false"],f'{100*m["f1"]:.2f}'))
    t=u["reports"]["fresh"]["language"]["zh"]["arms"]
    assert [t[k]["subject"] for k in ("meaning","permutation","markov","coordinate")]==[451,440,438,181]
    return rows,dict(decision=r["decision"],heading=t,intervals=effects)


def xhistorical(x):
    a="read-history/"
    g=x.load(a+"grade.json")
    r=x.load(a+"recount.json")
    p=x.load(a+"service.json")
    assert g["seal"]==x.pins[a+"seal.json"] and r["grade"]==x.pins[a+"grade.json"]
    assert r["passed"] and p["recount"]==x.pins[a+"recount.json"] and not g["recommend"]
    assert [p["stats"][k]["parameters"] for k in ["local","deferred"]]==[23660542,8789934019]
    assert p["picked"]["all_right"]==0 and p["picked"]["incomplete"]==1
    rows=[]
    checks={}
    for k,name,t in (("previous","Book",[270,351,373]),("commons","Commons",[90,113,112])):
        y=g["results"][k]
        arms=("local","single","cross")
        assert [y["all"][a]["complete"] for a in arms]==t
        assert all(y["all"][a]["false_picture"]==0 for a in arms)
        for code,what in [("en-start","English, earliest"),("en-end","English, latest"),("zh-start","Chinese, earliest"),("zh-end","Chinese, latest")]:
            z=y["split"][code]
            rows.append(textrow(name,what,z["local"]["available"],*[z[arm]["complete"] for arm in arms]))
        for arm in arms:
            assert sum(o[arm]["complete"] for o in y["split"].values())==y["all"][arm]["complete"]
        checks[k]={s:c["comparisons"]["cross-local"] for s,c in y["paired"].items()}
        assert all(v["gain"]-v["loss"]==t[2]-t[0] and v["low"]>0 for v in checks[k].values())
    return rows,checks


def xsecond(x):
    p="glyph-reentry/"
    r=x.load(p+"result.json")
    assert x.load(p+"recount.json")["verified"] and all(r["decision"].values())
    assert x.load(p+"proof.json")["count"]==17
    for f,count,t in (("detector",7829093,32640),("matcher",5271429,38304)):
        v=x.load(p+f+".json")
        assert v["parameters"]==count and v["all_steps"]==t
    product=x.load(p+"product.json")
    app=x.load("return-gaze/browser.json")
    assert app["checked"] and app["parity"]["files"]==44 and app["product"]==x.pins[p+"product.json"]
    assert all(app["results"]["items"][k]["returned"]["box"]==product["items"][k]["box"] for k in ("en-C","en-D"))
    a=r["groups"]["all"]["views"]["intact"]
    assert r["groups"]["all"]["rows"]==1584 and a["exact"]==1296 and r["pairs"]["n"]==159
    rows=[]
    for k,v in (("distribution","First edges"),("image","Detector"),("map","Map"),("transferred","Map and exchanged reply"),("reply","Reply"),("combined","Map and reply")):
        b=a["arms"][k]
        rows.append(textrow(v,b["found"],b["joint"],b["correct_spelling_miss"],b["wrong_spelling"],r["pairs"]["choices"][k]["own"]))
    assert [a["arms"][k]["joint"] for k in ("distribution","map","combined")]==[840,1106,1190]
    assert a["arms"]["combined"]["wrong_spelling"]==126
    return rows,dict(counts=a["arms"],pairs=r["pairs"],decision=r["decision"],files=app["parity"]["files"])


def xsmallchoice(x):
    p="word-binding/"
    m=x.load(p+"result.json")
    r=x.load(p+"recount.json")
    out=x.load(p+"product.json")
    assert r["passed"] and r["result"]==x.pins[p+"result.json"] and x.load(p+"proof.json")["count"]==14
    a=m["groups"]["all"]
    assert a["n"]==1584 and a["photos"]==1349 and a["offered"]==1472
    d=m["decision"]
    assert d["question"] and not any(d[k] for k in ("marginal","prediction","within_three_points"))
    warm=out["warm"]
    assert warm["requests"]==636 and all(i==318 for b in warm["checks"].values() for i in b.values())
    assert out["model"]["parameters"]==14106191 and out["station_letters"]=={"en":1,"zh":0}
    rows=[]
    for k,v,n in (("blind","intact","Blind"),("binding","erased","Erased"),("binding","exchanged","Exchanged"),("metric","intact","No character features"),("binding","intact","Binding"),("mean","intact","Mean"),("selection","intact","Selection"),("shuffle","intact","Shuffle")):
        b=a["views"][v][k]
        rows.append(textrow(n,b["hit"],b["exact"],b["joint"],m["pairs"]["arms"][k]["own"] if v=="intact" else "--"))
    return rows,dict(all=a,pairs=m["pairs"],model=out["model"],times=warm["summary"],decision=d)


def xmissingphrase(x):
    p="idiom-paths/"
    m=x.load(p+"assess.json")
    recount=x.load(p+"recount.json")
    service=x.load(p+"service.json")
    assert recount["assessment"]==x.pins[p+"assess.json"] and m["gates"]==recount["gates"]==dict(context=True,method=True,shape=False)
    assert sum(v["intervals"] for v in recount["reports"].values())==480
    assert x.load(p+"proof.json")["count"]==12
    assert len(service["totals"])==5 and all(v["right"]==2 for v in service["totals"].values())
    speeds=[t["speed"] for t in x.load(p+"measure.json")["measurements"].values() if not t["changed"]]
    assert len(speeds)==8 and min(speeds)>7.12 and max(speeds)<7.46
    reports=m["reports"]
    assert [reports[s]["blanks"] for s in ("dev","out")]==[23011,27704]
    rows=[]
    for k,lab in (("isolated","No context"),("exchange","Exchanged context"),("filled","Filled"),("open","Open"),("centred_filled","Centred Filled"),("centred_open","Centred Open"),("paths","Both paths"),("bridge","Bridge"),("permute","Permuted Bridge")):
        values=[]
        for rule in ("independent","distinct"):
            for split in ("dev","out"):
                a=reports[split]["methods"]["sans.permutation" if k=="permute" else "sans.meaning"]
                values.append(a["methods"]["bridge" if k=="permute" else k][rule]["full"]["exact"])
        if k=="bridge":
            assert values==[3711,4754,4222,5625]
        rows.append(textrow(lab,*values))
    return rows,dict(differences={s:r["paired"] for s,r in reports.items()},timings=speeds,decisions=m["gates"])


def xtworeadings(x):
    p="parallel-vacancy/"
    m=x.load(p+"grade.json")
    r=x.load(p+"recount.json")
    app=x.load(p+"decisions.json")
    fit=x.load(p+"fit.json")
    assert fit["observations"]==90297 and fit["learnable"]==1707426
    assert r["grade"]==x.pins[p+"grade.json"] and r["largest_drift"]==0 and r["verified_decisions"]==376170
    assert not any(m["decision"][k] for k in ("quality","paired_loss","translated","hundredfold"))
    assert x.load(p+"proof.json")["count"]==15
    assert len(app["rows"])==72 and sum(z["refused"] for z in app["counts"].values())==24
    rows=[]
    totals={}
    for k,f,label in (("en","clean","SQuAD"),("en","jpeg","SQuAD JPEG"),("zh","clean","DuReader"),("zh","jpeg","DuReader JPEG"),("transfer","clean","M2QA")):
        a=m["tasks"][k]
        v=a["summary"]["views"][f]
        pairs=a["intervals"][f]["methods"]
        assert v["matched"]["positive"]["exact"] < .9*v["every"]["positive"]["exact"]
        cols=[]
        for arm in ("natural","parallel","matched"):
            z=v[arm]
            b=.5*(z["positive"]["exact"]/z["positive"]["rows"]+z["negative"]["declined"]/z["negative"]["rows"])
            assert abs(z["balanced_site"]-b)<1e-9
            cols.append(f"{100*b:.2f}")
        vals=[v["matched"]["positive"]["exact"],v["every"]["positive"]["exact"],v["matched"]["negative"]["declined"],pairs["matched"]["pairs"]]
        rows.append(textrow(label,*cols,*vals))
        totals[label]=vals
    assert totals["M2QA"]==[606,1108,1452,344]
    return rows,dict(decisions=m["decision"],results=totals,timing=m["speed"])


def xfinishphrase(x):
    p="writing-phrases/"
    data={k:x.load(p+k+".json") for k in ("material","proof","trial","fit","free","frozen","choices","seal","result","recount","service","portable")}
    for key,prev in zip(("fit","free","frozen","choices","seal","result","recount","service","portable"),("trial","fit","free","frozen","choices","seal","result","recount","service")):
        assert data[key][prev]==x.pins[p+prev+".json"]
    assert data["proof"]["count"]==15 and data["material"]["phrases"]==3847
    assert data["fit"]["plan"]["n"]==553696 and data["fit"]["plan"]["rows"]==6644352
    assert data["fit"]["retained"]==18170177 and data["trial"]["discarded"]
    assert data["result"]["gates"]==data["recount"]["gates"]==dict(joint=False,multiple_choice=True,open_path=False,portable=False)
    assert sum(a["calls"] for a in data["frozen"]["results"].values())==507150 and data["seal"]["decisions"]==405720
    assert data["portable"]["matched"]==len(data["service"]["files"])==1198
    records=[data["result"]["tables"][k] for k in ("dev_sans","dev_serif","out_sans","out_serif")]
    assert sum(m["moves"]["mixture_binding"]["changed"] for m in records)==12
    assert min(m["limits"]["choice"][1] for m in records)>.269
    rows=[]
    for method,label in [("original","Before transfer"),("letters","Four independent"),("table","Word table"),("binding","Image of phrase"),("mixture","Mixture"),("exchanged","Other gap")]:
        row=[r["free"][method]["all"]["hits"] for r in records]
        if method=="mixture":
            assert row==[3059,3608,1773,2106]
        rows.append(textrow(label,*row))
    for method,label in [("bridge","Bridge of ten"),("table","Table of ten"),("mixture","Mixture of ten")]:
        row=[r["offered"][method]["exact"] for r in records]
        if method=="mixture":
            assert row==[12802,13590,12404,13215]
        rows.append(textrow(label,*row))
    return rows,dict(intervals=[r["limits"] for r in records],cost=data["fit"]["train_s"],parameters=data["fit"]["parameters"],decisions=data["result"]["gates"])


def xscience(x):
    p="diagram-coupling/"
    read=lambda k:x.load(p+k+".json")
    a,b=read("result"),read("recount")
    assert a["sealed"]==x.pins[p+"sealed.json"] and b["result"]==x.pins[p+"result.json"]
    assert b["exact_integer_decomposition"] and b["matched"]==71024 and read("proof")["count"]==10
    assert a["full"]["photos"]==814 and a["full"]["effects"]["stable"]==2468
    assert a["full"]["contrasts"]["crossed-exchanged"]["gain"]==846
    assert a["full"]["contrasts"]["crossed-exchanged"]["loss"]==106
    assert a["decision"]["conditions"]["exchanged"]
    assert all(not a["decision"][k] for k in ("shorter","transfer","crossed"))
    terms=[("Printed once","printed"),("Fixed letters","conventional"),("Crossed letters","crossed"),("Other diagram","exchanged"),("Three sheets","omit3"),("Typed once","typed")]
    counts=[[a[z]["metrics"]["ink/"+key]["correct"] for z in ("full","clean","strict")] for label,key in terms]
    assert [v[0] for v in counts]==[2542,2597,2593,1853,2580,2600]
    tables=[textrow(row[0],*items) for row,items in zip(terms,counts)]
    app=x.load("shared-reader/result.json")
    groups=[(name,g) for reader in app["readers"].values() for name,g in reader["groups"].items()]
    assert sum(g["n"] for name,g in groups)==608
    assert sum(g["same"]["index"] for name,g in groups if name.startswith("choice/"))==345
    assert sum(g["same"]["packet"] for name,g in groups if name.startswith("photo/"))==254
    d=x.load("survey-reader/result.json")
    test=x.load("survey-reader/display.json")
    assert [d["totals"][k]["hits"] for k in ("first","detail","different")]==[14,15,1]
    assert test["matched"] and len(test["comparison"])==22 and len(test["downloads"])==66
    assert len(test["same_digest_downloads"])==5
    return tables,dict(differences=a["full"]["contrasts"],allocation=a["full"]["effects"],examples=d["totals"],deployment=app["tasks"])


def xpairedletter(x):
    path="paired-letters/"
    d={k:x.load(path+k+".json") for k in "trial fit free frozen choices seal result recount service proof".split()}
    for nxt,prev in zip(("fit","free","frozen","choices","seal","result","recount","service"),("trial","fit","free","frozen","choices","seal","result","recount")):
        assert d[nxt][prev]==x.pins[path+prev+".json"]
    assert d["fit"]["plan"]["steps"]==17304 and round(d["fit"]["train_s"])==1568
    assert d["fit"]["parameters"]["binding"]==255296 and d["fit"]["parameters"]["table"]==1481095
    assert d["proof"]["count"]==16 and d["seal"]["n"]==912870 and not d["service"]["eligible"]
    assert d["result"]["gates"]==dict(deployment=False,learned=False,offer=False,parameters=True,primary=True)
    panels=[d["result"]["tables"][u] for u in ("dev_sans","dev_serif","out_sans","out_serif")]
    rows=[]
    for k,label in [("base","Earlier, matching"),("opposite","Earlier, opposite"),("post","Earlier, pooled"),("same","New, matching"),("other","New, opposite"),("binding","New, pooled"),("old_table","Earlier table"),("table","New table")]:
        row=[r["methods"][k]["hits"] for r in panels]
        rows.append(textrow(label,*row))
    assert [r["methods"]["binding"]["hits"] for r in panels]==[3460,3538,2018,2080]
    assert [r["methods"]["post"]["hits"] for r in panels]==[3415,3484,2019,2081]
    assert [r["methods"]["mixture"]["letters"]-r["methods"]["old_mixture"]["letters"] for r in panels]==[1587,-254,954,-169]
    assert all(-.02<r["limits"][k][1]<r["limits"][k][2]<0 for k in ("binding-table","binding-old_table") for r in panels)
    assert [round(r["geometry"]["updated"]["compiled_nats"]-r["geometry"]["old"]["compiled_nats"],3) for r in panels[2:]]==[.029,.045]
    return rows,dict(gates=d["result"]["gates"],loss=[r["geometry"] for r in panels],intervals=[r["limits"] for r in panels],episodes=d["service"]["totals"])


def xcompetition(x):
    folder = "visual-competition/"
    d = {k:x.load(folder+k+".json") for k in ("score","seal","result","recount","proof","length")}
    for k,v in (("seal","score"),("result","seal"),("recount","result")):
        assert d[k][v]==x.pins[folder+v+".json"]
    r=d["result"]
    assert r["decisions"]==dict(certified=True,exact_batched=True,faster=True,optical=False,recheck=False)
    assert d["proof"]["count"]==38 and d["seal"]["verified"] and d["recount"]["verified"]
    assert d["recount"]["regions"]==26928 and d["recount"]["comparisons"]==41
    assert r["usage"]["actual_early"]==1280 and r["usage"]["actual_full"]==140736
    assert r["usage"]["unsupported"]==118 and d["length"]["paid"]["0"]==1466
    assert d["length"]["groups"]["with-images"]["n"]==118 and r["ns"]["full"]["total_s"]>48
    assert [round(r["ns"][t]["total_s"],2) for t in ("full","grouped","early")]==[48.67,103.33,1.27]
    assert all(r["groups"][g]["arms"]["early"]==r["groups"][g]["arms"]["recheck"] for g in r["groups"])
    assert d["seal"]["counts"]["early_vs_grouped_scores"]==0
    assert d["seal"]["counts"]["early_vs_full_scores"]==118
    rows=[]
    for k,n in (("map","Map"),("optical","Optical order"),("auxiliary","Character order"),("edit","Edit order"),("spelling","Spelling order"),("direct_edit","Edit alone"),("combined","Earlier match"),("log_spelling","Spelling logits"),("recheck","Extra check"),("recheck_exchanged","Other spelling")):
        a=r["groups"]["all"]["arms"][k]
        rows.append(textrow(n,a["hit"],a["joint"],r["groups"]["new"]["arms"][k]["joint"],r["paired"]["arms"][k]["joint"]))
    delta=r["contrasts"]["recheck/combined/joint"]
    assert (delta["wins"],delta["losses"])==(4,1)
    return rows,dict(decision=r["decisions"],delta=delta,ns=r["ns"],support=r["usage"])



def xtransport(x):
    p="ink-transport/"
    read=lambda k:x.load(p+k+".json")
    b,c=read("result"),read("recount")
    assert b["sealed"]==x.pins[p+"sealed.json"] and c["result"]==x.pins[p+"result.json"]
    assert c["added"]==26542 and c["prior_rechecked"]==53084 and c["passed"] and c["distinct"]==79626
    assert read("proof")["count"]==22 and read("replay")["passed"]
    fit=read("fit")
    assert fit["earlier_parameters"]==12124160 and fit["original_parameters"]==8767123696
    assert read("statistics")["observed"]["sites"]==589192
    for m in ("state","odds"):
        test=fit["models"][m]
        assert (test["rank"],test["parameters"],test["bytes"])==(14,118784,475352)
        assert abs(fit["compression"]-12124160/118784)<1e-11
    metrics=b["transfer"]["metrics"]
    assert b["transfer"]["questions"]==5000 and b["transfer"]["photos"]==3166
    tables=[]
    for label,arm in [("Original","original"),("Answer","answer"),("Shuffled","shuffle"),("Ink","ink"),("State","state"),("Odds","odds")]:
        t=metrics[arm]
        get=lambda k:b["retention"][k]["metrics"][arm]["photograph"]
        pct=lambda mode:f"{t[mode]['mean']*100:.2f}"
        tables.append(textrow(label,pct("photograph"),pct("typed"),get("reading")["both"],
          get("book")["both"],f"{get('wmt22/en-zh')['score']:.3f}",f"{get('wmt22/zh-en')['score']:.3f}",
          get("chart/test")["exact"],get("science/test")["exact"]))
    assert read("demo")["restored"]
    assert read("demo")["desk"]==x.pins[p+"desk.json"]
    records=read("demo")["arms"]
    checks={}
    for k,q in records.items():
        checks[k]={s:rec["correct"] for s,rec in q["charts"].items()}
        assert all(len(rec["cases"])==16 for rec in q["charts"].values())
        assert all(len(r)==8 for r in q["ordinary"].values())
    return tables,dict(changes=b["transfer"]["paired"],decision=b["decision"],desk=checks)



def xprintedbooks(x):
    p="book-continuation/"
    read=lambda k:x.load(p+k+".json")
    pin=lambda k:x.pins[p+k+".json"]
    panel,d,z,m,v,r,w=(read(k) for k in ("panel","data","sealed","mask","review","result","recount"))
    assert w["result"]==pin("result") and w["passed"] and r["review"]==pin("review")
    assert v["mask"]==pin("mask") and m["sealed"]==pin("sealed") and v["distinct"]==m["distinct"]
    n=panel["books"]
    assert d["panel"]==z["panel"]==pin("panel") and z["data"]==pin("data") and r["books"]==n
    assert z["responses"]==4*(2*n+1) and not z["labels_opened_by_inference"]
    assert m["cases"]==w["logical_ratings"]==n*10 and v["distinct"]==w["judgments"]
    # The first aggregate counted a blank per work per arm. Four shared blanks were never rated.
    assert r["logical"]==n*12 and r["questions"]==z["responses"]
    good=r["controls"]
    calibrated=4*good["genuine"]>=3*n and 4*good["donor"]<=n
    lines=[]
    cost={}
    for arm in ("original","ink","plane","detail"):
        a=r["by_reader"][arm]
        d=r["decision"][arm]
        assert d["calibrated"]==calibrated
        assert d["replicates"]==(n>=12 and calibrated and 3*a["both"]>=n and d["prior_pass"])
        v=[a[k][name] for k in ("serif","kai") for name in ("stopped","clear","complete")]
        assert a["both"]<=min(v[2],v[-1])
        assert z["arms"][arm]==pin("write-"+arm)
        gen=read("write-"+arm)
        cost[arm]=[gen["cost"]["wall_s"],gen["gpu"]["whole_board_j"]]
        lines.append(textrow(arm.title(),*v,a["both"]))
    return lines,dict(criteria=r["decision"],control=good,books=n,faces=r["by_reader"],cost=cost,intervals=r["intervals"])


def xnewsreading(x):
    p="recent-reading/"
    pin=lambda k:x.pins[p+k+".json"]
    read=lambda k:x.load(p+k+".json")
    d,z,r,w,t=(read(k) for k in ("data","sealed","result","recount","contrast"))
    assert read("proof")["count"]==12
    assert w["result"]==pin("result") and w["passed"] and r["sealed"]==pin("sealed")
    assert t["recount"]==pin("recount") and t["passed"] and t["requests"]==1024
    assert z["data"]==pin("data") and z["responses"]==w["responses"]==1536 and not z["labels_opened_by_inference"]
    assert d["turns"]==384 and r["articles"]==32 and d["panel"]==pin("panel")
    assert read("panel")["sources"]==pin("sources")
    lines=[]
    cost={}
    for arm in ("original","ink","plane","detail"):
        n=r["counts"][arm]
        v=n["views"]
        a=n["printed"]["four"]
        b=n["typed"]["four"]
        f=t["results"][arm]["visual"]["four"]
        assert a==f["exact"] and b==t["results"][arm]["typed"]["four"]["exact"]
        assert f["prefer"]<=f["attainable"] and f["branch"]<=f["prefer"]
        ok=(a>=16 and max(v[k]["exact"] for k in ("no_article","no_question"))<=8)
        assert ok==r["decision"][arm]["absolute"]
        assert z["arms"][arm]==pin("write-"+arm)
        for k in ("write-"+arm,"contrast-"+arm):
            item=read(k)
            assert item["arm"]==arm
            cost[k]=[item["cost"]["wall_s"],item["gpu"]["whole_board_j"]]
        lines.append(textrow(arm.title(),v["intact"]["pairs"],v["swap"]["pairs"],a,b,f["attainable"],f["prefer"],f["branch"],f["leaf"]))
    return lines,dict(criteria=r["decision"],sample=read("sources")["counts"],cost=cost,comparisons={k:r["counts"][k]["over_original"] for k in ("ink","plane","detail")})


def xparallelpages(x):
    p="parallel-pages/"
    get=lambda k:x.load(p+k+".json")
    pin=lambda k:x.pins[p+k+".json"]
    data,record,review,check=(get(k) for k in ("data","sealed","result","recount"))
    assert check["passed"] and check["result"]==pin("result") and review["sealed"]==pin("sealed")
    assert data["selection"]==pin("selection") and record["write"]==pin("write")
    assert data["articles"]==record["articles"]==review["articles"]
    assert (review["seed"],review["draws"])==(1200473,10000)
    n=review["articles"]
    rows=[]
    joint={}
    for arm in ("original","ink","plane"):
        model=review["arms"][arm]
        joint[arm]=model["all_twelve"]
        for tag,label in (("eng_Latn","English"),("zho_Hans","Simpl."),("zho_Hant","Trad.")):
            view=model["languages"][tag]
            assert view["pages"]==n
            def tally(field):
                r=view["views"][field]
                assert r["questions"]==2*n
                return r["correct"]
            first,rev,donor,typed=map(tally,("print","reverse","exchange","typed"))
            assert view["whole"]*2<=view["both"]<=min(first,rev)
            rows.append(textrow(arm.title(),label,first,rev,view["both"],view["whole"],donor,typed))
    return rows,dict(articles=n,all_twelve=joint,checks=review["passed"],compared=review["contrasts"],passed=review["joint"])


def xquestioncontrast(x):
    p="question-contrast/"
    get=lambda k:x.load(p+k+".json")
    pin=lambda k:x.pins[p+k+".json"]
    fit,replay,seal,grade,review=(get(k) for k in ("fit","repeat","sealed","result","recount"))
    assert fit["data"]==grade["data"]==seal["data"]==pin("data")
    assert replay["write"]==seal["write"]==pin("write")
    assert replay["passed"] and seal["passed"] and seal["repeat"]==pin("repeat")
    assert grade["sealed"]==pin("sealed") and review["result"]==pin("result") and review["passed"]
    assert get("proof")["count"]==18
    assert grade["draws"]==10000 and grade["seed"]==1200469 and grade["control_seed"]==1200470
    qs=grade["estimates"]["question"]
    pairs=grade["estimates"]["pair"]
    assert not qs["absent"] and review["questions"]==qs["denominator"]
    labels=dict(AR="Arabic",DE="German",FR="French",IT="Italian",JA="Japanese",KR="Korean",RU="Russian",TH="Thai",VI="Vietnamese")
    rows=[]
    for k,name in labels.items():
        q=qs["language"][k]
        b=pairs["language"].get(k)
        hits=[q["hits"][arm+"_picture"] for arm in ("ink","answer","index","paint")]
        tail=[b["denominator"],b["hits"]["ink_picture"],b["hits"]["paint_picture"]] if b else ["--"]*3
        rows.append(textrow(name,q["denominator"],*hits,*tail))
    rows.append(textrow("Total",qs["denominator"],*[qs["hits"][a+"_picture"] for a in ("ink","answer","index","paint")],pairs["denominator"],pairs["hits"].get("ink_picture",0),pairs["hits"].get("paint_picture",0)))
    return rows,dict(outcomes=grade["decision"],accuracy=qs["macro"],pairs=pairs["macro"],packets=review["packets"],maximum_error=review["maximum_error"])


def xabsentpoint(x):
    folder="absent-point/"
    get=lambda k:x.load(folder+k+".json")
    pin=lambda k:x.pins[folder+k+".json"]
    r,p,j,y,o,c,a=(get(k) for k in ("result","recount","attention","examples","sealed","control","absence"))
    assert r["sealed"]==pin("sealed") and p["result"]==pin("result")
    assert p["calls"]==7680 and p["recovered"] and p["intervals"]==16
    assert not r["registered"] and not r["eligible_default"] and r["answers"]==p["calls"]
    assert j["recount"]==y["recount"]==pin("recount")
    assert a["updates"]==c["updates"]==8192 and a["initial"]==c["initial"]
    assert a["parameters"]==c["parameters"]==247430 and a["data"]==c["data"]==pin("data")
    assert get("proof")["count"]==6
    stats=j["stats"]["zh"]
    assert [stats[k]["excess"] for k in ("control","absence")]==[0,30]
    assert [stats[k]["complete"] for k in ("control","absence")]==[56,42]
    assert y["chosen"]["zh"]["right"][0]=="15-standard" and y["chosen"]["zh"]["worse"][0]=="63-erased"
    for key,head in [("15-standard","匚"),("63-erased","两")]:
        d=y["cases"][key]
        reply=d["arms"]["absence"]
        assert reply["heading"]==head and reply["stop"]=="complete"
        assert all(i["license"]=="Public domain" for q in reply["credit"] for i in q["addresses"])
        f=folder+"examples/"+key+"/"
        x.image(f+"input.png",d["input"])
        x.image(f+"absence/answer.png",reply["files"]["answer.png"])
    rows=[]
    for lang in ("zh","en"):
        for arm,label in [("previous","Released"),("control","Control"),("absence","Margin")]:
            q=r["performance"]["fresh"][lang]["arms"][arm]
            assert q["erased"]["n"]==96
            rows.append(textrow(("Chinese" if lang=="zh" else "English"),label,q["views"]["standard"]["both"],q["views"]["serif"]["both"],q["all_four"],q["erased"]["issued"]))
    return rows,dict(safety=r["performance"]["fresh"]["zh"]["comparisons"],matched=stats,qualified=r["registered"])


def xorderlogic(x):
    root="reading-cycle/"
    get=lambda k:x.load(root+k+".json")
    pin=lambda k:x.pins[root+k+".json"]
    sample,course,p,t=map(get,["roster","course","pilot","teacher"])
    assert get("proof")["count"]==9 and sample["testing"]==sample["passages"]["test"]==1389
    assert p["roster"]==t["roster"]==course["roster"]==pin("roster")
    assert p["course"]==t["course"]==pin("course") and t["prefix"]==pin("pilot")
    assert t["covered"]==t["planned"]==course["inputs"]==11671
    assert course["images"]==23136 and course["excluded"]=={"lost_line":103}
    assert p["stats"]["calls"]+t["stats"]["calls"]==23598
    assert p["measurements"]["cycle"]["third"]["rmse"]>p["measurements"]["mean"]["third"]["rmse"]
    assert [t["measurements"][i]["hits"] for i in ["original","rotated","mean","cycle"]]==[8299,8021,8325,8301]
    labels,mean,cycle=students=list(map(get,["labels","mean","cycle"]))
    assert get("mean-unsealed")["board_energy_available"] is False
    assert mean["terminal"]["comparison"]["original"]==pin("mean-unsealed")
    assert mean["terminal"]["comparison"]["changed"]==138
    assert labels["distilled"]==0 and mean["distilled"]==cycle["distilled"]==69408
    for v in students:
        for k in ("initial","schedule","grouping","mask_stream","random_final","seed","sizes","order","observed"):
            assert v[k]==labels[k]
        assert v["steps"]==v["logs"][-1]["step"]==14918
        assert v["trainable"]==78364418 and v["total"]==85836590
        assert v["teacher"]==pin("teacher")
        assert v["logic"]==v["covered"]==course["images"]
        assert sum(m["logic"] for m in v["sizes"])==69408
        assert sum(sum(m.values()) for m in v["sizes"])==149544
    w,s,r,c,access,desk=map(get,["write","seal","result","recount","access","desk"])
    assert w["pins"]==[pin(k) for k in ("labels","mean","cycle")]
    assert s["write"]==pin("write") and r["seal"]==pin("seal") and c["result"]==pin("result")
    assert access["recount"]==desk["recount"]==pin("recount")
    assert c["verified"] and w["responses"]==s["checked"]==c["matched"]==78000
    assert sum(c["observations"].values())==78000 and c["intervals"]==48 and c["teacher"]["calls"]==23598
    assert r["draws"]==access["draws"]==10000 and r["seed"]==access["seed"]==20270113
    assert access["checks"]==11 and access["split"]["fresh"]["n"]==1000
    results=r["sections"]
    items=results["test"]
    assert items["n"]==items["groups"]==1389 and sum(items["labels"])==1389
    assert [results[k]["n"] for k in ("train","dev","novels","exams","option")]==[256,1569,182,93,1819]
    table=[]
    for k in ("transfer","labels","mean","cycle"):
        z=items["models"][k]
        n=z["solved"]
        assert sum(access["split"][g]["readers"][k]["solved"]["normal"] for g in ("reused","fresh"))==n
        assert sum(access["report"]["readers"][k]["patterns"].values())==1389
        assert z["order"]["comparable"]+z["order"]["failed_pair"]==2778
        assert k=="transfer" or desk["readers"][k]["identity"]["reader"]==get(k)["state"]
        assert len(desk["readers"][k]["examples"])==8
        earlier=[results[j]["models"][k]["solved"] for j in ("novels","exams","option")]
        table.append(textrow(k.title(),n,items["models"][k+"_no_question"]["solved"],
               items["models"][k+"_no_passage"]["solved"],access["split"]["fresh"]["readers"][k]["solved"]["normal"],*earlier))
    assert [results[j]["models"]["transfer"]["solved"] for j in ("novels","exams","option")]==[59,23,1199]
    assert r["decision"]["qualified"]==all(r["decision"]["criteria"].values())
    assert r["decision"]["position"]==(r["decision"]["qualified"] and r["decision"]["mean"])
    assert [items["models"][k]["solved"] for k in ("transfer","labels","mean","cycle")]==[374,579,583,584]
    for k in ("transfer","labels","mean","cycle"):
        o=items["models"][k]["order"]
        assert (o["changed"],o["comparable"],o["failed_pair"])==(0,2767,11)
    for tag,expect in (("cycle-transfer",(15.12,11.95,18.21)),("labels-transfer",(14.76,11.59,17.85)),
                       ("cycle-labels",(.36,-1.30,2.09)),("cycle-mean",(.07,-.72,.86)),
                       ("cycle-cycle_no_question",(5.26,2.74,7.70)),("cycle-cycle_no_passage",(8.86,6.12,11.59))):
        diff=items["paired"][tag]
        assert tuple(round(v*100,2) for v in (diff["delta"],*diff["ci"]))==expect
    assert round(results["novels"]["paired"]["cycle-transfer"]["ci"][0]*100,2)==-6.04
    assert not r["decision"]["qualified"] and not r["decision"]["position"]
    assert access["report"]["readers"]["cycle"]["strict"]==75
    assert desk["fields"]==pin("bridge")
    assert all(z["complete_ink"] and z["http"] and z["picture"]["same_marks"] and z["tape"]["same_marks"]
               for z in desk["readers"]["cycle"]["examples"])
    assert desk["readers"]["cycle"]["correct"]==2
    checks=dict(teacher=p["measurements"],test=items["paired"],passage=access["report"]["contrasts"],
             gates=r["decision"],costs=[v["cost"]["wall_s"] for v in [p,t,*students]],
             earlier_mean=get("mean-unsealed")["wall_seconds"])
    return table,checks


def xrapid(x):
    root="rapid-reading/"
    get=lambda k:x.load(root+k+".json")
    pin=lambda k:x.pins[root+k+".json"]
    t,c,r=map(get,("calibration","calls","result"))
    assert r["calibration"]==c["calibration"]==pin("calibration")
    assert get("proof")["count"]==6 and r["calls"]==pin("calls")
    assert r["recount"]==x.pins["united-reading/recount.json"]
    assert r["samples"]==10_000 and r["primary"]=="recheck"
    rows=[]
    for k in ("whole","transfer"):
        raw=c["observations"][k]
        a=r["states"][k]
        assert a["threshold"]==raw["threshold"]==.125
        assert raw["allocated"]["additional"]["bytes"]==156728836
        assert raw["allocated"]["original"]["numbers"]==85836590
        assert raw["checks"]==9900 and raw["clock"]==1152
        for arm in ("concurrent","direct","recheck"):
            table=a["table"][arm]
            assert table["board"] and not table["qualified_100"]
            for f,count in [("checks.gz",3300),("times.gz",384)]:
                tally=a["records"][f][arm]
                assert count==tally["same"]==tally["pixels"]==tally["positions"]
            p=table["metrics"]["all"]
            q=p["speed"]
            assert abs(p["per_second"]*q["total"]-128)<1e-6
            assert abs(q["baseline"]/q["total"]-q["estimate"])<1e-6
            lo,hi=q["interval"]
            rows.append(textrow(k.title(),arm.title(),p["hits"],f'{q["total"]:.3f}',f'{p["p95_ms"]:.2f}',f'{q["estimate"]:.1f}',f'{lo:.1f} to {hi:.1f}'))
    return rows,dict(primary=r["primary"],states=r["states"])


def xunited(x):
    root="united-reading/"
    get=lambda k:x.load(root+k+".json")
    pin=lambda k:x.pins[root+k+".json"]
    a,m,t,w,h,r,z,d=map(get,("screen","mix","transfer","write","seal","result","recount","desk"))
    assert get("proof")["count"]==6 and a["clean"]=={"novels":182,"exams":93}
    assert w["mix"]==pin("mix") and w["transfer"]==pin("transfer")
    assert h["write"]==pin("write") and r["seal"]==pin("seal") and z["result"]==pin("result")
    assert z["verified"] and z["answers"]==w["responses"]==h["checked"]==42642
    assert d["verified"]==pin("recount") and d["rejected"] and d["downloads"]==2
    for k in ("screen","initial","order","grouping","steps","sizes","schedule","random_final","learning_rate","trainable","total"):
        assert t[k]==m[k]
    assert t["screen"]==pin("screen") and t["total"]==85836590 and t["trainable"]==78364418
    assert t["steps"]==18726 and t["sizes"]==3*[dict(span=60422,option=19714)]
    assert not m["teachers"] and t["teachers"][1]==x.pins["branch-reading/full.json"]
    assert r["total"]==t["total"] and r["gates"]["transfer"]==r["passed"]
    assert w["routing"]=={"interval/interval":3300,"panel/panel":3638}
    parts=r["passages"]
    policies=["sequential_normal","mix_normal","transfer_normal"]
    rows=[]
    for k,name in (("novels","Novels"),("exams","Exams")):
        data=parts[k]
        values=data["arms"]
        for m0 in ("transfer_no_question","transfer_no_passage"):
            assert values[m0]["photos"]==0
        assert values["transfer_normal"]["photos"]>=4*values["transfer_normal"]["documents"]
        rows.append(textrow(name,data["n"],values["plane"]["documents"],values["whole"]["documents"],*[values[v]["documents"] for v in policies]))
    for k,name in (("all","Choices"),("absent","Absent")):
        z0=r["options"][k]
        y=z0["arms"]
        assert y["sequential_normal"]["solved"]==y["full"]["solved"]
        assert all(y[v]["solved"]<=z0["n"] for v in policies)
        rows.append(textrow(name,z0["n"],"$-$","$-$",*[y[v]["solved"] for v in policies]))
    assert r["options"]["all"]["sequential"]["same"]==3638
    return rows,dict(steps=t["steps"],passages=parts,options=r["options"],desk=d["scores"],decision=r["gates"],gain=r["improved"])


def xfeedback(x):
    root="candidate-feedback/"
    get=lambda k:x.load(root+k+".json")
    pin=lambda k:x.pins[root+k+".json"]
    assert get("proof")["count"]==9
    k,a,b,p,w,h,s,r,z,d=map(get,("roster","open","relay","predict","write","timing","seal","result","recount","notices"))
    assert k["enough"] and all(m["roster"]==w["roster"]==pin("roster") for m in (a,b,p))
    for key in ("initial","order","grouping","steps","observed","total","trainable","seed","batch","learning_rate","padded_work"):
        assert a[key]==b[key]==p[key]
    for key,m in zip(("open","relay","predict"),(a,b,p)):
        assert w["fits"][key]==pin(key) and m["replayed"]
    assert p["teacher"]==w["full"]==x.pins["branch-reading/full.json"]
    assert p["masked_work"]==p["padded_work"] and p["teacher_work"]>p["padded_work"]
    assert w["course"]==p["course"]==x.pins["branch-reading/course.json"]
    assert s["write"]==h["write"]==d["write"]==pin("write")
    assert r["seal"]==pin("seal") and r["timing"]==pin("timing") and z["result"]==pin("result")
    assert not r["passed"] and z["confirmed"] and z["intervals"]==60 and not r["tests"]["c3"]["predictive_gain"]
    assert z["readings"]==sum(s["checked"].values())==w["replies"]==18*k["questions"]
    assert z["inference_calls"]==h["matched"]==128*3*5
    assert h["mode_order"]==["full","shared","open","relay","predict"]
    assert k["questions"]==r["sections"]["c3"]["n"]+r["sections"]["logic"]["n"]
    rows=[]
    for key,label in (("d","Dialogue"),("m","Mixed"),("c3","All C$^3$"),("logic","LogiQA")):
        section=r["sections"][key]
        marks=[]
        for mode in h["mode_order"]+["no_question","no_passage"]:
            y=section["arms"][mode]
            assert y["solved"]<=min(y["each"])<=section["n"] and not y["ties"] and not y["ink_failures"]
            marks.append(y["solved"])
        rows.append(textrow(label,section["n"],*marks))
    for i in [4,5]:
        a0=next(v for v in d["rows"] if v["number"]==i and v["face"]==0)
        for key in ("question","predict","relay"):
            x.image(root+"examples/"+str(i)+"-"+key+".png",a0["source"] if key=="question" else a0["arms"][key]["answer"])
    return rows,dict(tests=r["tests"],clock=h["stats"],contrasts={k:r["sections"][k]["contrasts"] for k in ("c3","logic")},notices=d["totals"],steps=p["steps"])


def xquoting(x):
    roots=["glyph-citations/","open-library/","quoted-labels/","visible-prefix/"]
    def group(i):
        prefix=roots[i]
        get=lambda k:x.load(prefix+k+".json")
        pin=lambda k:x.pins[prefix+k+".json"]
        run,masked,res,verification=map(get,("write","mask","result","recount"))
        assert verification["result"]==pin("result") and run["cost"]["memory.swap.peak"] in (0,"0")
        if i in (0,3):
            assert get("sealed")["write"]==pin("write")
            assert masked["sealed"]==pin("sealed") and get("review")["mask"]==pin("mask")
            assert res["review"]==pin("review")
        else:
            assert masked["write"]==pin("write") and res["mask"]==pin("mask")
        return run,res,masked["distinct"]
    (w,g,c1),(v,o,c2),(y,q,c3),(u,p,c4)=map(group,range(4))
    assert v["control"]==x.pins[roots[0]+"recount.json"] and y["previous"]==x.pins[roots[1]+"recount.json"]
    assert v["data"]==w["data"]==x.pins[roots[0]+"data.json"]
    assert w["counts"]["requests"]==v["counts"]["requests"]==128
    assert w["counts"]["opened"]*2==y["issued"]==236
    assert not g["decision"]["improvement"] and not o["advantage"] and not q["accepted"]
    rows=[]
    for tag,head in (("sign","Scripts"),("word","Word origins")):
        a,b,d=(j["pools"][tag] for j in (g,o,q))
        assert a["entries"]==32
        for mode,label in (("original","Mixed"),("ink","Mixed with Ink")):
            h=a["methods"][mode]
            t=h["actual"]
            assert t["n"]==64 and h["review"]["n"]==16
            rows.append(textrow(head,label,t["whole"],t["both"],h["review"]["joint"]))
        t=a["methods"]["original"]["actual"]
        assert b["mixed"]["doubles"]["whole"]==t["both"] and b["mixed"]["singles"]["whole"]==t["whole"]
        j=b["first"]
        assert b["wins"]-b["losses"]==j["doubles"]["whole"]-t["both"]
        assert all(j["singles"]["ordered"]==row["exact_pictures"] for row in q["counts"][tag].values())
        rows.append(textrow(head,"Pictures first",j["singles"]["whole"],j["doubles"]["whole"],j["joined"]))
    z=p["estimates"]
    assert z["address_pass"] and not z["dependence_pass"]
    d=z["direction"]
    for series in d.values():
        assert series["resolved"]==series["explicit"] and series["ties"]==0
        assert series["both"]+series["forward_only"]+series["reverse_only"]+series["neither"]==series["resolved"]
    sample=x.load(roots[1]+"browser/check.json")["example"]
    assert sample["answer"]["trace"]["prefix"]["actions"]==[1,2,0]
    assert sample["answer"]["stop"]=="close" and sample["sheet"]["title"]=="山"
    x.image(roots[1]+"browser/answer.png",sample["packet"]["answer.png"])
    return rows,dict(glyphs=g["decision"],caption=q["pools"],subset=z["all"],directions=d,displays=[c1,c2,c3,c4],wall=[j["cost"]["wall_s"] for j in (w,v,y,u)])


def xbranchreading(x):
    root="branch-reading/"
    get=lambda k:x.load(root+k+".json")
    pin=lambda k:x.pins[root+k+".json"]
    assert get("proof")["count"]==13
    k,t,a,b,w,h,s,r,z=map(get,("roster","course","shared","full","write","timing","seal","result","recount"))
    assert k["enough"] and t["roster"]==w["roster"]==pin("roster")
    assert t["inputs"]==k["training"] and a["course"]==b["course"]==w["course"]==pin("course")
    for key in ("initial","order","grouping","steps","observed","total","trainable","seed","batch","learning_rate"):
        assert a[key]==b[key]
    assert a["replayed"] and b["replayed"] and a["observed"]==3*t["positions"]
    assert w["shared"]==pin("shared") and w["full"]==pin("full")
    assert h["write"]==s["write"]==pin("write") and r["timing"]==pin("timing")
    assert r["seal"]==pin("seal") and r["passed"]==all(r["tests"].values())
    assert r["faster"]==(h["stats"]["intervals"]["repeat"]["ci"][0]>1)
    assert r["seed"]==h["seed"]==20270109 and r["draws"]==h["draws"]==10000
    assert z["result"]==pin("result") and z["confirmed"]
    assert z["readings"]==w["replies"]==sum(s["checked"].values())==14*k["requests"]
    assert z["inference_calls"]==h["matched"]==1152
    sect=r["sections"]
    assert k["requests"]==sect["all"]["n"]==z["questions"]==sect["d"]["n"]+sect["m"]["n"]==sect["absent"]["n"]+sect["present"]["n"]
    assert k["groups"]==sect["all"]["articles"]
    rows=[]
    for key,label in (("d","Dialogue"),("m","Mixed"),("all","All"),("present","Present"),("absent","Absent")):
        group=sect[key]
        counts=[]
        for mode in ("full","shared","repeat","both","no_question","no_passage"):
            v=group["arms"][mode]
            assert v["solved"]<=min([*v["each"],v["index_both"]])<=group["n"]
            counts.append(v["solved"])
        rows.append(textrow(label,group["n"],*counts))
    demos=get("exchange")
    assert demos["proof"]==pin("recount") and len(get("notices"))==8
    assert len(demos["forms"])==32 and all(x["verified"] for x in demos["forms"])
    for q in demos["forms"]:
        assert digest(x.pool/root/"notices"/q["key"]/"answer.png")==q["files"]["answer.png"]
    return rows,dict(correct=sect["all"]["arms"],tests=r["tests"],clock=h["stats"],questions=k["requests"],checks=sect["all"]["checks"],training=t["images"],steps=b["steps"],faster=r["faster"],passed=r["passed"])


def xorderedaxes(x):
    p="ordered-axes/"
    get=lambda k:x.load(p+k+".json")
    pin=lambda k:x.pins[p+k+".json"]
    f,a,w,u,s,r,v=(get(k) for k in ("fit","restore","write","replay","sealed","result","recount"))
    assert get("proof")["count"]==11 and a["passed"] and a["fit"]==pin("fit")
    assert w["inputs"]==s["inputs"]==pin("data") and s["write"]==u["write"]==pin("write")
    assert s["replay"]==pin("replay") and r["sealed"]==pin("sealed") and r["photos"]==pin("photos")
    assert v["result"]==pin("result") and v["passed"] and r["recommend"]==all(r["tests"].values())
    assert (r["seed"],r["draws"])==(1261230,10000) and v["natural"]==r["natural"]["inputs"]
    a=r["totals"]
    n=a["text/raw"]["questions"]
    assert 8*40<=n<=8*64 and v["moved"]==r["natural"]["moved"]
    rows=[]
    for key,name in (("square","Grid"),("jpeg","Degraded"),("proportional","Ordinary")):
        z=r["views"][key]
        assert z["n"]==2*n
        row=[name]
        for k in ("raw","forced","ridge","automatic"):
            e=a[key+"/"+k]
            assert n==e["questions"] and e["pairs"]<=min(e["forward"],e["reverse"])
            row.append(e["pairs"])
        rows.append(textrow(*row,z["positive"],z["shifted"],z["rotated"]))
    return rows,dict(inputs=n,parameters=f["parameters"],text=a["text/raw"]["pairs"],recommend=r["recommend"],comparisons=r["intervals"],natural=r["natural"],counts=[v["physical"],v["reply_checks"]])


def xlatecuts(x):
    g=lambda a:x.load(a+".json")
    pin=lambda a:x.pins[a+".json"]
    y=lambda k:"late-cuts/"+k
    p,t,r=[g(y(k)) for k in ("plan","calls","result")]
    b,o=[g("quote-desk/"+k) for k in ("whole","empty")]
    assert r["prior"]==pin("ink-span/cost")
    assert t["plan"]==pin(y("plan")) and r["calls"]==pin(y("calls"))
    assert p["trial"]==t["trial"]==pin(y("queued"))
    assert t["proof"]==r["proof"]==pin("whole-intervals/recount")
    assert r["tests"]["concurrent"]["same"]==r["tests"]["joined"]["same"]==3300
    assert r["tests"]["concurrent"]["nonidentical"]==0 and r["tests"]["joined"]["nonidentical"]==321
    assert r["primary"]==p["primary"]=="concurrent"
    assert r["metrics"]["concurrent"]["option"] and not r["metrics"]["joined"]["option"]
    assert all(d["calls"]==20 and d["replayed"] for d in (b,o))
    assert b["counts"]==dict(first=3,second=4,edit=2,missing=0)
    assert o["counts"]==dict(first=3,second=4,edit=3,missing=4)
    rows=[]
    for k,name in [("base","Ordinary"),("concurrent","Concurrent"),("joined","Padded replay")]:
        m=r["metrics"][k]
        test=m["metrics"]["all"]
        assert r["clocks"][k]["same"]==384 and m["same_device"] and not m["speed_100"]
        assert abs(test["vs_plane"]["total"]-t["elapsed"][k][m["middle"]])<1e-10
        a=test["vs_plane"]
        rows.append(textrow(name,format(a["total"],".3f"),format(m["joules"],".1f"),format(a["estimate"],".2f")," to ".join(format(v,".2f") for v in a["interval"])))
    return rows,dict(arm=r["metrics"]["concurrent"],user_cases=[b["counts"],o["counts"]])


def xscreenglass(x):
    sg="screen-glass/"
    rc="source-cuts/"
    get=lambda f,k:x.load(f+k+".json")
    pin=lambda f,k:x.pins[f+k+".json"]
    old,check,fit=[get(sg,u) for u in ("result","recount","fit")]
    out,seal,r,q=[get(rc,u) for u in ("outputs","seal","result","recount")]
    assert check["matched"] and check["result"]==pin(sg,"result") and check["responses"]==1664
    assert check["shading"]["changed"]==0 and fit["steps"]==4096 and fit["marks"]==6291456
    assert not old["supported"] and not old["parity"]
    assert q["matched"] and q["responses"]==640 and q["result"]==pin(rc,"result")
    assert r["seal"]==pin(rc,"seal") and seal["outputs"]==pin(rc,"outputs")
    assert seal["unchanged_decisions"]==out["n"]==640 and r["previous"]==pin(sg,"recount")
    assert q["paired"]==r["paired"]
    assert old["totals"]["adapted"]==r["totals"]["previous"]
    rows=[]
    for arm,title in [("basic","Initial eye"),("previous","Adapted"),("source","Source cuts"),("plane","Plane")]:
        rec=(old if arm=="basic" else r)["totals"][arm]
        s,m,p=(rec["views"][u] for u in ("sans","ming","reference"))
        assert s["questions"]==m["questions"]==p["questions"]==128
        rows.append(textrow(title,s["possible"] if arm!="plane" else "--",s["correct"],m["possible"] if arm!="plane" else "--",m["correct"],p["correct"],rec["success"]))
    return rows,dict(repeated=r["paired"],glass=old["difference"],decision=r["option"])


def xemptyinterval(x):
    f="empty-interval/"
    get=lambda k:x.load(f+k+".json")
    pin=lambda k:x.pins[f+k+".json"]
    z,t,p,u,m,v,r,c=(get(k) for k in ("proof","course","fit","thresholds","pictures","vision","result","recount"))
    assert c["matched"] and c["result"]==pin("result") and c["qualified"]==r["qualified"]
    assert r["fit"]==v["fit"]==u["fit"]==m["fit"]==pin("fit")
    assert r["policy"]==v["policy"]==pin("thresholds") and not u["development_joined"]
    assert u["state"]==p["state"] and u["thresholds"]==c["thresholds"]
    assert t["views"]==9200 and t["replay_photos"]==4600 and t["negative_photos"]==2586
    assert p["steps"]==1725 and p["total"]==85836590 and z["count"]==9
    rows=[]
    for k,label in (("original","Prior"),("always","Always"),("confidence","Confidence"),("zero","Zero"),("empty","Empty")):
        q=r["primary"]["metrics"][k]
        assert q["positive"]+q["negative"]==v["requests"]
        rows.append(textrow(label,q["exact"],q["refused"],q["issued"],q["right"],format(q["balanced"]*100,".1f")))
    return rows,dict(decision=r["checks"],contrasts=r["primary"]["contrasts"],thresholds=c["thresholds"])


def xwholeintervals(x):
    d="whole-intervals/"
    get=lambda k:x.load(d+k+".json")
    pin=lambda k:x.pins[d+k+".json"]
    r,c,a,b,s,v,t,q=(get(k) for k in ("result","recount","point","whole","closed","vision","course","proof"))
    assert c["matched"] and c["result"]==pin("result") and c["checks"]["responses"]==6600
    assert r["closed"]==pin("closed") and s["vision"]==pin("vision")
    assert v["point"]==pin("point") and v["whole"]==pin("whole")
    assert a["course"]==b["course"]==pin("course") and t["views"]==60422 and t["positions"]==21891287
    assert q["count"]==9 and all(a[k]==b[k] for k in ("initial","order","random_final","dropout_final","seed","learning_rate"))
    assert a["steps"]==b["steps"]==11331 and a["total"]==b["total"]==r["parameters"]==85836590
    assert sum(d["admitted"] for d in t["counts"].values())==46420
    assert sum(d["competition"] for d in t["counts"].values())==56840
    rows=[]
    for key,title in [("plane","Plane"),("previous","Prior"),("point_normal","Endpoints"),("whole_normal","Intervals")]:
        p,h=(r["corpora"][d]["all"][key] for d in ("novels","exams"))
        rows.append(textrow(title,p["pages"],p["total"],p["question_both"],h["pages"],h["total"],h["question_both"]))
    return rows,dict(qualified=r["qualified"],tests=r["tests"],paired={k:v["paired"] for k,v in r["corpora"].items()})


def xinkspan(x):
    folder="ink-span/"
    get=lambda k:x.load(folder+k+".json")
    pin=lambda k:x.pins[folder+k+".json"]
    d,p,s,v,h,r,m,w,y=(get(k) for k in ("direct","predict","course","vision","closed","result","recount","cost","desk"))
    assert all(d[k]==p[k] for k in ("initial","steps","sizes","random_final","order","total","course"))
    assert d["steps"]==4365 and d["sizes"]==[23266]*3 and d["course"]==pin("course") and s["scan"]==pin("scan")
    assert v["direct"]==pin("direct") and v["predict"]==pin("predict") and v["n"]==8800
    assert h["vision"]==pin("vision") and r["closed"]==pin("closed") and m["result"]==pin("result")
    assert m["matched"] and m["checks"]["responses"]==v["n"] and not m["qualified"]
    assert r["parameters"]==p["total"]==sum(p[k]["saved"] for k in ("optical","context"))==85836590
    assert get("proof")["modules"]["research/formal/InkSpan.lean"]["count"]==7
    assert w["recount"]==y["recount"]==pin("recount")
    assert w["plane"]==pin("clock-plane") and w["compact"]==pin("clock-compact")
    assert w["clocks"]["all"]["reads"]==128 and not w["speed_100"]
    for j,q in enumerate(y["examples"][:2]):
        assert (q["i"],q["j"],q["correct"])==(0,j,bool(j))
        x.image(folder+"desk/1-"+str(j+1)+"/answer.png",q["files"]["answer.png"])
    rows=[]
    for arm,label in (("plane","Plane"),("ancestor_normal","Original encoder"),("direct_normal","Direct fit"),("predict_normal","Latent prediction"),("hard_normal","Single optical class")):
        a,b=(r["corpora"][k]["all"][arm] for k in ("novels","exams"))
        rows.append(textrow(label,a["pages"],a["total"],b["pages"],b["total"]))
    assert all(c["all"]["predict_"+q]["total"]==0 for c in r["corpora"].values() for q in ("no_question","no_passage"))
    assert [r["corpora"][k]["all"]["predict_normal"]["pages"] for k in ("novels","exams")]==[36,9]
    return rows,dict(parameters=p["total"],ratio=r["nominal_ratio"],decision=r["tests"],clocks=w["clocks"],energy=w["board_j"],fit=[d["cost"]["wall_s"],p["cost"]["wall_s"]])


def xfieldalphabet(x):
    p="field-alphabet/"
    get=lambda k:x.load(p+k+".json")
    pin=lambda k:x.pins[p+k+".json"]
    w,s,r,t=(get(k) for k in ("write","sealed","result","recount"))
    assert w["replay"]==pin("replay") and s["write"]==pin("write") and s["counts"]==w["counts"]
    assert r["sealed"]==pin("sealed") and t["result"]==pin("result") and t["passed"]
    assert (r["seed"],r["draws"])==(1261229,10000) and t["decision"]==r["decision"]
    assert get("proof")["modules"]["research/formal/FieldAlphabet.lean"]["count"]==10
    rows=[]
    for k,label in (("sign","Characters"),("word","Words")):
        a=r["by_domain"][k]["arms"]
        assert r["by_domain"][k]["questions"]==384
        assert (a["page"]["paired"],a["page_given"]["paired"])==((53,101) if k=="sign" else (26,27))
        for mode,name in (("page","Page"),("ordinary","First title"),("fixed","Fixed"),("ink","Visual"),("page_given","Page given"),("fixed_given","Fixed given"),("given","Visual given"),("shift","Shifted")):
            b=a[mode]
            hit=b["paired"]
            assert hit==t["paired"][k][mode] and 0<=hit<=128
            rows.append(textrow(label if mode=="page" else "",name,hit,b["type_only"]["whole"],b["picture_only"]["whole"]))
    return rows,dict(decision=r["decision"],exposure=r["exposure"],logical=t["logical"],contrasts={k:t["contrasts"] for k,t in r["by_domain"].items()})


def xquestionlikelihood(x):
    p="question-likelihood/"
    get=lambda k:x.load(p+k+".json")
    pin=lambda k:x.pins[p+k+".json"]
    f,h,w,s,r,v=(get(k) for k in ("fit","rank","write","sealed","result","recount"))
    assert h["fit"]==pin("fit") and w["rank"]==s["rank"]==pin("rank")
    assert s["write"]==pin("write") and s["verified"] and v["passed"]
    assert r["sealed"]==pin("sealed") and v["result"]==pin("result")
    assert f["examples"]==11264 and v["score_vectors"]==2560 and s["cases"]==640
    assert (r["seed"],r["draws"])==(1261228,10000) and v["recommend"]==r["recommend"]
    assert get("proof")["count"]==8
    rows=[]
    for group,label in (("en","English"),("zh","Chinese"),("book","Entries"),("pooled","Total")):
        stat=r["libraries"][group]
        row=stat["measured"]
        assert row["joint"]["pairs"]<=row["hybrid"]["pairs"]
        rows.append(textrow(label,stat["pages"],*(row[k]["pairs"] for k in ("adjusted","single","unigram","likelihood","hybrid","previous","joint","given"))))
    return rows,dict(libraries=r["libraries"],success=r["recommend"],context=r["context"],fitted=f["bytes"])


def xatlasbrowser(x):
    p="atlas-browser/"
    def f(k):
        return x.load(p+k+".json")
    def pin(k):
        return x.pins[p+k+".json"]
    d,w,r,u=(f(k) for k in ("build","issued","result","gestures"))
    assert d["fit"]==u["fit"]==x.pins["point-and-read/fit.json"] and d["verified"]
    assert w["build"]==pin("build") and r["issued"]==pin("issued") and u["result"]==pin("result")
    assert w["reservation"]==x.pins["point-and-read/reservation.json"]
    assert r["audit"]==x.pins["point-and-read/audit.json"]
    assert w["questions"]==2112 and r["photos"]==1536 and not w["network_after_start"] and not u["after_start"]
    assert digest(x.pool/(p+"outcomes.jsonl.gz"))==r["ledger"] and digest(x.pool/(p+"differences.json"))==r["differences"]
    rows=[]
    for key,name in [("standard","Standard"),("serif","Serif"),("erased","Title removed"),("typed","Typed")]:
        v=r["measures"][key]
        assert v["n"]==(384 if key=="erased" else 576)
        rows.append(textrow(name,v["n"],v["same_strip"],v["same_caption"],v["same_frames"],v["match"],v["issued"]))
    assert len(u["outputs"])==14 and u["versions"]==2
    for sample in u["outputs"]:
        if sample["digests"]:
            prefix=x.pool/(p+"screens/"+sample["key"])
            assert digest(prefix.with_suffix(".eqg"))==sample["packet"]
            assert digest(prefix.parent/(prefix.name+"-reply.png"))==sample["png"]
    return rows,dict(result=r["checks"],bytes=d["sizes"],observed=r["timings"],startup=w["startup"],native=r["verified_packets"],streams=u["independent_streams"])


def xpointreading(x):
    p="point-and-read/"
    def obtain(k):
        return x.load(p+k+".json")
    def pin(k):
        return x.pins[p+k+".json"]
    d,v,c,t,w,b,z,r,a,e=(obtain(k) for k in ("reservation","reproduction","data","fit","compact","original","sealed","result","audit","examples"))
    assert obtain("proof")["count"]==8 and v["reservation"]==pin("reservation")==c["reservation"]
    assert v["verified"] and c["reproduction"]==pin("reproduction") and t["data"]==pin("data")
    assert c["examples"]==c["distinct"]==49152 and t["parameters"]==247430 and t["exposures"]==8*c["examples"]==t["updates"]*96
    assert w["fit"]==b["fit"]==z["fit"]==pin("fit") and z["verified"]
    assert z["pins"]==dict(compact=pin("compact"),original=pin("original"))
    assert r["sealed"]==pin("sealed") and a["result"]==pin("result") and e["audit"]==pin("audit")
    assert r["observations"]==w["observations"]==b["observations"]==a["views"]==1536
    assert len(d["people"])==r["families"]==96 and r["passed"]==a["passed"]==all(r["checks"].values())
    assert a["verified"] and a["max_error"]<1e-10
    assert digest(x.pool/(p+"outcomes.jsonl.gz"))==r["ledger"]
    rows=[]
    for k,label in [("original","Earlier"),("compact","Pointer"),("single","One point"),("old_list","List"),("old_title","Title"),("supplied","Given")]:
        cells=[label]
        for language in ("en","zh"):
            q=r["performance"][language]
            first,second=[q["views"][mode]["scores"][k]["both"] for mode in ("standard","serif")]
            assert q["all_four"][k]==a["all_four"][language][k]<=min(first,second)<=96
            cells.extend([first,second,q["all_four"][k]])
        rows.append(textrow(*cells))
    examples=[]
    for j in e["chosen"]["en-gain"]:
        entry=e["cases"][str(j)]
        arm=entry["arms"]["compact"]
        assert arm["hit"] and arm["cells"]==entry["expected"]
        prefix=p+"examples/"+entry["directory"]+"/compact/"
        x.image(prefix+"answer.png",arm["files"]["answer.png"])
        assert digest(x.pool/(prefix+"answer.eqg"))==arm["files"]["answer.eqg"]
        examples.append(entry["fields"])
    assert len(examples)==2 and examples[0]==examples[1][::-1]
    return rows,dict(performance=r["performance"],costs=r["timings"],checks=r["checks"],fit=t["parameters"],sample=examples)


def xlocallessons(x):
    p="local-lessons/"
    get=lambda k:x.load(p+k+".json")
    pin=lambda k:x.pins[p+k+".json"]
    d,f,a,t,w,s,r,v=(get(k) for k in ("data","first","audit","terminal","writing","sealed","result","recount"))
    assert d["ready"] and d["input_files"]==get("checkout")["installed"]==511
    assert t["recovery"]["original_exit"]==1 and t["recovery"]["peak_mib_floor"]==19424 and t["joules"] is None
    assert t["learned"]==81920 and t["repeated"] and t["completed"]
    assert t["predecessor"]==pin("audit") and a["predecessor"]==pin("first")
    assert f["data"]==a["data"]==t["data"]==w["data"]==s["data"]==pin("data")
    assert w["terminal"]==s["terminal"]==pin("terminal")
    assert s["writing"]==pin("writing") and s["passed"]
    assert r["sealed"]==pin("sealed") and v["result"]==pin("result") and v["passed"]
    assert r["results"]["improved"]==v["improved"] and v["packets"]==8*r["tables"]==w["count"]
    assert (r["seed"],r["draws"])==(1200491,10000) and v["intervals"]==6
    rows=[]
    q=r["results"]["answer"]
    b=r["results"]["pair"]
    groups=r["groups"]
    stops=r["stops"]
    assert q["n"]==2*b["n"]==2*r["tables"]==groups["cell"]["n"]+groups["other"]["n"]
    for k,label in (("original","Original"),("plane","Plane"),("local","Continued"),("exchanged","Other table")):
        yes,no=(groups[a]["correct"][k] for a in ("cell","other"))
        n=q["correct"][k]
        assert n==yes+no and n>=2*b["correct"][k]
        rows.append(textrow(label,n,b["correct"][k],yes,no,stops[k]["complete"],stops[k]["cap"]))
    rows.append(textrow("Total",q["n"],b["n"],groups["cell"]["n"],groups["other"]["n"],q["n"],q["n"]))
    return rows,dict(steps=t["summary"]["step"],checks=t["repeated"],comparisons=r["results"],score=v["improved"])


def xnamedforms(x):
    p="named-drawings/"
    f=lambda k:x.load(p+k+".json")
    sig=lambda k:x.pins[p+k+".json"]
    s,d,t,r,g,a,e=(f(k) for k in ("reservation","data","fit","answers","result","audit","specimens"))
    assert f("proof")["count"]==13 and len(s["panel"])==g["families"]==48 and len(s["keys"])==6
    assert d["reservation"]==sig("reservation") and d["examples"]==24576 and t["data"]==sig("data")
    assert t["updates"]*96==t["exposures"]==8*d["examples"]
    assert r["fit"]==sig("fit") and g["answers"]==sig("answers") and a["result"]==sig("result")
    assert e["audit"]==sig("audit") and a["lattices"]==384 and a["max_discrepancy"]<1e-11
    assert g["observations"]==a["observations"]==r["observations"]==4*len(s["panel"])
    assert sum(q["opening"] for q in g["languages"].values())==g["input"]
    rows=[]
    for k,name in [("general","General"),("greedy","Greedy"),("named","Summed"),("supplied","Page given"),("serif","Serif, page given")]:
        fields=[name]
        for lang in ["en","zh"]:
            row=g["languages"][lang]["scores"][k]
            assert row["both"]==a["measures"][lang]["both"][k]
            assert 2*row["both"]<=row["hits"]<=row["issued"]<=96
            fields.extend([row["hits"],row["both"],row["reversed"]])
        rows.append(textrow(*fields))
    for sample in e["horse"].values():
        x.image(p+"examples/"+sample["stem"]+".png",sample["png"])
        assert digest(x.pool/(p+"examples/"+sample["stem"]+".eqg"))==sample["packet"]
    assert g["improvement"]==all(q["contrast"]["interval"][0]>0 for q in g["languages"].values())
    return rows,dict(opened=g["input"],languages=g["languages"],declared=g["improvement"],eligible=g["eligible"],fit=t["parameters"],cost=t["cost"],world=r["backbone"],horse=g["example"])


def xpagebudget(x):
    p="page-budget/"
    get=lambda k:x.load(p+k+".json")
    pin=lambda k:x.pins[p+k+".json"]
    d,e,c,w,s,g,r=(get(k) for k in ("data","edition","checked","writing","closed","result","recount"))
    assert d["observations"]==w["answers"]==s["answers"]==r["cells"]==640
    assert s["writing"]==pin("writing") and s["rows"]==w["rows"]
    assert e["model"]==s["data"]==w["data"]==pin("data") and c["edition"]==pin("edition")
    assert w["checkout"]==pin("checked")
    assert g["sealed"]==pin("closed") and r["result"]==pin("result")
    assert d["installed"]==509 and get("proof")["count"]==11 and r["intervals"]==4
    assert d["paper"]=="78fa3d67468a544ef39e56a4d5f1721c6976c9c786996b4f1954fecd4730b3f4"
    n=g["questions"]
    assert d["questions"]==n==4*g["pages"]==64
    rows=[]
    for k,name in (("original","Original"),("ink","Ink"),("edges","Margins"),("packed","All gaps"),("large","Larger view")):
        row=g["statistics"][k]
        assert row["en"]+row["zh"]==row["both"]<=min(row["original"],row["edited"])<=n
        assert row["both"]==sum(v["both"] for v in row["by_page"])
        rows.append(textrow(name,row["original"],row["edited"],row["both"],row["en"],row["zh"],row["changed"],row["capped"],f'{row["positions"]/(2*n):.1f}'))
    assert r["favourable"]==g["favourable"]
    return rows,dict(pages=g["pages"],comparisons=g["contrast"],internal=g["internal_gain"],passed=g["favourable"],seconds=w["questions_s"],whole=c["requests"])


def xunseenexams(x):
    p="unseen-exams/"
    get=lambda k:x.load(p+k+".json")
    sha=lambda k:x.pins[p+k+".json"]
    a,b,w,h,r,v=(get(k) for k in ("reservation","reproduction","reading","sealed","result","recount"))
    n=a["documents"]; chosen=w["chosen"]; t=r["total"]
    assert b["reservation"]==h["reservation"]==sha("reservation") and b["verified"]
    assert w["source"]==sha("reproduction") and h["reading"]==sha("reading")
    assert h["verified"] and not h["labels_read"] and r["ledger"]==h["ledger"]
    assert r["sealed"]==sha("sealed") and v["result"]==sha("result") and v["verified"]
    assert w["selection"]==x.pins["whole-passage/recount.json"] and chosen==x.load("whole-passage/recount.json")["local"]
    assert r["seed"]==1261229 and r["draws"]==10000
    assert n>=16 and n==t["documents"]==v["documents"]==w["documents"]==b["documents"]==h["documents"]
    assert n==sum(g["documents"] for g in r["genres"].values())
    assert r["passed"]==v["passed"]==all(t["checks"].values()) and v["reader"]==chosen
    assert n*(18 if chosen=="plane" else 22)==v["outputs"]==w["calls"]==h["calls"]
    rows=[]
    for k in dict.fromkeys(("original","plane",chosen)):
        item=t["visual"][k]; g=item["fixed_cells"]; z=item["proportional"]
        assert g["questions"]==z["questions"]==n*2
        assert sum(m["visual"][k]["all_four"] for m in r["genres"].values() if m["documents"])==item["all_four"]
        rows.append(textrow(k.title(),g["hit"],z["hit"],item["same_question_both_prints"],g["both"],z["both"],item["all_four"],z["repeated"]))
    q=t["typed"]
    rows.append(textrow("Text", "--", q["hit"], "--", "--", q["both"], "--", q["repeated"]))
    return rows,dict(passages=n,choice=chosen,report=t,by_genre=r["genres"],intervals=v["intervals"],passage_check=r["passed"])


def xwholepassage(x):
    p="whole-passage/"
    get=lambda k:x.load(p+k+".json")
    sha=lambda k:x.pins[p+k+".json"]
    d,t,f,s,g,r=(get(k) for k in ("data","trial","fit","sealed","result","recount"))
    assert get("proof")["count"]==9
    assert d["training"]==r["training"]["questions"]==f["totals"]["questions"]
    assert d["actions"]==f["totals"]["labels"]==r["training"]["actions"]
    assert f["first_verified"] and t["passed"] and f["distinct"]==2
    assert f["trial"]==sha("trial") and t["data"]==f["data"]==s["data"]==sha("data")
    assert r["passed"] and s["closed"] and not s["labels_read"]
    assert r["result"]==sha("result") and g["sealed"]==sha("sealed")
    assert s["fit"]==sha("fit") and g["seed"]==1261229 and g["draws"]==10000
    assert r["maximum_drift"]<1e-10 and r["comparisons"]==18
    assert r["passages"]==g["passages"]==d["passages"]==182
    assert s["records"]==12*d["passages"]+1536==r["rows"]
    assert g["decision"]["local"]==r["local"] and g["decision"]["passed"]==r["primary"]
    rows=[]
    for k,label in (("plane","Plane"),("mean","Mean"),("tilt","Tilt")):
        w=get("write-"+k)
        assert sha("write-"+k)==s["writes"][k] and w["fit"]==sha("fit") and w["cases"]==d["requests"]
        a=g["results"][k]; h=a["normal"]["counts"]
        er=[max(a[era]["counts"][t] for t in ("fixed_cells","proportional")) for era in ("no_question","no_passage")]
        assert sum(v["passage"] for v in a["normal"]["by_book"].values())==h["passage"]
        rows.append(textrow(label,*(h[key] for key in ("fixed_cells","proportional","both_prints","grid_pair","proportional_pair","passage")),*er))
    return rows,dict(assignment=g["comparisons"],decisions=g["decision"],steps=f["steps"],reading=g["results"],replayed=r["rows"])


def xnovelpages(x):
    root="novel-pages/"
    read=lambda k:x.load(root+k+".json")
    pin=lambda k:x.pins[root+k+".json"]
    new,d,base,plane,c,r,z=map(read,("reserve","data","write-original","write-plane","sealed","result","recount"))
    n=new["panels"]
    assert new["admitted"] and 64<=n<=192 and d["cases"]==4*n and d["reserve"]==pin("reserve")
    assert plane["data"]==base["data"]==pin("data") and c["writes"]=={m:pin("write-"+m) for m in ("original","plane")}
    assert z["passed"] and z["result"]==pin("result") and r["sealed"]==pin("sealed") and c["closed"]
    assert z["decisions"]==c["records"]==n*28 and z["intervals"]==54 and r["seed"]==1261227
    assert r["assessment"]["recommend"]==z["recommend"] and z["max_error"]<1e-10
    labels=("fixed_cells","proportional","both_prints","grid_pair","proportional_pair","passage")
    rows=[]
    for k,method in (("raw_original","Original"),("raw_plane","Plane"),("flow_original","Original + Flow"),("flow_plane","Plane + Flow"),("shortest","Shortest"),("no_question","Erase question"),("no_passage","Erase passage")):
        t=r["counts"][k]
        rows.append(textrow(method,*(t[j] for j in labels)))
    issued=x.load("passage/release.json")
    repeated=x.load("passage/verify.json")
    assert issued["prior"]==pin("recount") and repeated["sealed"]==pin("sealed")
    assert repeated["release"]==x.pins["passage/release.json"] and repeated["passed"]
    assert repeated["sample"]==4*n==sum(repeated["matches"].values())
    assert not any(repeated["examples"].values())
    assert issued["examples"]["first"]["answer"]==issued["examples"]["second"]["answer"]=="西门"
    assert round(repeated["median_s"],3)==0.657
    return rows,dict(n=n,counts=r["counts"],contrasts=r["paired"],interaction=r["interaction"],decision=r["assessment"],works=r["works"],passage=repeated["median_s"])


def xconcordance(x):
    stem="glyph-concordance/"
    read=lambda k:x.load(stem+k+".json")
    pin=lambda k:x.pins[stem+k+".json"]
    r,z,y=map(read,("result","recount","compact"))
    assert z["result"]==pin("result") and z["passed"] and r["sealed"]==pin("sealed")
    assert z["intervals"]==32 and z["cases"]==640 and y["queries"]==640 and y["passed"]
    assert y["recount"]==pin("recount") and len(y["measurements"])==10
    assert r["draws"]==10000 and r["seed"]==1261211
    assert read("proof")["count"]==8
    lines=[]
    for k,title in (("en","English"),("zh","Chinese"),("book","Entries"),("pooled","Total")):
        b=r["libraries"][k]
        a=b["measured"]
        lines.append(textrow(title,b["pages"],*(a[v]["pairs"] for v in ("adjusted","single","reverse","note","hybrid","previous","joint","given"))))
    return lines,dict(outcomes=r["libraries"],timing=y["medians"],bytes=y["encoded_bytes"],passed=r["recommend"],order=r["order"])


def xanswerextent(x):
    stem="answer-extent/"
    read=lambda k:x.load(stem+k+".json")
    pin=lambda k:x.pins[stem+k+".json"]
    f,r,q=map(read,("fit","result","recount"))
    assert f["trial"]==pin("trial") and f["reentry"]==pin("reentry")
    assert q["result"]==pin("result") and q["passed"] and r["sealed"]==pin("sealed")
    assert read("proof")["count"]==8 and q["eligible"]==r["eligible"] and q["max_error"]<1e-10
    m=r["measures"]
    assert m["seed"]==1200485 and m["draws"]==10000 and q["reserved"]==7*384
    lines=[]
    for name,what in (("original","Original"),("initial","First reply"),("complete","New instruction"),("visible","Instruction and reply"),("alone","Trained alone"),("own","Trained with own reply"),("exchanged","Trained with other reply")):
        b=m["tally"][name]
        short=m["revisions"][name]["short"]
        u=r["pilot"].get(name,{}).get("scores",{}).get("proportional/normal")
        lines.append(textrow(what,b["fixed_cells"],b["proportional"],b["both"],b["article"],short,u["complete"] if u else "--"))
    return lines,dict(measures=m,pilot=r["pilot"],eligible=r["eligible"],trainable=f["trainable"])


def xsecondlook(x):
    stem="second-look/"
    read=lambda k:x.load(stem+k+".json")
    pin=lambda k:x.pins[stem+k+".json"]
    f,r,q=map(read,("fit","result","recount"))
    assert f["replay"] and f["parameters"]==6861 and len(f["epochs"])==5
    assert q["result"]==pin("result") and q["passed"] and r["sealed"]==pin("sealed")
    assert q["intervals"]==6 and q["locations"]==960 and q["decisions"]==2496 and q["books"]==24
    assert read("proof")["count"]==8 and r["earlier_identical"]==384
    assert r["seed"]==1200484 and r["draws"]==10000
    lines=[]
    for k,label in (("full","Page"),("last","Final band"),("predicted","Predicted band")):
        u=r["evaluated"]["scores"][k]
        row=[]
        for v in ("end","first"):
            by=u["by"][v]
            row.extend((by["fixed_cells"]["hits"],by["proportional"]["hits"],by["four"]))
        assert u["correct"]==row[0]+row[1]+row[3]+row[4]
        lines.append(textrow(label,*row,u["eight"]))
    return lines,dict(r["evaluated"],eligible=r["eligible"],coverage=r["coverage"],pilot=r["pilot"])


def xpagebackground(x):
    stem="page-centering/"
    read=lambda k:x.load(stem+k+".json")
    pin=lambda k:x.pins[stem+k+".json"]
    fit,rank,write,seal,r,z,proof=(read(k) for k in ("fit","rank","write","sealed","result","recount","proof"))
    assert z["result"]==pin("result") and z["passed"] and z["intervals"]==16 and z["cases"]==640
    assert proof["count"]==8 and rank["fit"]==pin("fit") and rank["quarters"]==fit["quarters"]
    assert r["draws"]==10000 and r["seed"]==1261206 and r["sealed"]==pin("sealed")
    assert seal["write"]==pin("write") and write["rank"]==pin("rank") and seal["verified"]
    assert z["recommend"]==r["recommend"] and fit["calibration"]==576
    matched=read("unchanged")
    assert matched["recount"]==pin("recount") and matched["grades"]==r["ledger"]
    for k,row in r["libraries"].items():
        assert row["measured"]["joint"]["pairs"]==matched["libraries"][k]["counts"]["common"]["pairs"]
    lines=[]
    for name,title in (("en","English"),("zh","Chinese"),("book","Entries"),("pooled","All")):
        u=r["libraries"][name]
        a=u["measured"]
        assert a["adjusted"]["pairs"]-a["raw"]["pairs"]==u["changes"]["adjusted-raw"]["gains"]-u["changes"]["adjusted-raw"]["losses"]
        lines.append(textrow(title,u["pages"],*[a[col]["pairs"] for col in ("raw","unit","reference","adjusted","previous","joint","given")]))
    return lines,dict(libraries=r["libraries"],admission=r["recommend"],quarters=fit["quarters"])


def xpagealphabet(x):
    stem="page-alphabet/"
    read=lambda k:x.load(stem+k+".json")
    pin=lambda k:x.pins[stem+k+".json"]
    first,second,seal,r,q,use,proof=(read(k) for k in ("fit-index","fit-page","sealed","result","recount","use","proof"))
    assert first["order"]==second["order"] and first["trial"]==second["trial"]==pin("trial")
    assert first["trainable"]==second["trainable"] and first["totals"]["steps"]==second["totals"]["steps"]==768
    assert q["passed"] and q["result"]==pin("result") and r["sealed"]==pin("sealed")
    assert q["cases"]==128 and q["logical"]==3840 and q["intervals"]==16 and proof["count"]==14
    assert r["draws"]==10000 and r["seed"]==1200362 and use["recount"]==pin("recount")
    lines=[]
    for k,label in (("sign","Signs"),("word","Words")):
        d=r["by_domain"][k]
        for arm in ("index","page"):
            b=d["actual"][arm]
            assert b["pairs"]==128
            lines.append(textrow(label,arm.title(),b["paired"],b["four"],b["type_only"]["whole"],b["picture_only"]["whole"],d["supplied"][arm]["paired"],d["supplied"]["shift"]["paired"] if arm=="page" else "--"))
    return lines,dict(scores=r["by_domain"],passed=r["eligible"],advantage=r["improvement"],calls=use["calls"],compared=use["exact"],parameters=first["trainable"])


def xpagelayout(x):
    stem="page-rhythm/"
    read=lambda k:x.load(stem+k+".json")
    fit,s,d,w,pl,seal,r,rec,proof=(read(k) for k in ("fit","selection","data","write","replay","sealed","result","recount","proof"))
    for m,before,key in ((s,"fit","fit"),(d,"selection","selection"),(w,"data","inputs"),(pl,"write","write"),(seal,"replay","replay"),(seal,"write","write"),(r,"sealed","sealed"),(rec,"result","result")):
        assert m[key]==x.pins[stem+before+".json"]
    assert proof["count"]==9 and fit["dimensions"]==40 and fit["cases"]==10384
    assert s["available"] and s["n"]==d["questions"]==sum(a["selected"] for a in s["conditions"].values())
    assert rec["passed"] and rec["intervals"]==12 and seal["cases"]==d["cases"]==w["report"]["cases"]==rec["physical"]
    assert pl["matched"]==48 and r["recommend"]==all(r["tests"].values())
    keys=("raw","automatic","forced")
    cells=[]
    totals=r["totals"]
    def pair(z):
        assert z["answers"]==2*z["questions"] and z["correct"]==z["forward"]+z["reverse"]
        assert z["pairs"]<=min(z["forward"],z["reverse"])
        return z["pairs"]
    for k,title in (("square","Square"),("jpeg","JPEG"),("proportional","Proportional")):
        m=r["views"][k]
        assert m["n"]==2*s["n"] and m["layout_minus_detector"]<=m["bound"]+1e-8
        assert m["positive"]>=m["shifted"]
        b=[pair(totals[k+"/"+j]) for j in keys]
        assert b[1]-b[0]==m["gains"]-m["losses"]
        for j,b0 in zip(keys,b):
            assert sum(pair(t[k+"/"+j]) for t in r["subjects"].values())==b0
        cells.append(textrow(title,m["n"],m["positive"],m["shifted"],m["rotated"],*b,m["gains"],m["losses"]))
    typed=pair(totals["text/raw"])
    return cells,dict(n=s["n"],typed=typed,views=r["views"],intervals=r["intervals"],tests=r["tests"],transfer=r["transfer"])


def xsearchpage(x):
    stem="page-search/"
    read=lambda k:x.load(stem+k+".json")
    fit,r,w,cl,res,re,proof,pdf=(read(k) for k in ("fit","rank","write","sealed","result","recount","proof","pdf"))
    for obj,prev in ((fit,"features"),(r,"fit"),(w,"rank"),(cl,"write"),(res,"sealed"),(re,"result"),(pdf,"delivery")):
        assert obj[prev]==x.pins[stem+prev+".json"]
    assert proof["count"]==8 and re["passed"] and re["cases"]==cl["cases"]==r["cases"]==640
    assert re["paths"]==cl["paths"]==3200 and re["compared_replies"]==1280
    assert re["intervals"]==4 and res["resamples"]==10000
    assert len(pdf["cases"])==6 and fit["trainable"]==2**20
    z=r["bytes"]
    assert z["packed"]*128==z["dense"] and z["packed"]*2048==z["direct"]
    post=read("diagnosis")
    assert post["recount"]==x.pins[stem+"recount.json"]
    oracle=post["observed"]["pooled"]
    assert oracle["given_oracle_top_k"]["1"]==65 and oracle["given_oracle_top_k"]["5"]==93 and oracle["direct_ceiling"]==43
    assert post["observed"]["zh"]["given_oracle_top_k"]["5"]==14
    metrics={}
    tables=[]
    for lib,name,n in (("en","English",128),("zh","Chinese",128),("book","Entries",64),("pooled","Total",320)):
        g=res["libraries"][lib]
        assert g["pages"]==n and g["queries"]==n*2
        assert g["certified"]<=g["dense_agree"]<=g["queries"]
        a=g["measures"]
        b=[a[k]["pairs"] for k in ("direct","initial","dense","packed","other","correct","written","joint")]
        assert b[-1]<=min(b[3],b[-2])
        metrics[lib]=b
        tables.append(textrow(name,n,*b))
    assert metrics["pooled"][-3]==145
    p=res["libraries"]["pooled"]
    return tables,dict(size=z,cases=metrics,paired=res["paired"],certified=p["certified"],same=p["dense_agree"],
        retrieval_pass=res["retrieval_pass"],joint_pass=res["joint_pass"],article=dict(first=pdf["full"],short=pdf["short"],bytes=pdf["index_bytes"]))


def xspacingtransfer(x):
    stem="spacing-transfer/"
    read=lambda k:x.load(stem+k+".json")
    pin=lambda k:x.pins[stem+k+".json"]
    d,w,s,r,c=(read(k) for k in ("data","write","sealed","result","recount"))
    assert not s["targets_opened"] and s["twin"]==x.pins["twin-print/sealed.json"]
    assert w["data"]==pin("data") and s["write"]==pin("write")
    assert c["passed"] and c["intervals"]==32 and c["result"]==pin("result")
    assert c["articles"]==r["articles"]==96 and s["responses"]==r["replies"]==c["replies"]==3072
    assert r["twin_recount"]==x.pins["twin-print/recount.json"]
    assert r["sealed"]==pin("sealed") and r["seed"]==1200795
    prior=x.load("twin-print/result.json")["scores"]
    rows=[]
    for key in ("original","plane","mean","affinity"):
        records=r["scores"][key]
        a,b=records["raw"],records["flow"]
        if key in prior:
            assert a["article"]==prior[key]["reserved"]["four"]
            for f in ("fixed_cells","proportional"):
                assert a[f]["exact"]==prior[key]["reserved"]["views"][f]["exact"]
        v=r["contrasts"][key]["fixed_cells"]
        assert v["gain"]-v["loss"]==b["fixed_cells"]["exact"]-a["fixed_cells"]["exact"]
        rows.append(textrow(key.title(),a["fixed_cells"]["exact"],b["fixed_cells"]["exact"],v["gain"],v["loss"],a["proportional"]["exact"],b["proportional"]["exact"],a["article"],b["article"]))
    return rows,dict(effects=r["contrasts"],replication=r["replicated"],questions=192,articles=96,replies=r["replies"])


def xtwinprint(x):
    stem="twin-print/"
    read=lambda k:x.load(stem+k+".json")
    pin=lambda k:x.pins[stem+k+".json"]
    train,z,r,q,proof=(read(k) for k in ("fit","sealed","result","recount","proof"))
    assert train["steps"]==326 and train["coefficients"]==81920
    assert train["trial"]==pin("trial") and train["data"]==pin("data") and proof["count"]==15
    assert z["fit"]==pin("fit") and not z["labels_read"] and z["prior_exact"]==576
    assert q["passed"] and q["result"]==pin("result") and r["sealed"]==pin("sealed")
    assert r["answers"]==z["responses"]==q["answers"]==2880 and q["intervals"]==3 and q["pages"]==96
    lines=[]
    for name in ("plane","mean","affinity"):
        assert read("write-"+name)["fit"]==pin("fit")
        a=r["scores"][name]
        m=a["reserved"]
        v=m["views"]
        p=a["pilot"]["groups"]
        assert sum(m["histogram"])==96 and m["four"]==m["histogram"][4]
        assert v["fixed_cells"]["n"]==v["proportional"]["n"]==192
        lines.append(textrow(name.title(),v["fixed_cells"]["exact"],v["proportional"]["exact"],m["matched_questions"],m["four"],p["fixed_cells/normal"]["complete"],p["proportional/normal"]["complete"],a["news"]["printed"]["four"]))
    return lines,dict(scores=r["scores"],effects=r["effects"],changed=r["changed"],costs=q["costs"],used=r["answers"])


def xpagephase(x):
    p="page-phase/"
    read=lambda k:x.load(p+k+".json")
    pin=lambda k:x.pins[p+k+".json"]
    d,w,z,r,q,proof=(read(k) for k in ("data","write","sealed","result","recount","proof"))
    assert q["passed"] and q["result"]==pin("result") and r["sealed"]==pin("sealed")
    assert r["baseline"]==x.pins["printed-language/result.json"] and q["answers"]==1344 and q["intervals"]==14
    assert z["write"]==pin("write") and w["data"]==pin("data")
    assert q["views"]==1152 and r["grid"]==32 and r["accepted"]
    lines=[]
    a,b=(r["table"][name] for name in ("fixed_cells","proportional"))
    for m in ("original","origin","patch","merge","tight","lines","flow"):
        f,t=a[m],b[m]
        assert all(not any(row["erased"].values()) and row["clear"]==32 for row in (f,t))
        assert not f["starts"]["horizontal4"] and f["starts"]["vertical8"]==f["starts"]["vertical4"]
        lines.append(textrow(m.title(),f["exact"],f["both"],f["starts"]["vertical8"],f["positions"],t["exact"],t["both"],t["positions"]))
    return lines,dict(scores=r["table"],wall=w["cost"]["wall_s"],joules=w["gpu"]["whole_board_j"],probe=q["answers"])


def xchineseanswers(x):
    p="printed-language/"
    pin=lambda k:x.pins[p+k+".json"]
    read=lambda k:x.load(p+k+".json")
    dat,z,v,r,ch=(read(k) for k in ("data","sealed","review","result","recount"))
    assert ch["passed"] and ch["intervals"]==42 and ch["result"]==pin("result")
    assert r["review"]==pin("review") and v["sealed"]==pin("sealed") and not v["unmasked_answers"]
    assert z["responses"]==ch["responses"]==864 and z["data"]==pin("data")
    assert len(z["cards"])==v["distinct"] and not z["reference_text_read"]
    assert dat["registry"]=="f3d6221d7ce35b91e0c994c34a50ac0a0637a7f92f8c4e5a8a278166d102ce06"
    cost={}
    lines=[]
    erased={}
    for arm in ("original","ink","plane","detail"):
        m=r["groups"][arm]
        assert sum(l["n"] for l in m.values())==216
        q,f,b=[m[k+"/normal"] for k in ("proportional","fixed_cells","book")]
        assert q["n"]==f["n"]==32 and b["n"]==12
        assert m["book/prefix_blank"]["complete"]==0
        erased[arm]=e=[m[u+"/"+k+"_blank"]["complete"] for u in ("proportional","fixed_cells") for k in ("question","passage")]
        flags=[q["complete"]>=12,q["paired"]>=4,q["readable"]>=24,b["complete"]>=4,q["previous"]==8,f["previous"]==2,max(e)<=2,q["complete"]-max(e[:2])>=8]
        assert all(flags)==r["decision"][arm]["passed"]
        key="write-"+arm
        d=read(key)
        assert d["data"]==z["data"] and z["arms"][arm]==pin(key)
        cost[arm]=[d["cost"]["wall_s"],d["gpu"]["whole_board_j"]]
        lines.append(textrow(arm.title(),q["complete"],q["paired"],q["readable"],q["previous"],f["complete"],f["previous"],b["complete_at_128"],b["complete"]))
    return lines,dict(n=ch["responses"],reader=v["reader"],erased=erased,passed=r["decision"],cost=cost,compared=r["compared"])


def xsharedwriting(x):
    p="shared-writing/"
    get=lambda name:x.load(p+name+".json")
    r,w,a,u,v=(get(k) for k in ("result","measured","attention","server","proof"))
    assert r["measured"]==x.pins[p+"measured.json"] and u["result"]==x.pins[p+"result.json"] and r["verified"]
    assert v["count"]==10 and a["passed"] and len(a["rows"])==160 and w["attention"]==x.pins[p+"attention.json"]
    assert w["browser"]==x.pins["visual-values/browser.json"]
    b=x.load("visual-values/browser.json")
    assert b["package"]==x.pins["visual-values/package.json"] and b["browser"]["port_closed"] and u["closed"]
    assert u["install"]["count"]==b["installation"]["count"]
    assert w["program"]["launches"]==52 and w["program"]["scratch"]==936*2**20
    assert r["cases"]==36 and r["calls"]==w["checked"]==288 and len(w["paired"])==8
    assert r["scores"]%151936==0 and sum(r["stops"].values())==36
    assert r["scores"]>151936*r["natural_steps"] and sum(q["cases"] for q in r["by_arm"].values())==36
    assert sum(q["cases"] for q in r["by_decisions"].values())==36
    rows=[]
    def add(name,count,row):
        if count:
            a,b=row["ordinary"],row["compiled"]
            assert abs(row["ratio"]-a/b)<1e-9 and row["passes"]==(row["wins"]>=3 and a>b)
            rows.append(textrow(name,count,f"{a:.3f}",f"{b:.3f}",f"{a/b:.2f}",f'{row["wins"]}/4'))
    for part in ("by_arm","by_decisions"):
        for k,value in sorted(r[part].items(),key=lambda x:x[0] if part=="by_arm" else int(x[0].split("-")[0])):
            add(k.title().replace("-","--"),value["cases"],value)
    add("Full panel",36,r["paired_s"])
    assert r["faster"]==r["paired_s"]["passes"]
    return rows,dict(scores=r["scores"],ordinary=r["natural_steps"],states=r["states"],stops=r["stops"],preparation=r["preparation_s"],joules=r["board_j"],extra=w["gpu"]["retained_extra_bytes"],slides=len(u["rows"]))


def xwritingspan(x):
    p="writing-span/"
    read=lambda k:x.load(p+k+".json")
    result,sealed,repeat,proof=(read(k) for k in ("result","sealed","recount","proof"))
    fit,rep,write=(read(k) for k in ("fit","replay","write"))
    assert result["sealed"]==x.pins[p+"sealed.json"] and sealed["cases"]==13271
    assert repeat["result"]==x.pins[p+"result.json"] and repeat["passed"] and repeat["actual"]==13271
    assert proof["count"]==11 and repeat["counterfactual"]==26542
    assert rep["passed"] and fit["parameters"]==4097 and fit["adaptive"]==86017
    assert fit["labels"]["count"]==32768 and fit["frozen"]==8767123696
    assert result["fit"]==sealed["fit"]==rep["fit"]==x.pins[p+"fit.json"]
    assert sealed["write"]==x.pins[p+"write.json"] and write["replay"]==x.pins[p+"replay.json"]
    assert sum(z["pairs"] for z in result["opposite"].values())==320
    costs=dict(wall_s=fit["cost"]["wall_s"],solve_s=fit["solve_s"],emit_s=write["cost"]["wall_s"],joules=write["gpu"]["whole_board_j"])
    assert result["decision"]["exact_reuse"]
    tables=[]
    for arm in ("original","plane","print","token","line"):
        resultset=result if arm not in ("print","token") else result["controls"]
        m=resultset["transfer"]["metrics"][arm]
        get=lambda k:resultset["retention"][k]["metrics"][arm]["photograph"]
        printed,typed=(f"{m[k]['mean']*100:.2f}" for k in ("photograph","typed"))
        en,zh,book=(get(k)["both"] for k in ("reading/en","reading/zh","book"))
        assert get("reading")["both"]==en+zh
        forward,back=(f"{get('wmt22/'+k)['score']:.4f}" for k in ("en-zh","zh-en"))
        tables.append(textrow(arm.title(),printed,typed,en,zh,book,forward,back))
    return tables,dict(decision=result["decision"],opposite=result["opposite"],transitions=result["agreement"],cost=costs)


def xvisualvalues(x):
    p="visual-values/"
    read=lambda k:x.load(p+k+".json")
    result,sealed,repeat,proof=(read(k) for k in ("result","sealed","recount","proof"))
    assert result["sealed"]==x.pins[p+"sealed.json"] and sealed["added"]==26542
    assert repeat["result"]==x.pins[p+"result.json"] and repeat["passed"] and repeat["distinct"]==53084
    assert proof["count"]==17
    costs={}
    checks={}
    for k in ("level","detail"):
        fit,replay,write=(read(name+"-"+k) for name in ("fit","replay","write"))
        assert sealed["emissions"][k]==x.pins[p+"write-"+k+".json"]
        assert sealed["fit"][k]==result["fit"][k]==replay["fit"]==x.pins[p+"fit-"+k+".json"]
        assert fit["totals"]["steps"]==2048 and fit["totals"]["sites"]==589192
        assert fit["trainable"]==6553600 and fit["bytes"]==26216128 and sum(fit["tasks"].values())==32768
        assert fit["images"]==56996 and fit["patches"]==11492900 and fit["frozen"]==8767123696
        assert replay["passed"] and replay["exact"] and replay["removed"] and replay["physical"]["unchanged_text"]
        assert replay["images"]*10*32==replay["checks"] and len(replay["sites"])==10
        checks[k]=replay["all_heads"]
        costs[k]={a:[round(z["cost"]["wall_s"]),round(z["gpu"]["whole_board_j"]/1000),round(z["gpu"]["allocated_peak"]/2**30,2)] for a,z in (("fit",fit),("write",write))}
    tables=[]
    for arm in ("original","ink","level","detail"):
        m=result["transfer"]["metrics"][arm]
        get=lambda k:result["retention"][k]["metrics"][arm]["photograph"]
        printed,typed=(f"{m[k]['mean']*100:.2f}" for k in ("photograph","typed"))
        en,zh,book=(get(k)["both"] for k in ("reading/en","reading/zh","book"))
        assert get("reading")["both"]==en+zh
        forward,back=(f"{get('wmt22/'+k)['score']:.4f}" for k in ("en-zh","zh-en"))
        tables.append(textrow(arm.title(),printed,typed,en,zh,book,forward,back))
    a=result["transfer"]["paired"]["detail-level/photograph"]
    b=result["retention"]["reading"]["paired"]["detail-level/photograph"]
    assert result["decision"]["detail_over_level"]==all(r["lower"]>0 for r in (a,b))
    assert result["decision"]["level_over_detail"]==all(r["upper"]<0 for r in (a,b))
    return tables,dict(photo=a,reading=b,decision=result["decision"],local=checks,cost=costs)


def xrotation(x):
    p="reading-rotation/"
    read=lambda k:x.load(p+k+".json")
    result,sealed,repeat,proof=(read(k) for k in ("result","sealed","recount","proof"))
    assert result["sealed"]==x.pins[p+"sealed.json"] and sealed["added"]==26542
    assert repeat["result"]==x.pins[p+"result.json"] and repeat["passed"] and repeat["distinct"]==66355
    assert proof["count"]==18
    costs={}
    checks={}
    for k in ("plane","tile"):
        fit,replay,write=(read(name+"-"+k) for name in ("fit","replay","write"))
        assert sealed["emissions"][k]==x.pins[p+"write-"+k+".json"]
        assert sealed["fit"][k]==result["fit"][k]==replay["fit"]==x.pins[p+"fit-"+k+".json"]
        assert fit["totals"]["steps"]==2048 and fit["totals"]["sites"]==589192
        assert fit["trainable"]==81920 and fit["bytes"]==327768 and sum(fit["tasks"].values())==32768
        assert replay["passed"] and replay["first_positions"]==384 and len(replay["sites"])==20
        assert replay["compiled_bytes"]==(655360 if k=="plane" else 2621440)
        sites=list(replay["sites"].values())
        changes={tag:sum(v["bounds"][tag]["including_roundoff"] for v in sites) for tag in sites[0]["bounds"]}
        count=sum(v["observed_sign_retained"] for v in sites)
        assert sum(v["nonzero"] for v in sites)==81920
        checks[k]=dict(retained=count,bounds=changes,deviation=max(v["relative_gram_live"] for v in sites))
        costs[k]={a:[round(z["cost"]["wall_s"]),round(z["gpu"]["whole_board_j"]/1000),round(z["gpu"]["allocated_peak"]/2**30,2)] for a,z in (("fit",fit),("write",write))}
    assert checks["plane"]["bounds"]==dict(ambient=3679,projected=74256) and checks["tile"]["bounds"]==dict(ambient=11)
    assert [q["retained"] for q in checks.values()]==[79494,78482]
    tables=[]
    for arm in ("original","ink","gain","plane","tile"):
        m=result["transfer"]["metrics"][arm]
        get=lambda k:result["retention"][k]["metrics"][arm]["photograph"]
        printed,typed=(f"{m[k]['mean']*100:.2f}" for k in ("photograph","typed"))
        en,zh,book=(get(k)["both"] for k in ("reading/en","reading/zh","book"))
        assert get("reading")["both"]==en+zh
        forward,back=(f"{get('wmt22/'+k)['score']:.4f}" for k in ("en-zh","zh-en"))
        tables.append(textrow(arm.title(),printed,typed,en,zh,book,forward,back))
    a=result["transfer"]["paired"]["plane-tile/photograph"]
    b=result["retention"]["reading"]["paired"]["plane-tile/photograph"]
    assert result["decision"]["plane_over_tile"]==all(r["lower"]>0 for r in (a,b))
    assert result["decision"]["tile_over_plane"]==all(r["upper"]<0 for r in (a,b))
    return tables,dict(photo=a,reading=b,decision=result["decision"],local=checks,cost=costs)


def xinternalgain(x):
    p="reading-gain/"
    read=lambda k:x.load(p+k+".json")
    fit,study,sealed,recount=(read(k) for k in ("fit","result","sealed","recount"))
    assert study["sealed"]==x.pins[p+"sealed.json"] and sealed["cases"]==13271
    assert sealed["fit"]==x.pins[p+"fit.json"] and sealed["write"]==x.pins[p+"write.json"]
    assert sum(v["cap"] for v in sealed["verified"].values())==18
    assert recount["result"]==x.pins[p+"result.json"] and recount["passed"] and recount["distinct"]==53084
    assert read("proof")["count"]==23 and read("replay")["passed"]
    assert fit["trainable"]==81920 and fit["ratio"]==148 and fit["bytes"]==165592
    assert fit["totals"]["sites"]==589192 and sum(fit["tasks"].values())==32768
    assert not study["decision"]["substitute"] and study["decision"]["improves"]
    assert round(fit["cost"]["wall_s"])==1597 and round(read("write")["cost"]["wall_s"])==1881
    assert read("demo")["desk"]==x.pins[p+"desk.json"] and read("demo")["restored"]
    assert len(read("demo")["examples"])==300
    for a in read("demo")["arms"].values():
        assert all(not a["copying"][key]["literal"] for key in ("eqg","png"))
    tables=[]
    for arm in ("original","state","ink","gain"):
        m=study["transfer"]["metrics"][arm]
        get=lambda k:study["retention"][k]["metrics"][arm]["photograph"]
        printed,typed=(f"{m[k]['mean']*100:.2f}" for k in ("photograph","typed"))
        en,zh,book=(get(k)["both"] for k in ("reading/en","reading/zh","book"))
        assert get("reading")["both"]==en+zh
        forward,back=(f"{get('wmt22/'+k)['score']:.4f}" for k in ("en-zh","zh-en"))
        tables.append(textrow(arm.title(),printed,typed,en,zh,book,forward,back))
    assert study["retention"]["reading"]["metrics"]["gain"]["replacement"]["both"]==0
    diff=study["retention"]["reading"]["paired"]["gain-ink/photograph"]
    assert (diff["wins"],diff["losses"])==(10,43)
    return tables,dict(photo=study["transfer"]["paired"],reading=diff,decision=study["decision"])


def xlocality(x):
    p="surround-reading/"
    read=lambda k:x.load(p+k+".json")
    d,a,proof=read("result"),read("product"),read("proof")
    c=read("recount")
    assert proof["count"]==15 and c["result"]==x.pins[p+"result.json"] and c["passed"] and c["intervals"]==144
    assert c["decisions"]==42768 and a["checks"]==dict(replay=True,optional=True,law=False)
    assert a["model"]["total"]==36388207 and 241<a["model"]["ratio"]<242
    assert a["warm"]["requests"]==636 and a["station_letters"]=={"en":1,"zh":0}
    assert d["groups"]["all"]["n"]==1584 and d["pairs"]["n"]==159
    rows=[]
    for k,t in (("marks","Print"),("photograph","Whole"),("interior","Interior"),("neighbourhood","Local mean"),("difference","Difference"),("separation","Separation"),("rotated","Rotated"),("erased","Erased"),("exchanged","Exchanged")):
        r=d["groups"]["all"]["arms"]["1200454/"+k]
        v=d["contrasts"].get("mean/"+k+"/hit")
        gain="--" if v is None else "%.2f [%.2f, %.2f]"%tuple(100*v[z] for z in ("delta","low","high"))
        rows.append(textrow(t,r["hit"],r["exact"],r["joint"],gain))
    assert d["contrasts"]["mean/difference/hit"]["high"]<0
    assert d["groups"]["all"]["arms"]["1200454/separation"]["joint"]==670
    assert read("fit")["exposure_per_fit"]==178064
    return rows,dict(contrasts=d["contrasts"],parameters=a["model"],warm=a["warm"],verdict=a["checks"],gates=d["decisions"])


def xregion(x):
    b="bilingual-evidence/"
    f="conditional-ink/"
    v="answer-scene/"
    anchor=x.load(b+"sources.json")
    prior=x.load(b+"result.json")
    d=x.load(f+"result.json")
    app=x.load(v+"check.json")
    assert d["field"]==prior["field"]==x.pins[f+"seal.json"]
    assert d["fixed"]==prior["fixed"]==x.pins[b+"seal.json"]
    for p,doc in ((b,prior),(f,d)):
        check=x.load(p+"recount.json")
        assert check["result"]==x.pins[p+"result.json"] and check["exact_geometry_agrees"]
        assert check["gate"]==doc["gates"] and check["grades"]==doc["grades"]
    counts=anchor["cohorts"]
    assert counts["train"]["n"]==19362 and counts["test"]["n"]==4525
    assert counts["test"]["decoded"]==4000 and counts["test"]["languages"]==dict(en=1995,zh=2530)
    assert anchor["overlap"]["est_source"]["photos"]==0 and anchor["overlap"]["est_source_questions"]["questions"]==1717
    fit=x.load(f+"fit.json")
    assert fit["parameters"]==16080202 and fit["images"]==464832
    assert fit["total_steps"]==fit["steps"]==19368 and x.load(f+"proof.json")["count"]==23
    assert app["correct"]==23 and app["stopped"]==24 and app["parity"]
    assert app["parameters"]==8825789021 and all(t==dict(count=16,failed=0) for t in app["groups"].values())
    assert x.load(v+"display.json")["passed"] and x.load(v+"display.json")["standalone"]
    rows=[]
    for doc,arms in ((prior,[("map","Earlier map"),("combined","Earlier map and marks"),("separation","Small reader")]),(d,[("blank","Scene"),("question","Question"),("answer","Answer"),("doubled","Q and A, scene twice"),("corrected","Q and A, scene once"),("map","Map"),("combined_foreign","Map and other marks"),("combined_doubled","Map and A, scene twice"),("combined","Map and A, scene once")])):
        for key,title in arms:
            en,zh,total=[doc["tables"][t]["totals"][key] for t in ("en","zh","all")]
            for field in ("hit","joint","strict"):
                assert total["counts"][field]==en["counts"][field]+zh["counts"][field]
            if key!="separation":
                assert total["counts"]["strict"]==3536 and total["counts"]["finished"]==4525
            rows.append(textrow(title,en["counts"]["hit"],zh["counts"]["hit"],en["counts"]["joint"],zh["counts"]["joint"],total["counts"]["joint"],"%.2f"%(total["mean"]["clc"]*100)))
    full=d["tables"]["all"]
    assert full["totals"]["combined"]["counts"]["joint"]==2562
    assert full["certificates"]["combined"]["stable"]==2987 and full["certificates"]["combined"]["misses"]==887
    for k,val in [("combined/map",[9.50,8.42,10.61]),("combined/original_combined",[17.44,16,18.92]),("combined/combined_doubled",[1.50,.93,2.11]),("corrected/doubled",[.29,-.28,.86])]:
        assert [round(100*full["contrasts"][k]["joint"][t],2) for t in ("delta","low","high")]==val
    assert d["gates"]["both"]["adopt"] and not d["gates"]["both"]["independent"]
    return rows,dict(contrasts=full["contrasts"],stable=full["certificates"],parameters=d["parameters"],gates=d["gates"],cost=fit["cost"])


def xonce(x):
    def read(root,name="result"):
        return x.load(root+"/"+name+".json")
    def checked(root):
        result=read(root)
        verify=read(root,"recount")
        assert verify["result"]==x.pins[root+"/result.json"] and verify["verified"]
        assert verify["gates"]==result["gates"]
        return result
    d=checked("latent-return")
    a=checked("accepted-ink")
    c=checked("surface-decision")
    r=checked("fallible-writing")
    p=checked("separate-words")
    assert d["parameters"]["new"]==38327883 and d["parameters"]["head"]==191105
    assert not any(d["gates"].values()) and not any(a["gates"].values())
    rows=[]
    for report,key,label in ((d,"eye","Frozen"),(d,"predict","Hidden reply"),(d,"reverse","Reverse divergence"),(d,"direct","Direct"),(d,"other","Different teaching reply"),(d,"rotated","Rotated scene features"),(d,"no_scene","No new scene features"),(d,"exchanged","Other question"),(a,"binary","Independent hits"),(a,"normalised","Normalised hits"),(a,"reference","Fixed reference")):
        counts=[report["tables"][l]["arms"][key]["hits"] for l in ("en","zh","all")]
        assert counts[0]+counts[1]==counts[2]
        rows.append(textrow(label,*counts))
    assert a["tables"]["all"]["arms"]["reference"]["net"]==-450
    assert d["tables"]["all"]["arms"]["direct"]["hits"]==2195 and d["tables"]["all"]["arms"]["predict"]["hits"]==2177
    names=("combined","corrected","question")
    old,new=[[c["tables"]["all"]["totals"][k+suffix]["counts"]["hit"] for k in names] for suffix in ("_top","")]
    assert old==[2946,2561,2169] and new==[2790,2417,2084]
    assert r["tables"]["all"]["totals"]["compose"]["counts"]["strict"]==3428
    t=read("surface-decision","timing")
    w=t["subsets"]["all"]
    assert t["zero_mismatches"] and w["cases"]==64 and w["tests"]==dict(fast=5509724,full=723817440)
    assert 28.675<w["ratio"]<28.685
    q=p["tables"]["all"]
    assert q["pairs"]==464
    assert [(q["counts"]["question"][s]["both"],q["counts"]["question"][s]["hits"]) for s in ("independent","separated")]==[(90,381),(110,374)]
    return rows,dict(timing=w,pairs=q,predict=d["tables"]["all"]["comparisons"])


def xoriginal(x):
    p="visual-quotation/"
    fit=x.load(p+"fit.json")
    assert fit["steps"]==fit["total_steps"]==15360 and fit["exposures"]==983040
    assert fit["trial"]==x.pins[p+"trial.json"] and fit["panel"]==x.pins[p+"panel.json"]
    assert fit["parameters"]==1712478 and x.load(p+"proof.json")["count"]==17
    base=x.load(p+"seal.json")
    assert base["checks"]==dict(bits=3112,codes=1024,decisions=5632,strips=5461)
    assert base["emit"]==x.pins[p+"emit.json"]
    result=x.load(p+"result.json")
    check=x.load(p+"recount.json")
    assert result["seal"]==x.pins[p+"seal.json"] and check["result"]==x.pins[p+"result.json"]
    assert check["checks"]["intervals"]==162 and check["decision"]==result["decision"]
    assert check["decision"]["comparisons"]==dict(matched=True,interval=True,word=True,sign=False)
    cap=x.load(p+"capacity.json")
    new,old=[cap[k+"_totals"]["parameters"] for k in ("compact","writer")]
    assert new==3099907 and old==2133774157 and round(old/new)==688
    service=x.load(p+"service.json")
    assert service["recount"]==x.pins[p+"recount.json"]
    assert service["warm"]["all-all"]["n"]==1024
    assert [round(v,1) for v in service["warm"]["all-all"]["median_p95_ms"]["time_ns"]]==[82.3,117.6]
    title=x.load(p+"titles.json")["groups"]
    assert sum(title["further/sign/en/"+k]["title"]["wrong/letters"] for k in ("typed","picture"))==70
    rows=[]
    cases=result["groups"]["original"]["all"]
    for key,name in [("complete","Writer, full page"),("selected","Writer, selected rows"),("matched","Quote, same openings"),("individual","Quote, separate marks"),("interval","Quote, title interval"),("given","Quote, page supplied")]:
        g=cases["scores"][key]
        assert all(sum(v[k] for v in g["views"].values())==g[k] for k in ["single","pair"])
        rows.append(textrow(name,g["single"],g["pair"],g["all_four"]))
    g=cases["contrasts"]["interval-complete"]
    assert g["pair"]==[74,25] and g["single"]==[120,43]
    assert [round(100*v,1) for v in g["estimates"]["single"]["bounds"]]==[9.,21.3]
    z=result["groups"]["further"]
    assert z["all"]["scores"]["other"]["pair"]==0
    assert z["sign"]["scores"]["given"]["single"]==203
    assert [z[k]["scores"]["interval"]["pair"] for k in ["sign","word"]]==[42,113]
    return rows,dict(training=fit["cost"],model=new,ratio=old/new,paired=g,check=check["checks"],gates=check["decision"],timing=service["warm"]["all-all"])


def xreturneddrawing(x):
    p="reading-edition/"
    read=lambda k:x.load(p+k+".json")
    d=read("result")
    write=read("write")
    assert read("recount")["result"]==x.pins[p+"result.json"]
    assert d["seal"]==x.pins[p+"sealed.json"] and read("sealed")["write"]==x.pins[p+"write.json"]
    assert write["counts"]==read("sealed")["counts"]==dict(caps=49,decisions=22376,pictures=1164,requests=264,unavailable=8,written=256)
    assert all(r["exact"] for r in d["shipping"]) and len(d["shipping"])==8
    assert read("proof")["count"]==11
    trial=d["estimates"]
    a=trial["all"]
    assert [a[k] for k in ("total","matched","reference","ready")]==[64,432,448,62]
    assert a["geometry"]["boxes"]==9250 and a["geometry"]["strict"]==64
    assert a["spelling_minus_horizontal"]==dict(delta=3/64, gains=4,losses=1,ci=[-1/64,7/64])
    names={"horizontal":"Rearranged letters","spelling":"Predicted spelling","prior_compact":"Earlier selector"}
    material=[]
    for method,name in names.items():
        result=a["arms"][method]
        first,second=[trial["editions"][k]["arms"][method]["both"] for k in ("evolution-2","evolution-supplement")]
        assert result["both"]==first+second
        material.append(textrow(name,result["exact"],result["both"],first,second))
    assert [a["arms"][k]["exact"] for k in names]==[41,48,122]
    trace=read("samples/water")["trace"]
    x.image(p+"samples/water-proof.png",trace["files"]["answer.png"])
    assert digest(x.pool/(p+"samples/water.eqg"))==trace["files"]["answer.eqg"]
    assert [t["cell"] for t in trace["answer"]["aligned"]]==[1,107]
    assert len(trace["answer"]["boxes"])==279
    checks=read("kit/inspection")["checks"]
    assert checks["answers"]==19 and checks["cells"]==901 and checks["damaged_rejected"]==8
    assert all(read("browser")["browser"]["checks"].values())
    assert read("review")["source"]==x.pins[p+"collected.json"]
    totals=Counter()
    observed=Counter()
    for i,(r,v) in enumerate(zip(read("collected")["cases"],read("review")["votes"],strict=True)):
        assert v["i"]==i and r["reply"]["files"]["answer.eqg"]==v["answer"]
        for f,h in r["reply"]["files"].items():
            assert digest(x.pool/(p+"reuse/"+h+Path(f).suffix))==h
        observed[r["arm"]]+=1
        if v["kind"]=="positions":
            assert r["reply"]["complete"] and v["credited"]==v["expected"]
            totals[r["arm"]]+=1
    assert observed==dict(original=24,ink=24) and totals==dict(original=1,ink=7)
    system=write["gpu"]
    assert system["reader"]["parameters"]==8825971572 and system["reader"]["components"]["column_camera"]==182551
    assert round(system["wall_s"])==684 and round(system["whole_board_j"]/1000)==165
    return material,dict(credited=totals,checks=checks,difference=a["spelling_minus_horizontal"])


def xnoform(x):
    p="unavailable-forms/"
    a=x.load(p+"source.json")
    assert a["distinct"]==a["requests"]==20304
    assert a["inventory"]["pictures"]==dict(oracle=814,seal=1586,bronze=1076)
    assert x.load(p+"proof.json")["count"]==12
    b=x.load(p+"issue.json")
    assert b["source"]==x.pins[p+"source.json"] and b["queries"]==20304
    assert [round(v,1) for v in b["latency"]["med_ms"]]==[67.,11.7,1.5,68.5,80.3]
    r=x.load(p+"result.json")
    h=x.load(p+"recount.json")
    assert r["issue"]==x.pins[p+"issue.json"] and h["result"]==x.pins[p+"result.json"]
    assert h["decision"]==r["decision"] and h["decision"]["recommend"]
    assert h["intervals"]==28 and h["totals"]["returned"]==20250
    c=x.load(p+"service.json")
    assert c["recount"]==x.pins[p+"recount.json"]
    assert len(c["cli"])==20 and len(c["specimens"])==13
    deployed=x.load(p+"package.json")
    assert deployed["service"]==x.pins[p+"service.json"]
    assert deployed["bytes"]==54350590 and len(deployed["sizes"])==202
    t=x.load(p+"browser.json")
    assert len(t["tests"])==26 and sum(len(z["download"]) for z in t["tests"])==24
    within=x.load(p+"within.json")
    assert within["bindings"]["evidence/stream-v1/"+p+"result.json"]==x.pins[p+"result.json"]
    rows=[]
    for cohort,name in (("main","Print"),("second","Damaged")):
        for language,label in (("en","English"),("zh","Chinese")):
            u=r["by"][cohort][language]
            raw,checked=[u["arms"][k] for k in ("raw","strongest")]
            assert raw["single"]==checked["single"] and checked["false_returns"]==0
            assert u["intervals"]["pooled-strongest"]["changes"]==[0,0]
            y=within["tables"][cohort][language]
            z=y["together"]
            assert z["actions"]==dict(bronze="decline",oracle="decline",seal="raw")
            if cohort=="main":
                assert z["population"]==[3476,1408] and round(z["above"]["strongest"]*100,2)==28.59
                assert [round(v*100,2) for v in y["bootstrap"]["bounds"]["strongest"]]==[27.85,29.38]
            rows.append(textrow(name+", "+label,f'{checked["single"]}/{u["present"]}',
                        f'{checked["rejections"]}/{u["absent"]}',raw["false_returns"],checked["incorrect"],
                        '%.2f'%(100*z["envelope"]),'%.2f'%(100*z["balanced"]["strongest"])))
    return rows,dict(decision=r["decision"],study=within["tables"],latency=b["latency"])


def generate(inputs,directory):
    tables={}
    glyphs(inputs)
    tables["positions"], contrasts=compact(inputs)
    tables["swaps"], transfer=picture_study(inputs)
    tables["elapsed"], clocks_ms=clocks(inputs)
    tables["skills"]=retention(inputs)
    check={}
    check["training"]=writing_controls(inputs)
    tables["cuts"],check["phase"]=optical_scores(inputs)
    tables["eyes"],check["dictionary"]=optical_font(inputs)
    tables["twoprints"],check["prints"]=two_prints(inputs)
    tables["pencost"],check["writer_cost"]=pen_cost(inputs)
    tables["pens"],check["writing"]=writing_scores(inputs)
    tables["hiding"],check["hiding"]=hidden_states(inputs)
    tables["keys"],check["styles"]=reading_styles(inputs)
    tables["mentorrows"],check["mentor"]=language_prediction(inputs)
    tables["rotations"],check["exchanges"]=changing_ink(inputs)
    tables["wholelines"],check["lines"]=whole_lines(inputs)
    tables["mentions"],tables["deltas"],check["occurrence"]=occurrence_match(inputs)
    tables["lawsize"],check["picture_law"]=picture_law(inputs)
    tables["fourviews"],check["interactions"]=interactions(inputs)
    tables["shelf"],tables["refscores"],check["library_scores"]=library_scores(inputs)
    tables["widthfit"],check["widthfit"]=wider_adjustment(inputs)
    tables["endpoints"],check["endpoints"]=endpoints(inputs)
    tables["bodies"],check["small"]=student_count(inputs)
    tables["written_quality"],check["extended"]=writing_quality(inputs)
    tables["written_transfer"],check["carryover"]=writing_transfer(inputs)
    tables["spoken_map"],check["spelling_map"]=spelling_map(inputs)
    tables["numberforms"],check["bilingual_modes"]=bilingual_modes(inputs)
    tables["edgecost"],check["edge_probability"]=edge_probability(inputs)
    tables["correctioncost"],check["shared_corrections"]=shared_corrections(inputs)
    tables["futurequality"],check["future_translation"]=future_answers(inputs)
    check["future_retention"]=forecast_transfer(inputs)[1]
    tables["twoalphabets"],check["two_alphabets"]=atlas_handoff(inputs)
    tables["futurealignment"],check["future_alignment"]=direction_check(inputs)
    tables["writingschedule"],check["writing_schedule"]=writing_schedule(inputs)
    tables["atlascost"],check["print_index"]=complete_handoff(inputs)
    tables["installedpens"],check["installed_writers"]=portable_pens(inputs)
    tables["quoteraccuracy"],check["directions"]=answer_directions(inputs)
    _,check["limits"]=limits(inputs)
    tables["outsideanswers"],check["transfer_anchors"]=printed_transfer(inputs)
    tables["smallquality"],check["compact_translation"]=compact_answers(inputs)
    tables["smallcost"],check["compact_decision"]=compact_account(inputs)
    tables["combinedretention"],check["later_retention"]=larger_and_smaller(inputs)
    tables["poolanswer"],check["shared_reading"]=shared_reading_weights(inputs)
    tables["questionprice"],check["questionprice"]=comparative_reading_prices(inputs)
    tables["glyphagreement"],check["glyph_agreement"]=glyph_agreement(inputs)
    tables["locatingmarks"],check["locating_marks"]=locating_marks(inputs)
    tables["redrawing"],check["redrawing"]=drawing_after_reading(inputs)
    tables["boundaries"],check["boundaries"]=books_with_titles(inputs)
    tables["pagecomparison"],check["page_comparison"]=page_comparison(inputs)
    tables["repeatpictures"],check["repeat_pictures"]=repeat_pictures(inputs)
    tables["readinguncertainty"],check["reading_uncertainty"]=reading_uncertainty(inputs)
    tables["continuedqa"],check["continuation_questions"]=continuation_questions(inputs)
    tables["imageread"],check["open_alphabet"]=open_alphabet(inputs)
    tables["learningholes"],check["concealed_questions"]=concealed_questions(inputs)
    tables["readgroups"],check["working_in_groups"]=working_in_groups(inputs)
    tables["firstvisual"],check["first_answers"]=first_answers(inputs)
    tables["twofaces"],check["two_faces"]=two_faces(inputs)
    tables["declines"],check["refusing"]=refusing(inputs)
    tables["pairedtransfer"],check["paired_transfer"]=paired_transfer(inputs)
    tables["readingphrases"],check["reading_phrases"]=matching_phrases(inputs)
    tables["speedink"],check["reading_work"]=reading_work(inputs)
    tables["answergrid"],check["answer_reach"]=answer_reach(inputs)
    tables["innerreads"],check["innerreads"]=smaller_readers(inputs)
    tables["preserve"],check["preserve"]=keeping_depth(inputs)
    tables["decidepicture"],check["decidepicture"]=choosing_the_picture(inputs)
    tables["late"],check["late"]=late_answers(inputs)
    tables["second"],check["second"]=second_question(inputs)
    tables["drawingpairs"],check["drawingpairs"]=anticipate_pairs(inputs)
    tables["writelanguage"],check["writelanguage"]=folded_language(inputs)
    tables["mixedroles"],check["mixedroles"]=answer_roles(inputs)
    tables["mixgrid"],check["mixgrid"]=grid_prediction(inputs)
    tables["stored_page"],check["stored_page"]=stored_page(inputs)
    tables["tied_language"],check["tied_language"]=tied_language(inputs)
    tables["visual_exam"],check["visual_exam"]=visual_exam(inputs)
    tables["bound_marks"],check["bound_marks"]=bound_marks(inputs)
    tables["drawn_subject"],check["drawn_subject"]=drawn_subject(inputs)
    tables["paralleled"],check["paralleled"]=paralleled(inputs)
    tables["page_lettering"],check["page_lettering"]=page_lettering(inputs)
    tables["answer_target"],check["answer_target"]=answer_target(inputs)
    tables["card_order"],check["card_order"]=card_order(inputs)
    tables["caption_orders"],check["caption_orders"]=caption_orders(inputs)
    tables["book_fields"],check["book_fields"]=book_fields(inputs)
    tables["short_long"],check["short_long"]=short_long(inputs)
    tables["surprises"],check["surprises"]=surprises(inputs)
    tables["destinations"],check["destinations"]=destinations(inputs)
    tables["relay"],check["relay"]=relay(inputs)
    tables["visual_answers"],check["visual_answers"]=visual_answers(inputs)
    tables["copy_accuracy"],check["copy_accuracy"]=copy_accuracy(inputs)
    tables["print_views"],check["print_views"]=print_views(inputs)
    tables["direction_choices"],check["direction_choices"]=direction_choices(inputs)
    tables["writing_positions"],check["writing_positions"]=writing_positions(inputs)
    tables["deskcounts"],check["deskcounts"]=deskcounts(inputs)
    tables["branchcounts"],check["branchcounts"]=branchcounts(inputs)
    tables["xprint"],check["xprint"]=xprint(inputs)
    tables["cameradevice"],check["cameradevice"]=cameradevice(inputs)
    tables["xquote"],check["xquote"]=xquote(inputs)
    tables["xsigns"],check["xsigns"]=xsigns(inputs)
    tables["xstyles"],check["xstyles"]=xstyles(inputs)
    tables["xreask"],check["xreask"]=xreask(inputs)
    tables["xglance"],check["xglance"]=xglance(inputs)
    tables["xsize"],check["xsize"]=xsize(inputs)
    tables["xmatch"],check["xmatch"]=xmatch(inputs)
    tables["xillustrated"],check["xillustrated"]=xillustrated(inputs)
    tables["xpredictink"],check["xpredictink"]=xpredictink(inputs)
    tables["xfairink"],check["xfairink"]=xfairink(inputs)
    tables["xchecked"],check["xchecked"]=xchecked(inputs)
    tables["xreadreuse"],check["xreadreuse"]=xreadreuse(inputs)
    tables["xvariants"],check["xvariants"]=xvariants(inputs)
    tables["xnamed"],check["xnamed"]=xnamed(inputs)
    tables["xregions"],check["xregions"]=xregions(inputs)
    tables["xcycle"],check["xcycle"]=xcycle(inputs)
    tables["xdesk"],check["xdesk"]=xdesk(inputs)
    tables["xfield"],check["xfield"]=xfield(inputs)
    tables["xplacement"],check["xplacement"]=xplacement(inputs)
    tables["xsubjectrole"],check["xsubjectrole"]=xsubjectrole(inputs)
    tables["xreceipt"],check["xreceipt"]=xreceipt(inputs)
    tables["xshared"],check["xshared"]=xshared(inputs)
    tables["xrefusal"],check["xrefusal"]=xrefusal(inputs)
    tables["xissue"],check["xissue"]=xissue(inputs)
    tables["xfibre"],check["xfibre"]=xfibre(inputs)
    tables["xgap"],check["xgap"]=xgap(inputs)
    tables["xhistorical"],check["xhistorical"]=xhistorical(inputs)
    tables["xsecond"],check["xsecond"]=xsecond(inputs)
    tables["xsmallchoice"],check["xsmallchoice"]=xsmallchoice(inputs)
    tables["xmissingphrase"],check["xmissingphrase"]=xmissingphrase(inputs)
    tables["xtworeadings"],check["xtworeadings"]=xtworeadings(inputs)
    tables["xfinishphrase"],check["xfinishphrase"]=xfinishphrase(inputs)
    tables["xscience"],check["xscience"]=xscience(inputs)
    tables["xpairedletter"],check["xpairedletter"]=xpairedletter(inputs)
    tables["xcompetition"],check["xcompetition"]=xcompetition(inputs)
    tables["xtransport"],check["xtransport"]=xtransport(inputs)
    tables["xinternalgain"],check["xinternalgain"]=xinternalgain(inputs)
    tables["xrotation"],check["xrotation"]=xrotation(inputs)
    tables["xvisualvalues"],check["xvisualvalues"]=xvisualvalues(inputs)
    tables["xwritingspan"],check["xwritingspan"]=xwritingspan(inputs)
    tables["xsharedwriting"],check["xsharedwriting"]=xsharedwriting(inputs)
    tables["xchineseanswers"],check["xchineseanswers"]=xchineseanswers(inputs)
    tables["xpagephase"],check["xpagephase"]=xpagephase(inputs)
    tables["xtwinprint"],check["xtwinprint"]=xtwinprint(inputs)
    tables["xspacingtransfer"],check["xspacingtransfer"]=xspacingtransfer(inputs)
    tables["xsearchpage"],check["xsearchpage"]=xsearchpage(inputs)
    tables["xpagelayout"],check["xpagelayout"]=xpagelayout(inputs)
    tables["xpagealphabet"],check["xpagealphabet"]=xpagealphabet(inputs)
    tables["xpagebackground"],check["xpagebackground"]=xpagebackground(inputs)
    tables["xsecondlook"],check["xsecondlook"]=xsecondlook(inputs)
    tables["xanswerextent"],check["xanswerextent"]=xanswerextent(inputs)
    tables["xconcordance"],check["xconcordance"]=xconcordance(inputs)
    tables["xnovelpages"],check["xnovelpages"]=xnovelpages(inputs)
    tables["xwholepassage"],check["xwholepassage"]=xwholepassage(inputs)
    tables["xunseenexams"],check["xunseenexams"]=xunseenexams(inputs)
    tables["xpagebudget"],check["xpagebudget"]=xpagebudget(inputs)
    tables["xnamedforms"],check["xnamedforms"]=xnamedforms(inputs)
    tables["xlocallessons"],check["xlocallessons"]=xlocallessons(inputs)
    tables["xpointreading"],check["xpointreading"]=xpointreading(inputs)
    tables["xatlasbrowser"],check["xatlasbrowser"]=xatlasbrowser(inputs)
    tables["xquestionlikelihood"],check["xquestionlikelihood"]=xquestionlikelihood(inputs)
    tables["xfieldalphabet"],check["xfieldalphabet"]=xfieldalphabet(inputs)
    tables["xinkspan"],check["xinkspan"]=xinkspan(inputs)
    tables["xwholeintervals"],check["xwholeintervals"]=xwholeintervals(inputs)
    tables["xemptyinterval"],check["xemptyinterval"]=xemptyinterval(inputs)
    tables["xscreenglass"],check["xscreenglass"]=xscreenglass(inputs)
    tables["xlatecuts"],check["xlatecuts"]=xlatecuts(inputs)
    tables["xorderedaxes"],check["xorderedaxes"]=xorderedaxes(inputs)
    tables["xbranchreading"],check["xbranchreading"]=xbranchreading(inputs)
    tables["xquoting"],check["xquoting"]=xquoting(inputs)
    tables["xfeedback"],check["xfeedback"]=xfeedback(inputs)
    tables["xunited"],check["xunited"]=xunited(inputs)
    tables["xrapid"],check["xrapid"]=xrapid(inputs)
    tables["xorderlogic"],check["xorderlogic"]=xorderlogic(inputs)
    tables["xabsentpoint"],check["xabsentpoint"]=xabsentpoint(inputs)
    tables["xquestioncontrast"],check["xquestioncontrast"]=xquestioncontrast(inputs)
    tables["xparallelpages"],check["xparallelpages"]=xparallelpages(inputs)
    tables["xnewsreading"],check["xnewsreading"]=xnewsreading(inputs)
    tables["xprintedbooks"],check["xprintedbooks"]=xprintedbooks(inputs)
    tables["xlocality"],check["xlocality"]=xlocality(inputs)
    tables["xregion"],check["xregion"]=xregion(inputs)
    tables["xonce"],check["xonce"]=xonce(inputs)
    tables["xoriginal"],check["xoriginal"]=xoriginal(inputs)
    tables["xnoform"],check["xnoform"]=xnoform(inputs)
    tables["xreturneddrawing"],check["xreturneddrawing"]=xreturneddrawing(inputs)
    for k,rows in tables.items():
        (directory/(k+".tex")).write_text("\n".join(rows)+"\n")
    return dict(additional=check,tables=tables,transfer=transfer,contrasts=contrasts,
                ms=clocks_ms,images=inputs.images,checks=other(inputs))
